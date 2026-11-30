"""Dependency-free, conservative metrics for short medical VQA answers."""

import re
import unicodedata
from collections import Counter, defaultdict
from random import Random


def clean_answer(text):
    # Keep decimals, complete sentences, negations and contradictory statements.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    if "<think>" in text:  # Incomplete reasoning contains no final answer.
        return ""
    for tag in ("<|im_end|>", "<|im_start|>"):
        text = text.replace(tag, "")
    return text.replace("**", "").strip()


def normalize_answer(text):
    text = unicodedata.normalize("NFKC", clean_answer(str(text))).casefold()
    # Strip punctuation only at the boundaries; preserve 1.5, negation, laterality.
    return " ".join(text.split()).strip(" \t\r\n.,!?;:\"'()[]{}")


def parse_closed(text):
    value = normalize_answer(text)
    return value if value in ("yes", "no") else "invalid"


def answer_tokens(text):
    return re.findall(r"\d+(?:\.\d+)?|[^\W_]+", normalize_answer(text), re.UNICODE)


def exact_match(prediction, reference):
    p, r = normalize_answer(prediction), normalize_answer(reference)
    return bool(p and r and p == r)


def token_f1(prediction, reference):
    p, r = answer_tokens(prediction), answer_tokens(reference)
    if not p or not r:
        return 0.0
    overlap = sum((Counter(p) & Counter(r)).values())
    return 2 * overlap / (len(p) + len(r))


def weighted_open_score(bertscore, em, overlap):
    return .50 * max(0.0, min(1.0, float(bertscore))) + .25 * float(em) + .25 * float(overlap)


def medical_conflict(prediction, reference):
    """Original project's direction/polarity gate, retained for scoring continuity.

    Direction presence must agree, even when a direction is merely omitted.
    This is a limited heuristic, not a medical correctness classifier.
    """
    p, r = prediction.lower().split(), reference.lower().split()
    directions = ("left", "right", "bilateral", "unilateral", "anterior", "posterior",
                  "superior", "inferior", "upper", "lower", "proximal", "distal")
    if any((word in p) != (word in r) for word in directions):
        return True
    for a, b in (("yes", "no"), ("normal", "abnormal"), ("enlarged", "normal"), ("enlarged", "small")):
        if (a in p and b in r and not (b in p or a in r)) or (b in p and a in r and not (a in p or b in r)):
            return True
    return False


def apply_scoring(rows, threshold=.85):
    """Assign independent EM/F1 plus the agreed correctness used by Overall."""
    for row in rows:
        p, r = row["predicted"], row["ground_truth"]
        row["exact_match"] = exact_match(p, r)
        if row["answer_type"] == "OPEN":
            row["token_f1"] = token_f1(p, r)
            row["medical_conflict"] = medical_conflict(p, r)
            row["is_correct"] = bool(p.strip() and r.strip() and
                                     row["bertscore_f1"] >= threshold and not row["medical_conflict"])
        else:
            row["is_correct"] = row["exact_match"]


def closed_metrics(rows):
    matrix = {truth: {pred: 0 for pred in ("yes", "no", "invalid")}
              for truth in ("yes", "no")}
    for row in rows:
        truth = normalize_answer(row["ground_truth"])
        if truth not in matrix:
            continue  # Nonbinary CLOSED answers contribute to exact-match accuracy only.
        matrix[truth][parse_closed(row["predicted"])] += 1
    n = len(rows)
    binary_n = sum(sum(counts.values()) for counts in matrix.values())
    recalls, f1s = {}, {}
    for label in matrix:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        predicted = sum(matrix[other][label] for other in matrix)
        recalls[label] = tp / support if support else None
        f1s[label] = 2 * tp / (support + predicted) if support + predicted else 0.0
    invalid = sum(row["invalid"] for row in matrix.values())
    present = [k for k in matrix if sum(matrix[k].values())]
    return {
        "closed_accuracy": sum(exact_match(r["predicted"], r["ground_truth"]) for r in rows) / n if n else None,
        "closed_binary_accuracy": sum(matrix[k][k] for k in matrix) / binary_n if binary_n else None,
        "closed_binary_count": binary_n,
        "closed_nonbinary_count": n - binary_n,
        "closed_recall_yes": recalls["yes"],
        "closed_recall_no": recalls["no"],
        "closed_macro_f1": sum(f1s[k] for k in present) / len(present) if present else None,
        "closed_balanced_accuracy": sum(recalls[k] for k in present) / len(present) if present else None,
        "closed_invalid_rate": invalid / binary_n if binary_n else None,
        "closed_confusion_matrix": matrix,
    }


def metadata_index(metadata):
    """Keep every candidate instead of silently overwriting repeated Q/A keys."""
    index = defaultdict(list)
    for row in metadata:
        key = (row["question"].strip().lower(), str(row["answer"]).strip().lower())
        index[key].append(row)
    return index


def resolve_metadata(sample, index):
    key = (sample["question"].strip().lower(), str(sample["answer"]).strip().lower())
    candidates = index.get(key, [])
    image_name = sample.get("image_name") or sample.get("image_id")
    if image_name:
        candidates = [x for x in candidates if x.get("image_name") == image_name]
    result = {"metadata_matches": len(candidates)}
    for source, target in (("image_name", "image_id"), ("image_organ", "image_organ"),
                           ("question_type", "question_type"), ("answer_type", "answer_type")):
        values = {str(x.get(source, "unknown")) for x in candidates}
        result[target] = next(iter(values)) if len(values) == 1 else "unknown"
    # Infer a type only when metadata is missing; CLOSED can also be nonbinary.
    if result["answer_type"] not in ("OPEN", "CLOSED"):
        result["answer_type"] = "CLOSED" if normalize_answer(sample["answer"]) in ("yes", "no") else "OPEN"
    return result


def cluster_interval(rows, value_key="is_correct", repeats=1000, seed=42):
    """Percentile 95% CI, resampling images and keeping their questions together."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["image_hash"]].append(float(row[value_key]))
    if not groups or repeats <= 0:
        return None
    values = list(groups.values())
    rng = Random(seed)
    scores = []
    for _ in range(repeats):
        selected = [values[rng.randrange(len(values))] for _ in values]
        scores.append(sum(sum(g) for g in selected) / sum(len(g) for g in selected))
    scores.sort()
    return [scores[int((repeats - 1) * .025)], scores[int((repeats - 1) * .975)]]


def summarize(rows, repeats=1000, seed=42, open_scoring="exact_match", threshold=.85):
    if open_scoring == "bertscore":
        apply_scoring(rows, threshold)
    elif open_scoring not in ("exact_match", "weighted"):
        raise ValueError(f"Unknown open scoring: {open_scoring}")
    for row in rows:
        row["exact_match"] = exact_match(row["predicted"], row["ground_truth"])
        if open_scoring == "weighted":
            row["is_correct"] = row["exact_match"]  # Keep correctness binary; score is separate.
            if row["answer_type"] == "OPEN":
                row["token_f1"] = token_f1(row["predicted"], row["ground_truth"])
                row["score"] = weighted_open_score(row["bertscore_f1"], row["exact_match"], row["token_f1"])
            else:
                row["score"] = float(row["exact_match"])
    score_key = "score" if open_scoring == "weighted" else "is_correct"
    closed = [r for r in rows if r["answer_type"] == "CLOSED"]
    opened = [r for r in rows if r["answer_type"] == "OPEN"]
    result = closed_metrics(closed)
    result.update({
        "metric_definition": ("mean score: closed EM; open 0.50 BERTScore + 0.25 EM + 0.25 Token F1; no threshold or medical gate"
                              if open_scoring == "weighted" else
                              ("closed normalized EM + open BERTScore >= threshold with original medical conflict gate"
                               if open_scoring == "bertscore" else "normalized exact match for all answers")),
        "open_scoring": open_scoring,
        "open_bertscore_threshold": threshold if open_scoring == "bertscore" else None,
        "overall_accuracy": sum(r[score_key] for r in rows) / len(rows) if rows else None,
        "overall_accuracy_em": sum(r["exact_match"] for r in rows) / len(rows) if rows else None,
        "open_accuracy": sum(r[score_key] for r in opened) / len(opened) if opened else None,
        "open_exact_match": sum(r["exact_match"] for r in opened) / len(opened) if opened else None,
        "open_token_f1": sum(r["token_f1"] for r in opened) / len(opened) if opened else None,
        "open_bertscore_f1": (sum(r["bertscore_f1"] for r in opened) / len(opened)
                              if opened and all("bertscore_f1" in r for r in opened) else None),
        "sample_counts": {"total": len(rows), "closed": len(closed), "open": len(opened),
                          "images": len({r["image_hash"] for r in rows})},
        "confidence_intervals_95": {
            "overall_accuracy": cluster_interval(rows, score_key, repeats, seed),
            "closed_accuracy": cluster_interval(closed, repeats=repeats, seed=seed),
            "open_accuracy": cluster_interval(opened, score_key, repeats, seed),
            "open_exact_match": cluster_interval(opened, "exact_match", repeats, seed),
            "open_token_f1": cluster_interval(opened, "token_f1", repeats, seed),
        },
    })
    if open_scoring == "weighted":
        result["overall_score"] = result["overall_accuracy"]
        result["open_score"] = result["open_accuracy"]
        result["percentages"] = {key: value * 100 if value is not None else None
                                 for key, value in result.items()
                                 if key in ("overall_score", "open_score", "closed_accuracy", "open_exact_match",
                                            "open_token_f1", "open_bertscore_f1")}
    for field in ("image_organ", "question_type"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[field]].append(row)
        name = "organ" if field == "image_organ" else field
        result[f"per_{name}_accuracy"] = {
            k: sum(r[score_key] for r in group) / len(group) for k, group in groups.items()
        }
        result[f"per_{name}_counts"] = {k: len(v) for k, v in groups.items()}
    return result
