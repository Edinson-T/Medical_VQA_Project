import unittest

from medical_vqa.vqa_metrics import (clean_answer, closed_metrics, cluster_interval, exact_match,
                         metadata_index, parse_closed, resolve_metadata, summarize, token_f1,
                         medical_conflict)


class MetricsTest(unittest.TestCase):
    def test_weighted_scores_are_fractional_and_displayed_as_percent(self):
        common = dict(image_hash="a", image_organ="CHEST", question_type="OTHER")
        rows = [dict(common, ground_truth="no", predicted="no", answer_type="CLOSED"),
                dict(common, ground_truth="lung", predicted="the lung", answer_type="OPEN", bertscore_f1=.90)]
        scores = summarize(rows, repeats=10, open_scoring="weighted")
        expected = .5 * .9 + .25 * (2/3)
        self.assertAlmostEqual(scores["open_score"], expected)
        self.assertAlmostEqual(scores["overall_score"], (1+expected)/2)
        self.assertAlmostEqual(scores["percentages"]["open_score"], expected*100)
        self.assertFalse(rows[1]["is_correct"])
        self.assertAlmostEqual(rows[1]["score"], expected)
        self.assertIsNone(scores["open_bertscore_threshold"])

    def test_bertscore_overall_is_independent_of_open_em(self):
        common = dict(image_hash="a", image_organ="CHEST", question_type="OTHER")
        rows = [dict(common, ground_truth="no", predicted="no", answer_type="CLOSED"),
                dict(common, ground_truth="lung", predicted="the lung", answer_type="OPEN", bertscore_f1=.95),
                dict(common, ground_truth="left lung", predicted="right lung", answer_type="OPEN", bertscore_f1=.99),
                dict(common, ground_truth="mass", predicted="lesion", answer_type="OPEN", bertscore_f1=.8)]
        scores = summarize(rows, repeats=10, open_scoring="bertscore")
        self.assertEqual(scores["overall_accuracy"], .5)
        self.assertEqual(scores["overall_accuracy_em"], .25)
        self.assertEqual(scores["open_accuracy"], 1 / 3)
        self.assertEqual(scores["open_exact_match"], 0)
        self.assertAlmostEqual(scores["open_bertscore_f1"], (.95+.99+.8)/3)
        self.assertEqual(rows[1]["token_f1"], 2/3)
        self.assertTrue(rows[2]["medical_conflict"])

    def test_original_medical_gate(self):
        self.assertTrue(medical_conflict("left lung", "right lung"))
        self.assertTrue(medical_conflict("normal", "abnormal"))
        self.assertFalse(medical_conflict("the lung", "lung"))

    def test_nonbinary_closed_reference(self):
        rows = [dict(ground_truth="one", predicted="One."),
                dict(ground_truth="no", predicted="unknown"),
                dict(ground_truth="yes", predicted="yes")]
        scores = closed_metrics(rows)
        self.assertEqual(scores["closed_accuracy"], 2 / 3)
        self.assertEqual(scores["closed_binary_count"], 2)
        self.assertEqual(scores["closed_nonbinary_count"], 1)
        self.assertEqual(scores["closed_invalid_rate"], .5)
        self.assertEqual(scores["closed_recall_no"], 0)
        self.assertIsNone(closed_metrics(rows[:1])["closed_recall_no"])

    def test_strict_closed(self):
        for value in ("unknown", "nodule", "yesterday", "yes no", "yes, but no", "not yes"):
            self.assertEqual(parse_closed(value), "invalid")
        self.assertEqual(parse_closed(" **YES**. \n"), "yes")
        self.assertEqual(parse_closed("No!"), "no")

    def test_invalid_is_in_recall_denominator(self):
        rows = [dict(ground_truth="no", predicted="no"),
                dict(ground_truth="no", predicted="unknown"),
                dict(ground_truth="yes", predicted="yes")]
        scores = closed_metrics(rows)
        self.assertEqual(scores["closed_recall_no"], .5)
        self.assertEqual(scores["closed_accuracy"], 2 / 3)
        self.assertEqual(scores["closed_invalid_rate"], 1 / 3)
        self.assertEqual(scores["closed_balanced_accuracy"], .75)
        self.assertEqual(scores["closed_confusion_matrix"]["no"]["invalid"], 1)

    def test_cleaning_preserves_medical_content(self):
        self.assertEqual(clean_answer("1.5 cm. No other lesion."), "1.5 cm. No other lesion.")
        self.assertTrue(exact_match("**1.5 cm.**", "1.5 cm"))
        self.assertFalse(exact_match("1.5 cm", "1 cm"))
        self.assertLess(token_f1("1.5 cm", "1 cm"), 1)
        self.assertLess(token_f1("no pleural effusion", "pleural effusion"), 1)
        self.assertFalse(exact_match("left lung", "right lung"))
        self.assertFalse(exact_match("", ""))
        self.assertEqual(token_f1("mass mass", "mass"), 2 / 3)

    def test_reasoning_is_not_a_final_answer(self):
        self.assertEqual(clean_answer("<think>yes</think>no"), "no")
        self.assertEqual(clean_answer("<think>unfinished yes"), "")

    def test_metadata_ambiguity_is_not_overwritten(self):
        rows = [dict(question="Which organ?", answer="lung", image_name="a.jpg",
                     image_organ="CHEST", question_type="ORGAN", answer_type="OPEN"),
                dict(question="Which organ?", answer="lung", image_name="b.jpg",
                     image_organ="OTHER", question_type="OTHER", answer_type="OPEN")]
        index = metadata_index(rows)
        sample = dict(question="Which organ?", answer="lung")
        resolved = resolve_metadata(sample, index)
        self.assertEqual(resolved["image_id"], "unknown")
        self.assertEqual(resolved["image_organ"], "unknown")
        self.assertEqual(resolved["answer_type"], "OPEN")
        resolved = resolve_metadata(dict(sample, image_name="a.jpg"), index)
        self.assertEqual(resolved["image_organ"], "CHEST")

    def test_image_cluster_interval(self):
        rows = [dict(image_hash="a", is_correct=True), dict(image_hash="a", is_correct=False)]
        self.assertEqual(cluster_interval(rows, repeats=100), [.5, .5])
        self.assertEqual(cluster_interval(rows, repeats=100), cluster_interval(rows, repeats=100))
        self.assertIsNone(cluster_interval([]))

    def test_summary_separates_em_and_token_f1(self):
        common = dict(image_hash="a", image_organ="unknown", question_type="unknown")
        rows = [dict(common, ground_truth="no", predicted="unknown", answer_type="CLOSED",
                     is_correct=False, token_f1=None),
                dict(common, ground_truth="lung", predicted="left lung", answer_type="OPEN",
                     is_correct=False, token_f1=2 / 3)]
        scores = summarize(rows, repeats=10)
        self.assertEqual(scores["overall_accuracy"], 0)
        self.assertEqual(scores["open_exact_match"], 0)
        self.assertEqual(scores["open_token_f1"], 2 / 3)
        self.assertEqual(scores["per_organ_counts"], {"unknown": 2})
        self.assertIsNone(summarize([], repeats=0)["closed_accuracy"])


if __name__ == "__main__":
    unittest.main()
