import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import sys

from evaluate_vqa import build_inputs, prepare_samples, score_prediction, load_progress, main


class Image:
    size = (1, 1)

    def __init__(self, value):
        self.value = value

    def convert(self, mode):
        return self

    def tobytes(self):
        return bytes([self.value])


class Split(list):
    def shuffle(self, seed, keep_in_memory=False):
        return self  # Fixed synthetic ordering for split tests.

    def select(self, indices):
        return Split(self[i] for i in indices)


class EvaluationTest(unittest.TestCase):
    def test_rescore_routes_around_vqa_loading_and_preserves_input(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "old.json"
            output = Path(directory) / "new.json"
            source.write_text(json.dumps({"zero_shot": {"details": []}}), encoding="utf-8")
            original = source.read_bytes()
            with patch.object(sys, "argv", ["evaluate_vqa.py", "--rescore", str(source), "--output", str(output)]):
                with patch("evaluate_vqa.finish_output") as finish:
                    main()
                    self.assertFalse(finish.call_args.args[0]["rescoring"]["vqa_inference_rerun"])
            self.assertEqual(source.read_bytes(), original)

    def test_nonbinary_closed_keeps_label_and_scores_exact_match(self):
        metadata = [dict(question="How many?", answer="one", answer_type="CLOSED")]
        sample = dict(question="How many?", answer="one", image=Image(1))
        dataset = {"train": Split(), "test": Split([sample, sample])}
        samples, _ = prepare_samples(dataset, metadata, 42, "test", 0)
        self.assertEqual(samples[0]["answer_type"], "CLOSED")
        self.assertFalse(samples[0]["is_binary"])
        self.assertTrue(score_prediction(samples[0], "One.")["is_correct"])
        self.assertFalse(score_prediction(samples[0], "yes")["is_correct"])

    def test_progress_validation_and_interrupted_append(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.jsonl"
            row = {"index": 0, "raw_prediction": "one"}
            path.write_text(json.dumps({"signature": "test"}) + "\n" + json.dumps(row) + '\n{"index":', encoding="utf-8")
            self.assertEqual(load_progress(path, "test"), [row])
            with self.assertRaises(ValueError):
                load_progress(path, "different")

    def test_build_inputs_disables_thinking_and_keeps_image(self):
        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                self.messages, self.options = messages, kwargs
                return "template"

            def __call__(self, **kwargs):
                return kwargs

        for answer_type in ("OPEN", "CLOSED"):
            processor = Processor()
            inputs = build_inputs(processor, "image", "question", answer_type)
            self.assertFalse(processor.options["enable_thinking"])
            self.assertEqual(inputs["images"], ["image"])
            self.assertNotIn("max_pixels", inputs)
            instruction = processor.messages[0]["content"][1]["text"]
            self.assertIn("only 'yes' or 'no'" if answer_type == "CLOSED" else "briefly", instruction)

    def test_split_and_overlap_audit_use_pixels(self):
        rows = Split(dict(question=f"q{i}", answer="yes", image=Image(i % 2)) for i in range(4))
        dataset = {"train": Split([rows[0]]), "test": rows}
        samples, audit = prepare_samples(dataset, [], 42, "test", 0)
        self.assertEqual([x["question"] for x in samples], ["q2", "q3"])
        self.assertEqual(audit["train_eval_shared_images"], 1)
        self.assertEqual(audit["val_eval_shared_images"], 2)
        self.assertEqual(samples[0]["image_organ"], "unknown")
        self.assertEqual(samples[0]["answer_type"], "CLOSED")
        samples, audit = prepare_samples(dataset, [], 42, "val", 1)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["question"], "q0")
        self.assertIsNone(audit["val_eval_shared_images"])


if __name__ == "__main__":
    unittest.main()
