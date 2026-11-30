import unittest
from types import SimpleNamespace

from train_grpo import (build_prompt, completion_logps, group_advantages,
                        grpo_loss, outcome_reward, reward_components, candidate_rewards)

try:
    import torch
except ImportError:
    torch = None


class RewardTest(unittest.TestCase):
    def test_open_weighted_reward(self):
        parts = reward_components("the lung", "lung", "OPEN", .90)
        self.assertAlmostEqual(parts["reward"], .50 * .90 + .25 * 0 + .25 * (2/3))
        self.assertEqual(parts["exact_match"], 0)
        self.assertAlmostEqual(outcome_reward("Lung.", "lung", "OPEN", 1.), 1.)

    def test_open_gate_and_score_bounds(self):
        self.assertEqual(outcome_reward("left lung", "right lung", "OPEN", .99), 0)
        self.assertEqual(outcome_reward("<think>unfinished", "lung", "OPEN", .99), 0)
        parts = reward_components("lung", "lung", "OPEN", 1.01)
        self.assertEqual(parts["reward"], 1)
        with self.assertRaises(ValueError):
            outcome_reward("lung", "lung", "OPEN", float("nan"))
        rewards, _ = candidate_rewards(["", "<think>unfinished"], "lung", "OPEN", None)
        self.assertEqual(rewards, [0., 0.])

    def test_encoder_batched_for_open_and_not_called_for_closed(self):
        class Scorer:
            calls = 0

            def score(self, predictions, references, batch_size):
                self.calls += 1
                self.predictions = predictions
                assert references == ["lung", "lung"]
                assert batch_size == 2
                return None, None, SimpleNamespace(tolist=lambda: [.9, .8])

        scorer = Scorer()
        rewards, parts = candidate_rewards(["lung", "the lung"], "lung", "OPEN", scorer)
        self.assertEqual(scorer.calls, 1)
        self.assertGreater(rewards[0], rewards[1])
        self.assertEqual(parts[0]["bertscore_f1"], .9)
        rewards, _ = candidate_rewards(["yes", "no"], "yes", "CLOSED", scorer)
        self.assertEqual(rewards, [1., 0.])
        self.assertEqual(scorer.calls, 1)

    def test_exact_reward_uses_same_rules_as_evaluation(self):
        self.assertEqual(outcome_reward("One.", "one"), 1)
        self.assertEqual(outcome_reward("unknown", "no"), 0)
        self.assertEqual(outcome_reward("left lung", "right lung"), 0)
        self.assertEqual(outcome_reward("yes no", "yes"), 0)
        self.assertEqual(outcome_reward("<think>unfinished yes", "yes"), 0)

    def test_relative_advantages_and_all_equal_group(self):
        self.assertEqual(group_advantages([0, 0, 0, 0]), [0, 0, 0, 0])
        self.assertEqual(group_advantages([1, 1, 1, 1]), [0, 0, 0, 0])
        values = group_advantages([0, 0, 1, 1])
        self.assertAlmostEqual(sum(values), 0)
        self.assertLess(values[0], 0)
        self.assertGreater(values[-1], 0)

    def test_nonbinary_closed_does_not_get_yes_no_instruction(self):
        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                assert kwargs["enable_thinking"] is False
                return "template"

            def __call__(self, **kwargs):
                return kwargs

        p = Processor()
        build_prompt(p, dict(question="How many?", answer="one", answer_type="CLOSED", image="image"))
        self.assertIn("Answer briefly.", p.messages[0]["content"][1]["text"])


@unittest.skipIf(torch is None, "PyTorch not installed")
class ObjectiveTest(unittest.TestCase):
    def test_positive_advantage_pushes_log_probability_up(self):
        current = torch.tensor([[-1., -2.]], requires_grad=True)
        old = current.detach().clone()
        loss, kl = grpo_loss(current, old, old, 1., .04, .2, torch)
        loss.backward()
        self.assertEqual(kl.item(), 0)
        self.assertTrue((current.grad < 0).all())

    def test_clip_and_kl(self):
        current = torch.tensor([[-1.]], requires_grad=True)
        old = torch.tensor([[-2.]])
        loss, _ = grpo_loss(current, old, old, 1., 0., .2, torch)
        loss.backward()
        self.assertAlmostEqual(current.grad.item(), 0)
        _, kl = grpo_loss(current, old, old, 0., .04, .2, torch)
        self.assertGreater(kl.item(), 0)

    def test_completion_forward_and_lora_style_frozen_parameters(self):
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(8, 4)
                self.embedding.requires_grad_(False)
                self.head = torch.nn.Linear(4, 8)

            def forward(self, input_ids, attention_mask, mm_token_type_ids,
                        pixel_values, use_cache, logits_to_keep):
                assert input_ids.shape == attention_mask.shape == mm_token_type_ids.shape
                assert mm_token_type_ids[0, -2:].tolist() == [0, 0]
                assert pixel_values.item() == 1
                return SimpleNamespace(logits=self.head(self.embedding(input_ids))[:, -logits_to_keep:])

        model = Toy()
        prompt = dict(input_ids=torch.tensor([[1, 2, 3]]), attention_mask=torch.ones(1, 3, dtype=torch.long),
                      mm_token_type_ids=torch.tensor([[0, 1, 0]]), pixel_values=torch.tensor(1))
        completion = torch.tensor([[4, 5]])
        current = completion_logps(model, prompt, completion, torch)
        self.assertEqual(current.shape, (1, 2))
        self.assertEqual(prompt["mm_token_type_ids"].shape, (1, 3))
        loss, _ = grpo_loss(current, current.detach(), current.detach(), 1., .04, .2, torch)
        loss.backward()
        self.assertIsNone(model.embedding.weight.grad)
        self.assertGreater(model.head.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
