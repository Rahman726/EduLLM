"""Tests for EduModel forward passes and next-token loss."""

import unittest

import torch

from model.edu_model import EduModel, next_token_loss


SMALL_CONFIG = {
    "vocab_size": 12,
    "embedding_dim": 8,
    "block_size": 5,
    "hidden_dim": 16,
    "dropout": 0.0,
    "model_type": "feed_forward",
    "device": "cpu",
}


class EduModelTests(unittest.TestCase):
    def test_cpu_forward_pass_has_expected_logits_shape(self) -> None:
        model = EduModel(SMALL_CONFIG)
        inputs = torch.randint(0, 12, (2, 4))

        logits = model(inputs)

        self.assertEqual(logits.shape, (2, 4, 12))
        self.assertEqual(logits.device.type, "cpu")
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_rejects_invalid_shape_token_and_long_sequence(self) -> None:
        model = EduModel(SMALL_CONFIG)
        with self.assertRaisesRegex(ValueError, "shape"):
            model(torch.tensor([1, 2, 3]))
        with self.assertRaisesRegex(ValueError, "exceeds block_size"):
            model(torch.ones((1, 6), dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "between 0 and 11"):
            model(torch.tensor([[12, 1]]))

    def test_loss_is_scalar_and_finite(self) -> None:
        model = EduModel(SMALL_CONFIG)
        logits = model(torch.randint(0, 12, (2, 4)))
        targets = torch.randint(0, 12, (2, 4))

        loss = next_token_loss(logits, targets)

        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())

    def test_loss_rejects_incompatible_shapes_and_targets(self) -> None:
        logits = torch.randn(2, 3, 5)
        with self.assertRaisesRegex(ValueError, "matching batch"):
            next_token_loss(logits, torch.zeros((2, 2), dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "between 0 and 4"):
            next_token_loss(logits, torch.full((2, 3), 5, dtype=torch.long))
        with self.assertRaises(TypeError):
            next_token_loss(logits, torch.zeros((2, 3)))

    def test_same_seed_gives_same_initial_outputs(self) -> None:
        inputs = torch.tensor([[1, 2, 3]])
        torch.manual_seed(23)
        first = EduModel(SMALL_CONFIG).eval()(inputs)
        torch.manual_seed(23)
        second = EduModel(SMALL_CONFIG).eval()(inputs)

        self.assertTrue(torch.equal(first, second))

    def test_causal_model_does_not_expose_future_tokens(self) -> None:
        model = EduModel(SMALL_CONFIG).eval()
        first = torch.tensor([[1, 2, 3, 4]])
        changed_future = torch.tensor([[1, 2, 3, 9]])

        with torch.no_grad():
            first_logits = model(first)
            changed_logits = model(changed_future)

        self.assertTrue(torch.allclose(first_logits[:, :3], changed_logits[:, :3], atol=1e-6))

    def test_multiple_transformer_blocks_integrate(self) -> None:
        config = {
            **SMALL_CONFIG,
            "num_transformer_blocks": 3,
            "feed_forward_expansion_factor": 2,
            "max_sequence_length": 5,
        }
        model = EduModel(config)

        output = model(torch.randint(0, 12, (2, 5)))

        self.assertEqual(len(model.transformer_blocks), 3)
        self.assertEqual(output.shape, (2, 5, 12))
        self.assertTrue(torch.isfinite(output).all().item())

    def test_full_model_backward_pass_has_finite_gradients(self) -> None:
        model = EduModel(SMALL_CONFIG)
        inputs = torch.randint(0, 12, (2, 4))
        targets = torch.randint(0, 12, (2, 4))
        loss = next_token_loss(model(inputs), targets)
        loss.backward()

        gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        self.assertTrue(gradients)
        self.assertTrue(all(gradient is not None for gradient in gradients))
        self.assertTrue(all(torch.isfinite(gradient).all().item() for gradient in gradients if gradient is not None))


if __name__ == "__main__":
    unittest.main()
