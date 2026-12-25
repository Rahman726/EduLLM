"""Tests for batched multi-head self-attention."""

import unittest

import torch

from model.attention import MultiHeadAttention


class MultiHeadAttentionTests(unittest.TestCase):
    def test_shapes_for_multiple_batch_and_sequence_sizes(self) -> None:
        module = MultiHeadAttention(embedding_dim=12, num_heads=3).eval()
        for batch_size, sequence_length in ((1, 2), (2, 4), (3, 6)):
            inputs = torch.randn(batch_size, sequence_length, 12)
            output, weights = module(inputs, return_weights=True)
            self.assertEqual(output.shape, inputs.shape)
            self.assertEqual(weights.shape, (batch_size, 3, sequence_length, sequence_length))
            self.assertTrue(torch.isfinite(output).all().item())

    def test_causal_attention_has_zero_future_weights(self) -> None:
        module = MultiHeadAttention(embedding_dim=8, num_heads=2, use_causal_mask=True).eval()
        _, weights = module(torch.randn(2, 5, 8), return_weights=True)
        future = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)

        self.assertEqual(torch.count_nonzero(weights.masked_select(future)).item(), 0)
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(2, 2, 5), atol=1e-6))

    def test_validates_head_dimensions_and_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "divisible"):
            MultiHeadAttention(embedding_dim=10, num_heads=3)
        with self.assertRaisesRegex(ValueError, "num_heads"):
            MultiHeadAttention(embedding_dim=8, num_heads=0)
        module = MultiHeadAttention(embedding_dim=8, num_heads=2)
        with self.assertRaisesRegex(ValueError, "embedding dimension"):
            module(torch.randn(1, 3, 6))

    def test_dropout_and_cpu_gradients(self) -> None:
        module = MultiHeadAttention(embedding_dim=8, num_heads=2, attention_dropout=0.2).train()
        inputs = torch.randn(2, 4, 8, requires_grad=True)
        module(inputs).square().mean().backward()

        self.assertEqual(inputs.device.type, "cpu")
        self.assertIsNotNone(inputs.grad)
        self.assertIsNotNone(module.value_projection.weight.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all().item())


if __name__ == "__main__":
    unittest.main()
