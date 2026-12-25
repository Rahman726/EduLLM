"""Tests for one pre-LayerNorm Transformer block."""

import unittest

import torch

from model.transformer_block import TransformerBlock


class TransformerBlockTests(unittest.TestCase):
    def test_preserves_batch_sequence_and_embedding_dimensions(self) -> None:
        block = TransformerBlock(
            embedding_dim=12,
            num_heads=3,
            feed_forward_expansion_factor=2,
            dropout=0.0,
        )
        inputs = torch.randn(2, 5, 12)

        self.assertEqual(block(inputs).shape, inputs.shape)

    def test_causal_block_prevents_future_token_leakage(self) -> None:
        block = TransformerBlock(embedding_dim=8, num_heads=2, dropout=0.0).eval()
        first = torch.randn(1, 4, 8)
        changed_future = first.clone()
        changed_future[:, 3] += 50

        self.assertTrue(torch.allclose(block(first)[:, :3], block(changed_future)[:, :3], atol=1e-6))

    def test_gradient_flows_through_both_sublayers(self) -> None:
        block = TransformerBlock(embedding_dim=8, num_heads=2, dropout=0.0)
        inputs = torch.randn(2, 4, 8, requires_grad=True)
        block(inputs).square().mean().backward()

        self.assertIsNotNone(inputs.grad)
        self.assertIsNotNone(block.attention.query_projection.weight.grad)
        self.assertIsNotNone(block.feed_forward.network[0].weight.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all().item())

    def test_rejects_invalid_dimensions_and_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "expansion_factor"):
            TransformerBlock(embedding_dim=8, num_heads=2, feed_forward_expansion_factor=0)
        block = TransformerBlock(embedding_dim=8, num_heads=2)
        with self.assertRaisesRegex(ValueError, "embedding dimension"):
            block(torch.randn(1, 3, 7))


if __name__ == "__main__":
    unittest.main()
