"""Tests for scaled dot-product and single-head causal attention."""

import unittest

import torch

from model.attention import (
    SelfAttention,
    create_causal_mask,
    scaled_dot_product_attention,
)


class ScaledDotProductAttentionTests(unittest.TestCase):
    def test_output_shape_and_attention_weights(self) -> None:
        query = torch.randn(2, 3, 4)
        key = torch.randn(2, 5, 4)
        value = torch.randn(2, 5, 6)

        output, weights = scaled_dot_product_attention(query, key, value, return_weights=True)

        self.assertEqual(output.shape, (2, 3, 6))
        self.assertEqual(weights.shape, (2, 3, 5))
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones(2, 3), atol=1e-6))
        self.assertTrue(torch.isfinite(output).all().item())

    def test_rejects_incompatible_query_key_value_shapes(self) -> None:
        with self.assertRaisesRegex(ValueError, "feature dimensions"):
            scaled_dot_product_attention(torch.randn(1, 2, 3), torch.randn(1, 2, 4), torch.randn(1, 2, 4))
        with self.assertRaisesRegex(ValueError, "sequence lengths"):
            scaled_dot_product_attention(torch.randn(1, 2, 4), torch.randn(1, 3, 4), torch.randn(1, 2, 4))
        with self.assertRaisesRegex(ValueError, "mask shape"):
            scaled_dot_product_attention(
                torch.randn(1, 2, 4), torch.randn(1, 2, 4), torch.randn(1, 2, 4),
                mask=torch.ones(3, 3, dtype=torch.bool),
            )

    def test_masked_positions_receive_zero_probability(self) -> None:
        mask = create_causal_mask(4)
        _, weights = scaled_dot_product_attention(
            torch.randn(2, 4, 3), torch.randn(2, 4, 3), torch.randn(2, 4, 3),
            mask=mask, return_weights=True,
        )

        self.assertEqual(mask.to(torch.int32).tolist(), [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]])
        self.assertEqual(torch.count_nonzero(weights.masked_select(~mask)).item(), 0)
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(2, 4), atol=1e-6))

    def test_rejects_fully_masked_rows_and_invalid_dropout(self) -> None:
        query = key = value = torch.randn(1, 2, 4)
        with self.assertRaisesRegex(ValueError, "at least one key"):
            scaled_dot_product_attention(query, key, value, mask=torch.zeros(2, 2, dtype=torch.bool))
        with self.assertRaisesRegex(ValueError, "dropout_p"):
            scaled_dot_product_attention(query, key, value, dropout_p=1.0)


class SingleHeadAttentionTests(unittest.TestCase):
    def test_output_weights_and_dynamic_lengths(self) -> None:
        module = SelfAttention(embedding_dim=8).eval()
        for sequence_length in (1, 3, 5):
            inputs = torch.randn(2, sequence_length, 8)
            output, weights = module(inputs, return_weights=True)
            self.assertEqual(output.shape, inputs.shape)
            self.assertEqual(weights.shape, (2, sequence_length, sequence_length))
            self.assertTrue(torch.isfinite(output).all().item())

    def test_custom_head_width_projects_back_to_input_width(self) -> None:
        module = SelfAttention(embedding_dim=8, head_dim=3)

        self.assertEqual(module(torch.randn(2, 4, 8)).shape, (2, 4, 8))

    def test_future_tokens_do_not_change_earlier_outputs(self) -> None:
        module = SelfAttention(embedding_dim=4, use_causal_mask=True).eval()
        first = torch.randn(1, 4, 4)
        changed_future = first.clone()
        changed_future[:, 3] += 100.0

        output_a = module(first)
        output_b = module(changed_future)

        self.assertTrue(torch.allclose(output_a[:, :3], output_b[:, :3], atol=1e-6))

    def test_gradient_propagates_through_attention(self) -> None:
        module = SelfAttention(embedding_dim=4)
        inputs = torch.randn(2, 3, 4, requires_grad=True)
        module(inputs).sum().backward()

        self.assertIsNotNone(inputs.grad)
        self.assertIsNotNone(module.query_projection.weight.grad)


if __name__ == "__main__":
    unittest.main()
