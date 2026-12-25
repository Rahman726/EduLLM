"""Tests for reusable residual and normalization components."""

import unittest

import torch

from model.transformer_components import LayerNormalization, ResidualConnection


class TransformerComponentTests(unittest.TestCase):
    def test_residual_addition_preserves_shape_and_backpropagates(self) -> None:
        residual = ResidualConnection(feature_dim=4, dropout=0.0)
        inputs = torch.randn(2, 3, 4, requires_grad=True)
        update = torch.randn(2, 3, 4, requires_grad=True)

        output = residual(inputs, update)
        output.sum().backward()

        self.assertEqual(output.shape, inputs.shape)
        self.assertIsNotNone(inputs.grad)
        self.assertIsNotNone(update.grad)

    def test_rejects_mismatched_residual_shapes(self) -> None:
        residual = ResidualConnection(feature_dim=4)
        with self.assertRaisesRegex(ValueError, "identical shapes"):
            residual(torch.randn(2, 3, 4), torch.randn(2, 3, 5))

    def test_layer_norm_normalizes_final_dimension(self) -> None:
        normalization = LayerNormalization(feature_dim=4)
        output = normalization(torch.randn(2, 3, 4) * 5 + 20)

        self.assertEqual(output.shape, (2, 3, 4))
        self.assertTrue(torch.allclose(output.mean(dim=-1), torch.zeros(2, 3), atol=1e-5))
        self.assertTrue(torch.isfinite(output).all().item())

    def test_rejects_invalid_normalization_dimension(self) -> None:
        normalization = LayerNormalization(feature_dim=4)
        with self.assertRaisesRegex(ValueError, "final dimension"):
            normalization(torch.randn(2, 3, 5))


if __name__ == "__main__":
    unittest.main()
