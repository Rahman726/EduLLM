"""Tests for the configurable feed-forward network."""

import unittest

import torch

from model.feed_forward import FeedForward


class FeedForwardTests(unittest.TestCase):
    def test_preserves_batch_and_sequence_shape(self) -> None:
        module = FeedForward(embedding_dim=8, hidden_dim=16, dropout=0.1)
        inputs = torch.randn(2, 5, 8)

        self.assertEqual(module(inputs).shape, (2, 5, 8))

    def test_rejects_wrong_last_dimension(self) -> None:
        module = FeedForward(embedding_dim=8, hidden_dim=16)
        with self.assertRaisesRegex(ValueError, "last dimension"):
            module(torch.randn(2, 5, 7))

    def test_rejects_invalid_dropout(self) -> None:
        with self.assertRaisesRegex(ValueError, "dropout"):
            FeedForward(embedding_dim=8, hidden_dim=16, dropout=1.0)


if __name__ == "__main__":
    unittest.main()
