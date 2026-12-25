"""Tests for token and positional embeddings."""

import unittest

import torch

from model.embeddings import PositionalEmbedding, TokenAndPositionEmbedding, TokenEmbedding


class TokenEmbeddingTests(unittest.TestCase):
    def test_batch_embedding_shape(self) -> None:
        module = TokenEmbedding(vocab_size=10, embedding_dim=4)
        result = module(torch.tensor([[1, 2, 3], [4, 5, 6]]))

        self.assertEqual(result.shape, (2, 3, 4))

    def test_rejects_invalid_ids_and_tensor_shapes(self) -> None:
        module = TokenEmbedding(vocab_size=4, embedding_dim=3)
        with self.assertRaisesRegex(ValueError, "between 0 and 3"):
            module(torch.tensor([[0, 4]]))
        with self.assertRaisesRegex(ValueError, "shape"):
            module(torch.tensor([1, 2]))
        with self.assertRaises(TypeError):
            module(torch.tensor([[1.0, 2.0]]))


class PositionalEmbeddingTests(unittest.TestCase):
    def test_learned_position_vectors_have_expected_shape(self) -> None:
        module = PositionalEmbedding(block_size=5, embedding_dim=3)

        positions = module(4)

        self.assertEqual(positions.shape, (1, 4, 3))
        self.assertTrue(module.embedding.weight.requires_grad)
        self.assertFalse(torch.equal(positions[:, 0], positions[:, 1]))

    def test_rejects_sequence_longer_than_block_size(self) -> None:
        module = PositionalEmbedding(block_size=3, embedding_dim=2)
        with self.assertRaisesRegex(ValueError, "exceeds block_size"):
            module(4)

    def test_combined_embedding_adds_position_and_token_vectors(self) -> None:
        module = TokenAndPositionEmbedding(vocab_size=10, embedding_dim=4, block_size=3)

        result = module(torch.tensor([[1, 2], [3, 4]]))

        self.assertEqual(result.shape, (2, 2, 4))
        with self.assertRaisesRegex(ValueError, "exceeds block_size"):
            module(torch.tensor([[1, 2, 3, 4]]))


if __name__ == "__main__":
    unittest.main()
