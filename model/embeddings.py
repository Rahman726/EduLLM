"""Token and learnable position embeddings for EduLLM."""

import torch
from torch import nn


def _validate_token_tensor(token_ids: torch.Tensor) -> None:
    """Check that token IDs form a batch of integer sequences."""
    if not isinstance(token_ids, torch.Tensor):
        raise TypeError("token_ids must be a torch.Tensor")
    if token_ids.ndim != 2:
        raise ValueError("token_ids must have shape (batch_size, sequence_length)")
    if token_ids.shape[0] == 0 or token_ids.shape[1] == 0:
        raise ValueError("token_ids batch and sequence dimensions must be non-empty")
    if token_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("token_ids must use torch.int32 or torch.int64")


class TokenEmbedding(nn.Module):
    """Convert integer vocabulary IDs into dense vectors."""

    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
            raise ValueError("vocab_size must be a positive integer")
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return embeddings with shape ``(batch, sequence, embedding_dim)``."""
        _validate_token_tensor(token_ids)
        if torch.any(token_ids < 0).item() or torch.any(token_ids >= self.vocab_size).item():
            raise ValueError(f"token IDs must be between 0 and {self.vocab_size - 1}")
        return self.embedding(token_ids.long())


class PositionalEmbedding(nn.Module):
    """Learn one embedding vector for each position up to ``block_size``."""

    def __init__(self, block_size: int, embedding_dim: int) -> None:
        super().__init__()
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        self.block_size = block_size
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(block_size, embedding_dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, sequence_length: int) -> torch.Tensor:
        """Return positions with shape ``(1, sequence_length, embedding_dim)``."""
        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int):
            raise TypeError("sequence_length must be an integer")
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if sequence_length > self.block_size:
            raise ValueError(
                f"sequence length {sequence_length} exceeds block_size {self.block_size}"
            )
        positions = torch.arange(sequence_length, device=self.embedding.weight.device)
        return self.embedding(positions).unsqueeze(0)


class TokenAndPositionEmbedding(nn.Module):
    """Add token vectors to learned position vectors using batch-first shapes."""

    def __init__(self, vocab_size: int, embedding_dim: int, block_size: int) -> None:
        super().__init__()
        self.token_embedding = TokenEmbedding(vocab_size, embedding_dim)
        self.position_embedding = PositionalEmbedding(block_size, embedding_dim)
        self.block_size = block_size
        self.embedding_dim = embedding_dim

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return combined embeddings with shape ``(batch, sequence, dimension)``."""
        _validate_token_tensor(token_ids)
        if token_ids.shape[1] > self.block_size:
            raise ValueError(
                f"sequence length {token_ids.shape[1]} exceeds block_size {self.block_size}"
            )
        token_vectors = self.token_embedding(token_ids)
        position_vectors = self.position_embedding(token_ids.shape[1])
        return token_vectors + position_vectors
