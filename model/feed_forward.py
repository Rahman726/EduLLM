"""A small position-wise feed-forward network."""

import torch
from torch import nn


class FeedForward(nn.Module):
    """Project each token vector through a hidden layer and back to its width."""

    def __init__(self, embedding_dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
            raise ValueError("dropout must be a number in the range [0, 1)")

        self.embedding_dim = embedding_dim
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, embedding_dim),
            nn.Dropout(float(dropout)),
        )

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        """Transform vectors while preserving all leading dimensions."""
        if not isinstance(vectors, torch.Tensor):
            raise TypeError("vectors must be a torch.Tensor")
        if vectors.ndim < 2:
            raise ValueError("vectors must have at least two dimensions")
        if vectors.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"last dimension must be embedding_dim ({self.embedding_dim}), "
                f"got {vectors.shape[-1]}"
            )
        return self.network(vectors)
