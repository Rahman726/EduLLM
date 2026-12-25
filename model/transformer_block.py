"""A single pre-LayerNorm causal Transformer block."""

import torch
from torch import nn

from model.attention import MultiHeadAttention
from model.feed_forward import FeedForward
from model.transformer_components import LayerNormalization


class TransformerBlock(nn.Module):
    """Apply causal attention and a feed-forward network with residual paths.

    Both sublayers use pre-LayerNorm: normalize the current hidden state first,
    process it, then add the result back through a residual connection.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        feed_forward_expansion_factor: int = 2,
        dropout: float = 0.1,
        attention_dropout: float = 0.0,
        use_causal_mask: bool = True,
        attention_bias: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if (
            isinstance(feed_forward_expansion_factor, bool)
            or not isinstance(feed_forward_expansion_factor, int)
            or feed_forward_expansion_factor <= 0
        ):
            raise ValueError("feed_forward_expansion_factor must be a positive integer")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
            raise ValueError("dropout must be a number in the range [0, 1)")

        hidden_dim = embedding_dim * feed_forward_expansion_factor
        self.embedding_dim = embedding_dim
        self.attention_norm = LayerNormalization(embedding_dim)
        self.attention = MultiHeadAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            attention_dropout=attention_dropout,
            use_causal_mask=use_causal_mask,
            bias=attention_bias,
        )
        self.attention_residual_dropout = nn.Dropout(float(dropout))
        self.feed_forward_norm = LayerNormalization(embedding_dim)
        self.feed_forward = FeedForward(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.feed_forward_residual_dropout = nn.Dropout(float(dropout))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Transform ``(batch, sequence, embedding_dim)`` without changing shape."""
        if not isinstance(inputs, torch.Tensor):
            raise TypeError("inputs must be a torch.Tensor")
        if inputs.ndim != 3:
            raise ValueError("inputs must have shape (batch_size, sequence_length, embedding_dim)")
        if inputs.shape[0] == 0 or inputs.shape[1] == 0:
            raise ValueError("batch and sequence dimensions must be non-empty")
        if inputs.shape[-1] != self.embedding_dim:
            raise ValueError(f"input embedding dimension must be {self.embedding_dim}")
        if not inputs.is_floating_point():
            raise TypeError("inputs must use a floating-point dtype")

        attention_update = self.attention(self.attention_norm(inputs))
        hidden = inputs + self.attention_residual_dropout(attention_update)
        feed_forward_update = self.feed_forward(self.feed_forward_norm(hidden))
        return hidden + self.feed_forward_residual_dropout(feed_forward_update)
