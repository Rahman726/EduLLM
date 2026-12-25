"""Scaled dot-product, causal, single-head, and multi-head attention."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def create_causal_mask(sequence_length: int, device: torch.device | None = None) -> torch.Tensor:
    """Return a boolean lower-triangular mask where True means attention is allowed."""
    if isinstance(sequence_length, bool) or not isinstance(sequence_length, int):
        raise TypeError("sequence_length must be an integer")
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    return torch.ones((sequence_length, sequence_length), dtype=torch.bool, device=device).tril()


def _validate_dropout(dropout_p: float) -> None:
    """Validate a probability used by attention dropout."""
    if isinstance(dropout_p, bool) or not isinstance(dropout_p, (int, float)):
        raise ValueError("dropout_p must be a number in the range [0, 1)")
    if not math.isfinite(dropout_p) or not 0 <= dropout_p < 1:
        raise ValueError("dropout_p must be a finite number in the range [0, 1)")


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
    return_weights: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute ``softmax(Q K^T / sqrt(d_k)) V`` for batch-first tensors.

    Query, key, and value may include any shared batch/head dimensions and use
    ``(..., sequence, features)`` layout. A boolean mask uses True for allowed
    positions and must broadcast to the attention score shape.
    """
    _validate_dropout(dropout_p)
    if not all(isinstance(tensor, torch.Tensor) for tensor in (query, key, value)):
        raise TypeError("query, key, and value must all be torch.Tensor values")
    if query.ndim < 2 or key.ndim < 2 or value.ndim < 2:
        raise ValueError("query, key, and value must have at least two dimensions")
    if query.shape[:-2] != key.shape[:-2] or key.shape[:-2] != value.shape[:-2]:
        raise ValueError("query, key, and value must have matching batch dimensions")
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("query and key feature dimensions must match")
    if key.shape[-2] != value.shape[-2]:
        raise ValueError("key and value sequence lengths must match")
    if query.shape[-2] == 0 or key.shape[-2] == 0:
        raise ValueError("query, key, and value sequence dimensions must be non-empty")
    if query.shape[-1] == 0 or value.shape[-1] == 0:
        raise ValueError("query, key, and value feature dimensions must be non-empty")
    if query.device != key.device or key.device != value.device:
        raise ValueError("query, key, and value must be on the same device")
    if not query.is_floating_point() or not key.is_floating_point() or not value.is_floating_point():
        raise TypeError("query, key, and value must use floating-point dtypes")
    if query.dtype != key.dtype or key.dtype != value.dtype:
        raise ValueError("query, key, and value must use the same dtype")

    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.shape[-1])
    if mask is not None:
        if not isinstance(mask, torch.Tensor):
            raise TypeError("mask must be a torch.Tensor")
        if mask.dtype != torch.bool:
            raise TypeError("mask must be boolean; True marks positions attention may use")
        try:
            broadcast_shape = torch.broadcast_shapes(scores.shape, mask.shape)
        except RuntimeError as error:
            raise ValueError("mask shape must be broadcastable to attention scores") from error
        if broadcast_shape != scores.shape:
            raise ValueError("mask shape must broadcast to, not expand, attention scores")
        allowed = mask.to(device=scores.device)
        if not allowed.expand(scores.shape).any(dim=-1).all().item():
            raise ValueError("mask must allow at least one key for every query position")
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)

    weights = F.softmax(scores, dim=-1)
    weights = F.dropout(weights, p=float(dropout_p), training=training)
    output = torch.matmul(weights, value)
    if return_weights:
        return output, weights
    return output


def _combine_masks(
    sequence_length: int,
    device: torch.device,
    causal: bool,
    mask: torch.Tensor | None,
) -> torch.Tensor | None:
    """Combine a caller mask with the lower-triangular causal constraint."""
    combined = create_causal_mask(sequence_length, device=device) if causal else None
    if mask is None:
        return combined
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise TypeError("mask must be a boolean torch.Tensor")
    mask = mask.to(device=device)
    return mask if combined is None else (mask & combined)


class SelfAttention(nn.Module):
    """Single-head self-attention with trainable query, key, and value maps."""

    def __init__(
        self,
        embedding_dim: int,
        head_dim: int | None = None,
        attention_dropout: float = 0.0,
        use_causal_mask: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        head_dim = embedding_dim if head_dim is None else head_dim
        if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
            raise ValueError("head_dim must be a positive integer")
        _validate_dropout(attention_dropout)
        if not isinstance(use_causal_mask, bool) or not isinstance(bias, bool):
            raise ValueError("use_causal_mask and bias must be booleans")
        self.embedding_dim = embedding_dim
        self.head_dim = head_dim
        self.attention_dropout = float(attention_dropout)
        self.use_causal_mask = use_causal_mask
        self.query_projection = nn.Linear(embedding_dim, head_dim, bias=bias)
        self.key_projection = nn.Linear(embedding_dim, head_dim, bias=bias)
        self.value_projection = nn.Linear(embedding_dim, head_dim, bias=bias)
        self.output_projection = nn.Linear(head_dim, embedding_dim, bias=bias)

    def forward(
        self,
        inputs: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Attend over input positions and return one output per position."""
        _validate_attention_input(inputs, self.embedding_dim)
        query = self.query_projection(inputs)
        key = self.key_projection(inputs)
        value = self.value_projection(inputs)
        combined_mask = _combine_masks(inputs.shape[1], inputs.device, self.use_causal_mask, mask)
        result = scaled_dot_product_attention(
            query,
            key,
            value,
            mask=combined_mask,
            dropout_p=self.attention_dropout,
            training=self.training,
            return_weights=return_weights,
        )
        if return_weights:
            attended, weights = result
            return self.output_projection(attended), weights
        return self.output_projection(result)


class MultiHeadAttention(nn.Module):
    """Run independent attention heads with batched tensor operations."""

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        attention_dropout: float = 0.0,
        use_causal_mask: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if isinstance(num_heads, bool) or not isinstance(num_heads, int) or num_heads <= 0:
            raise ValueError("num_heads must be a positive integer")
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        _validate_dropout(attention_dropout)
        if not isinstance(use_causal_mask, bool) or not isinstance(bias, bool):
            raise ValueError("use_causal_mask and bias must be booleans")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.attention_dropout = float(attention_dropout)
        self.use_causal_mask = use_causal_mask
        # Separate learned maps let each head form its own query/key/value view.
        self.query_projection = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        self.key_projection = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        self.value_projection = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        self.output_projection = nn.Linear(embedding_dim, embedding_dim, bias=bias)

    def _split_heads(self, vectors: torch.Tensor) -> torch.Tensor:
        """Reshape (batch, sequence, embedding) to (batch, heads, sequence, head_dim)."""
        batch_size, sequence_length, _ = vectors.shape
        return vectors.reshape(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        inputs: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return attention outputs, preserving the input shape and optionally weights."""
        _validate_attention_input(inputs, self.embedding_dim)
        batch_size, sequence_length, _ = inputs.shape
        query = self._split_heads(self.query_projection(inputs))
        key = self._split_heads(self.key_projection(inputs))
        value = self._split_heads(self.value_projection(inputs))
        combined_mask = _combine_masks(sequence_length, inputs.device, self.use_causal_mask, mask)
        result = scaled_dot_product_attention(
            query,
            key,
            value,
            mask=combined_mask,
            dropout_p=self.attention_dropout,
            training=self.training,
            return_weights=return_weights,
        )
        if return_weights:
            head_outputs, weights = result
        else:
            head_outputs = result
        merged = head_outputs.transpose(1, 2).contiguous().reshape(
            batch_size, sequence_length, self.embedding_dim
        )
        output = self.output_projection(merged)
        return (output, weights) if return_weights else output


def _validate_attention_input(inputs: torch.Tensor, embedding_dim: int) -> None:
    """Validate batch-first floating-point input for self-attention modules."""
    if not isinstance(inputs, torch.Tensor):
        raise TypeError("inputs must be a torch.Tensor")
    if inputs.ndim != 3:
        raise ValueError("inputs must have shape (batch_size, sequence_length, embedding_dim)")
    if inputs.shape[0] == 0 or inputs.shape[1] == 0:
        raise ValueError("batch and sequence dimensions must be non-empty")
    if inputs.shape[2] != embedding_dim:
        raise ValueError(f"input embedding dimension must be {embedding_dim}")
    if not inputs.is_floating_point():
        raise TypeError("attention inputs must use a floating-point dtype")
