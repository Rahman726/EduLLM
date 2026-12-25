"""Reusable residual, dropout, and layer-normalization components."""

import torch
from torch import nn


class LayerNormalization(nn.Module):
    """Normalize the final feature dimension of a batch-first tensor."""

    def __init__(self, feature_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        if isinstance(feature_dim, bool) or not isinstance(feature_dim, int) or feature_dim <= 0:
            raise ValueError("feature_dim must be a positive integer")
        if not isinstance(eps, (int, float)) or isinstance(eps, bool) or eps <= 0:
            raise ValueError("eps must be a positive number")
        self.feature_dim = feature_dim
        self.normalization = nn.LayerNorm(feature_dim, eps=float(eps))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Normalize values whose final dimension matches ``feature_dim``."""
        if not isinstance(values, torch.Tensor):
            raise TypeError("values must be a torch.Tensor")
        if values.ndim < 2 or values.shape[-1] != self.feature_dim:
            raise ValueError(f"values must have a final dimension of {self.feature_dim}")
        return self.normalization(values)


class ResidualConnection(nn.Module):
    """Add a sublayer result to its input, then apply dropout and normalization."""

    def __init__(self, feature_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
            raise ValueError("dropout must be a number in the range [0, 1)")
        self.dropout = nn.Dropout(float(dropout))
        self.normalization = LayerNormalization(feature_dim)

    def forward(self, inputs: torch.Tensor, sublayer_output: torch.Tensor) -> torch.Tensor:
        """Apply ``LayerNorm(inputs + Dropout(sublayer_output))``."""
        if not isinstance(inputs, torch.Tensor) or not isinstance(sublayer_output, torch.Tensor):
            raise TypeError("inputs and sublayer_output must both be torch.Tensor values")
        if inputs.shape != sublayer_output.shape:
            raise ValueError("inputs and sublayer_output must have identical shapes")
        return self.normalization(inputs + self.dropout(sublayer_output))
