"""Small feed-forward language model foundation for EduLLM."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from model.embeddings import TokenAndPositionEmbedding
from model.transformer_block import TransformerBlock
from model.transformer_components import LayerNormalization
from model.utils import resolve_device, validate_model_config


class EduModel(nn.Module):
    """Predict vocabulary logits with causal attention and a small MLP.

    This is not a complete Transformer block: it has one attention sublayer
    followed by the existing feed-forward path, without stacked blocks.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        self.config = validate_model_config(config)
        self.device = resolve_device(self.config["device"])
        self.embeddings = TokenAndPositionEmbedding(
            vocab_size=self.config["vocab_size"],
            embedding_dim=self.config["embedding_dim"],
            block_size=self.config["block_size"],
        )
        self.transformer_blocks = nn.ModuleList(
            TransformerBlock(
                embedding_dim=self.config["embedding_dim"],
                num_heads=self.config["num_heads"],
                feed_forward_expansion_factor=self.config["feed_forward_expansion_factor"],
                dropout=self.config["dropout"],
                attention_dropout=self.config["attention_dropout"],
                use_causal_mask=self.config["use_causal_mask"],
                attention_bias=self.config["attention_bias"],
            )
            for _ in range(self.config["num_transformer_blocks"])
        )
        self.final_layer_norm = LayerNormalization(self.config["embedding_dim"])
        self.output_projection = nn.Linear(
            self.config["embedding_dim"], self.config["vocab_size"]
        )
        self.to(self.device)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Map ``(batch, sequence)`` token IDs to ``(batch, sequence, vocab)`` logits."""
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a torch.Tensor")
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch_size, sequence_length)")
        if token_ids.shape[1] == 0:
            raise ValueError("sequence_length must be greater than zero")
        if token_ids.shape[1] > self.config["block_size"]:
            raise ValueError(
                f"sequence length {token_ids.shape[1]} exceeds block_size "
                f"{self.config['block_size']}"
            )

        embedded = self.embeddings(token_ids.to(self.device))
        hidden = embedded
        for transformer_block in self.transformer_blocks:
            hidden = transformer_block(hidden)
        normalized = self.final_layer_norm(hidden)
        return self.output_projection(normalized)


def next_token_loss(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Calculate cross-entropy for batch-first next-token logits and targets."""
    if not isinstance(logits, torch.Tensor) or not isinstance(target_ids, torch.Tensor):
        raise TypeError("logits and target_ids must both be torch.Tensor values")
    if logits.ndim != 3:
        raise ValueError("logits must have shape (batch_size, sequence_length, vocab_size)")
    if target_ids.ndim != 2:
        raise ValueError("target_ids must have shape (batch_size, sequence_length)")
    if logits.shape[:2] != target_ids.shape:
        raise ValueError("logits and target_ids must have matching batch and sequence dimensions")
    if logits.shape[0] == 0 or logits.shape[1] == 0 or logits.shape[2] == 0:
        raise ValueError("logits and target_ids dimensions must be non-empty")
    if target_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("target_ids must use torch.int32 or torch.int64")
    if torch.any(target_ids < 0).item() or torch.any(target_ids >= logits.shape[2]).item():
        raise ValueError(f"target IDs must be between 0 and {logits.shape[2] - 1}")

    # Cross entropy expects class scores in the final class dimension only
    # after flattening all batch and sequence positions into one dimension.
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1).long())
