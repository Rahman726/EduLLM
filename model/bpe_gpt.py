"""A separate decoder-only GPT model whose vocabulary comes from BPE."""

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from model.embeddings import TokenAndPositionEmbedding
from model.transformer_block import TransformerBlock
from model.transformer_components import LayerNormalization
from model.utils import count_parameters, validate_model_config
from tokenizer.bpe_tokenizer import BPETokenizer


def validate_bpe_model_config(
    config: Mapping[str, Any],
    tokenizer: BPETokenizer,
) -> dict[str, Any]:
    """Validate model dimensions and bind vocabulary size to the BPE tokenizer."""
    if not isinstance(tokenizer, BPETokenizer):
        raise TypeError("tokenizer must be a BPETokenizer")
    if not isinstance(config, Mapping):
        raise ValueError("BPE model configuration must be a JSON object")
    normalized = dict(config)
    configured_vocab_size = normalized.get("vocab_size")
    if configured_vocab_size is not None and configured_vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"configured vocab_size {configured_vocab_size} does not match BPE tokenizer "
            f"vocab_size {tokenizer.vocab_size}"
        )
    normalized["vocab_size"] = tokenizer.vocab_size
    checked = validate_model_config(normalized, vocab_size=tokenizer.vocab_size)
    if checked["model_type"] != "causal_attention":
        raise ValueError("BpeGPT requires model_type 'causal_attention'")
    if checked["device"] != "cpu":
        raise ValueError("BpeGPT training and inference are configured for CPU")
    return checked


def load_bpe_model_config(
    path: str | Path,
    tokenizer: BPETokenizer,
) -> dict[str, Any]:
    """Load the architecture settings and derive vocabulary size from BPE."""
    config_path = Path(path)
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"BPE model config not found: {config_path}") from error
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read BPE model config {config_path}: {error}") from error
    return validate_bpe_model_config(payload, tokenizer)


class BpeGPT(nn.Module):
    """Small causal decoder with token embeddings sized from the BPE tokenizer."""

    def __init__(self, tokenizer: BPETokenizer, config: Mapping[str, Any]) -> None:
        super().__init__()
        self.config = validate_bpe_model_config(config, tokenizer)
        self.tokenizer_fingerprint_source = tokenizer
        self.device = torch.device("cpu")
        self.embeddings = TokenAndPositionEmbedding(
            vocab_size=tokenizer.vocab_size,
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
            self.config["embedding_dim"], tokenizer.vocab_size
        )
        self.to(self.device)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return next-token logits shaped ``(batch, sequence, BPE vocabulary)``."""
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a torch.Tensor")
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch_size, sequence_length)")
        if token_ids.shape[0] == 0 or token_ids.shape[1] == 0:
            raise ValueError("token_ids batch and sequence dimensions must be non-empty")
        if token_ids.shape[1] > self.config["block_size"]:
            raise ValueError(
                f"sequence length {token_ids.shape[1]} exceeds block_size "
                f"{self.config['block_size']}"
            )
        embedded = self.embeddings(token_ids.to(self.device))
        hidden = embedded
        for block in self.transformer_blocks:
            hidden = block(hidden)
        return self.output_projection(self.final_layer_norm(hidden))


def bpe_next_token_loss(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Calculate cross-entropy over all BPE next-token positions."""
    if not isinstance(logits, torch.Tensor) or not isinstance(target_ids, torch.Tensor):
        raise TypeError("logits and target_ids must both be tensors")
    if logits.ndim != 3 or target_ids.ndim != 2:
        raise ValueError("expected logits (batch, sequence, vocab) and targets (batch, sequence)")
    if logits.shape[:2] != target_ids.shape or any(size == 0 for size in logits.shape):
        raise ValueError("logits and target shapes must match and be non-empty")
    if target_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("target_ids must use an integer tensor dtype")
    if torch.any(target_ids < 0).item() or torch.any(target_ids >= logits.shape[-1]).item():
        raise ValueError(f"target IDs must be between 0 and {logits.shape[-1] - 1}")
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1).long())


def bpe_model_parameter_count(model: BpeGPT) -> int:
    """Return the number of trainable model parameters."""
    return count_parameters(model, trainable_only=True)
