"""Configuration, device, and reporting utilities for EduLLM models."""

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn


MODEL_CONFIG_KEYS = {
    "vocab_size",
    "embedding_dim",
    "block_size",
    "hidden_dim",
    "dropout",
    "model_type",
    "device",
}
ATTENTION_CONFIG_DEFAULTS = {
    # One head keeps existing Phase 5 configs valid for any embedding width.
    "num_heads": 1,
    "use_causal_mask": True,
    "attention_bias": True,
}
TRANSFORMER_CONFIG_DEFAULTS = {
    "num_transformer_blocks": 1,
}
ARCHITECTURE_KEYS = (
    "vocab_size",
    "embedding_dim",
    "block_size",
    "hidden_dim",
    "dropout",
    "model_type",
    "num_heads",
    "attention_dropout",
    "use_causal_mask",
    "attention_bias",
    "num_transformer_blocks",
    "feed_forward_expansion_factor",
    "max_sequence_length",
)


def validate_model_config(
    config: Mapping[str, Any], vocab_size: int | None = None
) -> dict[str, Any]:
    """Validate required model settings and optionally match the tokenizer size."""
    if not isinstance(config, Mapping):
        raise ValueError("model configuration must be a JSON object")
    missing = sorted(MODEL_CONFIG_KEYS - set(config))
    if missing:
        raise ValueError(f"model configuration is missing: {', '.join(missing)}")

    # Validate these before deriving legacy defaults from their values.
    for name in ("vocab_size", "embedding_dim", "block_size", "hidden_dim"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    normalized = dict(config)
    for name, default in ATTENTION_CONFIG_DEFAULTS.items():
        normalized.setdefault(name, default)
    normalized.setdefault("attention_dropout", normalized["dropout"])
    for name, default in TRANSFORMER_CONFIG_DEFAULTS.items():
        normalized.setdefault(name, default)
    normalized.setdefault(
        "feed_forward_expansion_factor",
        max(1, math.ceil(normalized["hidden_dim"] / normalized["embedding_dim"])),
    )
    normalized.setdefault("max_sequence_length", normalized["block_size"])

    for name in (
        "vocab_size",
        "embedding_dim",
        "block_size",
        "hidden_dim",
        "num_heads",
        "num_transformer_blocks",
        "feed_forward_expansion_factor",
        "max_sequence_length",
    ):
        value = normalized[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if normalized["embedding_dim"] % normalized["num_heads"] != 0:
        raise ValueError("embedding_dim must be divisible by num_heads")
    if normalized["max_sequence_length"] != normalized["block_size"]:
        raise ValueError("max_sequence_length must match block_size")
    if "feed_forward_expansion_factor" in config and (
        normalized["hidden_dim"]
        != normalized["embedding_dim"] * normalized["feed_forward_expansion_factor"]
    ):
        raise ValueError("hidden_dim must equal embedding_dim times feed_forward_expansion_factor")
    if vocab_size is not None:
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
            raise ValueError("tokenizer vocab_size must be a positive integer")
        if config["vocab_size"] != vocab_size:
            raise ValueError(
                f"model vocab_size {config['vocab_size']} does not match tokenizer "
                f"vocab_size {vocab_size}"
            )

    dropout = config["dropout"]
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
        raise ValueError("dropout must be a number in the range [0, 1)")
    if not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("dropout must be a finite number in the range [0, 1)")
    if normalized["model_type"] not in ("feed_forward", "causal_attention"):
        raise ValueError("model_type must be 'feed_forward' or 'causal_attention'")
    attention_dropout = normalized["attention_dropout"]
    if (
        isinstance(attention_dropout, bool)
        or not isinstance(attention_dropout, (int, float))
        or not math.isfinite(attention_dropout)
        or not 0 <= attention_dropout < 1
    ):
        raise ValueError("attention_dropout must be a finite number in the range [0, 1)")
    for name in ("use_causal_mask", "attention_bias"):
        if not isinstance(normalized[name], bool):
            raise ValueError(f"{name} must be a boolean")
    if normalized["device"] not in ("cpu", "cuda", "auto"):
        raise ValueError("device must be 'cpu', 'cuda', or 'auto'")
    return normalized


def load_model_config(path: str | Path, vocab_size: int | None = None) -> dict[str, Any]:
    """Read JSON model settings and validate them before model construction."""
    config_path = Path(path)
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"model configuration not found: {config_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in model configuration {config_path}: {error}") from error
    return validate_model_config(config, vocab_size=vocab_size)


def resolve_device(requested: str | torch.device = "cpu") -> torch.device:
    """Choose the requested device, falling back to CPU when CUDA is unavailable."""
    requested_name = str(requested)
    if requested_name == "auto":
        requested_name = "cuda" if torch.cuda.is_available() else "cpu"
    if requested_name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    if requested_name not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu', 'cuda', or 'auto'")
    return torch.device(requested_name)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Count model parameters, optionally counting only trainable values."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


def model_summary(model: nn.Module) -> str:
    """Return a compact text summary with parameter totals and device."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    parameter = next(model.parameters(), None)
    device = str(parameter.device) if parameter is not None else "no parameters"
    trainable = count_parameters(model, trainable_only=True)
    total = count_parameters(model)
    return f"{model.__class__.__name__}: {trainable:,} trainable / {total:,} total parameters; device={device}"
