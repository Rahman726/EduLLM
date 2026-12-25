"""Safe checkpoint persistence for the separate BPE GPT model."""

import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any

import torch

from model.bpe_gpt import BpeGPT, validate_bpe_model_config
from tokenizer.bpe_tokenizer import BPETokenizer
from training.bpe_dataset import validate_bpe_training_config


def bpe_tokenizer_fingerprint(tokenizer: BPETokenizer) -> str:
    """Hash token bytes and merge ordering to bind checkpoints to exact BPE IDs."""
    if not isinstance(tokenizer, BPETokenizer):
        raise TypeError("tokenizer must be a BPETokenizer")
    state = {
        "tokens_hex": [token.hex() for token in tokenizer.tokens],
        "merge_rules": tokenizer.merge_rules,
    }
    encoded = json.dumps(state, separators=(",", ":"), sort_keys=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def save_bpe_checkpoint(
    path: str | Path,
    model: BpeGPT,
    optimizer: torch.optim.Optimizer,
    training_step: int,
    training_config: dict[str, Any],
    metrics: dict[str, Any],
    tokenizer: BPETokenizer,
) -> Path:
    """Atomically save a BPE model without overwriting an existing checkpoint."""
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite BPE checkpoint: {destination}")
    if not isinstance(model, BpeGPT):
        raise TypeError("model must be a BpeGPT instance")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if isinstance(training_step, bool) or not isinstance(training_step, int) or training_step < 0:
        raise ValueError("training_step must be a non-negative integer")
    if not isinstance(tokenizer, BPETokenizer):
        raise TypeError("tokenizer must be a BPETokenizer")
    if model.config["vocab_size"] != tokenizer.vocab_size:
        raise ValueError("model and BPE tokenizer vocabulary sizes do not match")
    checked_training = validate_bpe_training_config(training_config)
    checked_model = validate_bpe_model_config(model.config, tokenizer)
    if not isinstance(metrics, dict):
        raise TypeError("metrics must be a dictionary")
    for name, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not torch.isfinite(torch.tensor(float(value))).item():
            raise ValueError(f"checkpoint metric {name!r} must be a finite number")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        descriptor, temp_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        os.close(descriptor)
        temp_path = Path(temp_name)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "training_step": training_step,
                "model_config": checked_model,
                "training_config": checked_training,
                "metrics": metrics,
                "tokenizer_fingerprint": bpe_tokenizer_fingerprint(tokenizer),
            },
            temp_path,
        )
        os.link(temp_path, destination)
        temp_path.unlink()
        return destination
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def load_bpe_checkpoint(
    path: str | Path,
    model: BpeGPT,
    optimizer: torch.optim.Optimizer,
    tokenizer: BPETokenizer,
) -> dict[str, Any]:
    """Restore model and optimizer state only for the exact matching tokenizer."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"BPE checkpoint not found: {source}")
    try:
        payload = torch.load(source, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
        raise ValueError(f"could not read BPE checkpoint {source}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("BPE checkpoint must contain a dictionary")
    required = {
        "model_state_dict", "optimizer_state_dict", "training_step", "model_config",
        "training_config", "metrics", "tokenizer_fingerprint",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError("BPE checkpoint is missing: " + ", ".join(missing))
    if payload["tokenizer_fingerprint"] != bpe_tokenizer_fingerprint(tokenizer):
        raise ValueError("BPE checkpoint tokenizer fingerprint does not match loaded vocabulary")
    saved_model_config = validate_bpe_model_config(payload["model_config"], tokenizer)
    if saved_model_config != model.config:
        raise ValueError("BPE checkpoint model config does not match the current model")
    saved_training_config = validate_bpe_training_config(payload["training_config"])
    step = payload["training_step"]
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("BPE checkpoint training_step must be a non-negative integer")
    if not isinstance(payload["metrics"], dict):
        raise ValueError("BPE checkpoint metrics must be a dictionary")
    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    except (RuntimeError, TypeError, ValueError, KeyError) as error:
        raise ValueError(f"BPE checkpoint state is incompatible: {error}") from error
    return {
        "training_step": step,
        "model_config": saved_model_config,
        "training_config": saved_training_config,
        "metrics": payload["metrics"],
    }
