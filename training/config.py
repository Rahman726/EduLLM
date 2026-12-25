"""Validation and loading for the Phase 8 training settings."""

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any


REQUIRED_TRAINING_KEYS = {
    "block_size",
    "batch_size",
    "train_split",
    "validation_split",
    "learning_rate",
    "max_training_steps",
    "evaluation_interval",
    "evaluation_batches",
    "weight_decay",
    "gradient_clipping",
    "random_seed",
    "checkpoint_interval",
    "device",
}


def validate_training_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate training settings and return a plain dictionary."""
    if not isinstance(config, Mapping):
        raise ValueError("training configuration must be a JSON object")
    missing = sorted(REQUIRED_TRAINING_KEYS - set(config))
    if missing:
        raise ValueError(f"training configuration is missing: {', '.join(missing)}")

    for name in (
        "block_size",
        "batch_size",
        "max_training_steps",
        "evaluation_interval",
        "evaluation_batches",
        "checkpoint_interval",
    ):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(config["random_seed"], bool) or not isinstance(config["random_seed"], int):
        raise ValueError("random_seed must be a non-negative integer")
    if config["random_seed"] < 0:
        raise ValueError("random_seed must be a non-negative integer")

    for name in ("train_split", "validation_split"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number between 0 and 1")
        if not math.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"{name} must be a finite number greater than 0 and less than 1")
    if not math.isclose(config["train_split"] + config["validation_split"], 1.0, abs_tol=1e-9):
        raise ValueError("train_split and validation_split must add up to 1.0")

    for name, lower_inclusive in (("learning_rate", False), ("weight_decay", True), ("gradient_clipping", False)):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite non-negative number")
        if value < 0 or (not lower_inclusive and value == 0):
            qualifier = "non-negative" if lower_inclusive else "positive"
            raise ValueError(f"{name} must be {qualifier}")
    if config["device"] != "cpu":
        raise ValueError("device must be 'cpu'; Phase 8 is configured for CPU-only execution")
    return dict(config)


def load_training_config(path: str | Path) -> dict[str, Any]:
    """Read a JSON training config and return its validated settings."""
    config_path = Path(path)
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"training configuration not found: {config_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in training configuration {config_path}: {error}") from error
    return validate_training_config(data)
