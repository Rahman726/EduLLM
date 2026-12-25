"""Training checkpoint persistence, including optimizer and resume metadata."""

import os
import pickle
from pathlib import Path
import tempfile
from typing import Any

import torch

from model.edu_model import EduModel
from model.utils import ARCHITECTURE_KEYS, validate_model_config
from training.config import validate_training_config


def save_training_checkpoint(
    path: str | Path,
    model: EduModel,
    optimizer: torch.optim.Optimizer,
    training_step: int,
    training_config: dict[str, Any],
    metrics: dict[str, Any],
) -> Path:
    """Save model, optimizer, step, configs, and metrics without overwriting."""
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing training checkpoint: {destination}")
    if not isinstance(model, EduModel):
        raise TypeError("model must be an EduModel instance")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if isinstance(training_step, bool) or not isinstance(training_step, int) or training_step < 0:
        raise ValueError("training_step must be a non-negative integer")
    checked_training_config = validate_training_config(training_config)
    checked_model_config = validate_model_config(model.config)
    if not isinstance(metrics, dict):
        raise TypeError("metrics must be a dictionary")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        os.close(descriptor)
        temporary_path = Path(temporary_name)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "training_step": training_step,
                "model_config": checked_model_config,
                "training_config": checked_training_config,
                "metrics": metrics,
            },
            temporary_path,
        )
        # Hard-linking the completed temporary file is atomic and will fail if
        # another process has created the destination in the meantime.
        os.link(temporary_path, destination)
        temporary_path.unlink()
        return destination
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_training_checkpoint(
    path: str | Path,
    model: EduModel,
    optimizer: torch.optim.Optimizer,
) -> dict[str, Any]:
    """Restore a training run into an existing model and optimizer."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"training checkpoint not found: {source}")
    try:
        payload = torch.load(source, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
        raise ValueError(f"could not read training checkpoint {source}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("training checkpoint must contain a dictionary")
    required = {
        "model_state_dict",
        "optimizer_state_dict",
        "training_step",
        "model_config",
        "training_config",
        "metrics",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"training checkpoint is missing: {', '.join(missing)}")

    checkpoint_model_config = validate_model_config(payload["model_config"])
    mismatches = [
        name
        for name in ARCHITECTURE_KEYS
        if checkpoint_model_config[name] != model.config[name]
    ]
    if mismatches:
        raise ValueError("checkpoint model config is incompatible: " + ", ".join(mismatches))
    checked_training_config = validate_training_config(payload["training_config"])
    step = payload["training_step"]
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("checkpoint training_step must be a non-negative integer")
    if not isinstance(payload["metrics"], dict):
        raise ValueError("checkpoint metrics must be a dictionary")

    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    except (RuntimeError, TypeError, ValueError, KeyError) as error:
        raise ValueError(f"checkpoint state is incompatible: {error}") from error
    return {
        "training_step": step,
        "training_config": checked_training_config,
        "model_config": checkpoint_model_config,
        "metrics": payload["metrics"],
    }
