"""Safe state-dict checkpoint save and load helpers."""

import os
import pickle
from pathlib import Path
import tempfile
from typing import Any

import torch

from model.edu_model import EduModel
from model.utils import ARCHITECTURE_KEYS, resolve_device, validate_model_config


def save_checkpoint(
    model: EduModel,
    path: str | Path,
    config: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Save a model state dict and config; refuse replacement unless opted in."""
    if not isinstance(model, EduModel):
        raise TypeError("model must be an EduModel instance")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a bool")
    destination = Path(path)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"checkpoint already exists: {destination}; pass overwrite=True to replace it")
    saved_config = validate_model_config(config if config is not None else model.config)
    if any(saved_config[key] != model.config[key] for key in ARCHITECTURE_KEYS):
        raise ValueError("checkpoint config does not match the model architecture")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        os.close(descriptor)
        temporary_path = Path(temporary_name)
        torch.save(
            {"model_state_dict": model.state_dict(), "model_config": saved_config},
            temporary_path,
        )

        if overwrite:
            os.replace(temporary_path, destination)
        else:
            # A hard link creates the final path atomically and fails if another
            # process created it after the initial existence check.
            os.link(temporary_path, destination)
            temporary_path.unlink()
        return destination
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_checkpoint(
    path: str | Path,
    expected_config: dict[str, Any] | None = None,
    device: str | torch.device | None = None,
) -> tuple[EduModel, dict[str, Any]]:
    """Load a checkpoint safely and check optional architecture compatibility."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"checkpoint file not found: {source}")
    target_device = resolve_device(device or "cpu")
    try:
        checkpoint = torch.load(source, map_location=target_device, weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
        raise ValueError(f"could not read checkpoint {source}: {error}") from error

    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must contain a dictionary")
    if "model_state_dict" not in checkpoint or "model_config" not in checkpoint:
        raise ValueError("checkpoint must contain model_state_dict and model_config")
    saved_config = validate_model_config(checkpoint["model_config"])

    if expected_config is not None:
        expected = validate_model_config(expected_config)
        mismatches = [key for key in ARCHITECTURE_KEYS if saved_config[key] != expected[key]]
        if mismatches:
            raise ValueError(
                "checkpoint architecture is incompatible with expected config: "
                + ", ".join(mismatches)
            )

    try:
        model = EduModel({**saved_config, "device": str(target_device)})
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except (RuntimeError, TypeError, ValueError, KeyError) as error:
        raise ValueError(f"checkpoint model state is incompatible: {error}") from error
    return model, saved_config
