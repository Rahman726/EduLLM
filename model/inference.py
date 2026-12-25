"""Load a trained EduLLM checkpoint and its character vocabulary for inference."""

import json
import math
from pathlib import Path
import re
from typing import Any

import torch

from model.checkpoint import load_checkpoint
from model.edu_model import EduModel
from model.utils import ARCHITECTURE_KEYS, load_model_config, validate_model_config
from tokenizer.basic_tokenizer import CharacterTokenizer


CHECKPOINT_PATTERN = re.compile(r"^edullm_step_(\d+)\.pt$")


def load_tokenizer(vocabulary_path: str | Path) -> CharacterTokenizer:
    """Load and validate the Phase 3 vocabulary JSON."""
    path = Path(vocabulary_path)
    if not path.is_file():
        raise FileNotFoundError(f"tokenizer vocabulary file not found: {path}")
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read tokenizer vocabulary {path}: {error}") from error
    if not isinstance(saved, dict) or not isinstance(saved.get("vocabulary"), list):
        raise ValueError("vocab.json must contain a vocabulary list")
    vocabulary = saved["vocabulary"]
    if not vocabulary or any(not isinstance(character, str) or len(character) != 1 for character in vocabulary):
        raise ValueError("vocab.json vocabulary must contain single-character strings")
    if len(set(vocabulary)) != len(vocabulary):
        raise ValueError("vocab.json vocabulary contains duplicate characters")
    tokenizer = CharacterTokenizer.from_vocabulary(vocabulary)
    if tokenizer.vocab != vocabulary or saved.get("char_to_id") != tokenizer.char_to_id:
        raise ValueError("vocab.json character mapping does not match its vocabulary")
    return tokenizer


def _trained_step_and_config(checkpoint_path: Path) -> tuple[int, dict[str, Any]]:
    """Read safe checkpoint metadata and reject model-only/random checkpoints."""
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"could not inspect checkpoint {checkpoint_path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a dictionary")
    required = {
        "training_step",
        "training_config",
        "metrics",
        "model_config",
        "model_state_dict",
        "optimizer_state_dict",
    }
    if not required.issubset(payload):
        raise ValueError("checkpoint is not a training checkpoint; training metadata is missing")
    step = payload["training_step"]
    if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
        raise ValueError("checkpoint training_step must be greater than zero")
    if not isinstance(payload["metrics"], dict):
        raise ValueError("checkpoint training metrics are invalid")
    for metric_name in ("training_loss", "validation_loss"):
        metric = payload["metrics"].get(metric_name)
        if isinstance(metric, bool) or not isinstance(metric, (int, float)) or not math.isfinite(metric):
            raise ValueError(f"checkpoint is missing a finite {metric_name} training metric")
    model_config = validate_model_config(payload["model_config"])
    return step, model_config


def load_trained_model(
    checkpoint_directory: str | Path,
    vocabulary_path: str | Path,
    model_config_path: str | Path,
) -> tuple[EduModel, CharacterTokenizer, dict[str, Any]]:
    """Load the newest compatible trained checkpoint on CPU; never random-init silently."""
    checkpoint_dir = Path(checkpoint_directory)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"checkpoint directory not found: {checkpoint_dir}")
    tokenizer = load_tokenizer(vocabulary_path)
    expected_config = load_model_config(model_config_path, vocab_size=len(tokenizer.vocab))
    candidates: list[tuple[int, Path]] = []
    for path in checkpoint_dir.glob("edullm_step_*.pt"):
        match = CHECKPOINT_PATTERN.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    candidates.sort(key=lambda item: item[0], reverse=True)
    if not candidates:
        raise FileNotFoundError(
            f"no trained EduLLM checkpoints matching edullm_step_*.pt in {checkpoint_dir}"
        )

    errors: list[str] = []
    for filename_step, path in candidates:
        try:
            saved_step, saved_config = _trained_step_and_config(path)
            if filename_step != saved_step:
                raise ValueError(
                    f"filename step {filename_step} does not match checkpoint step {saved_step}"
                )
            mismatches = [
                key for key in ARCHITECTURE_KEYS if saved_config[key] != expected_config[key]
            ]
            if mismatches:
                raise ValueError("incompatible model config: " + ", ".join(mismatches))
            model, loaded_config = load_checkpoint(
                path, expected_config=expected_config, device="cpu"
            )
            model.eval()
            if next(model.parameters()).device.type != "cpu":
                raise RuntimeError("inference model was not loaded on CPU")
            return model, tokenizer, {
                "checkpoint_path": path,
                "training_step": saved_step,
                "model_config": loaded_config,
            }
        except (OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
            errors.append(f"{path.name}: {error}")

    details = "; ".join(errors)
    raise ValueError(f"no compatible trained checkpoint could be loaded: {details}")
