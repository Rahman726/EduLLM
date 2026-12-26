"""CPU training engine for the separate BPE-compatible EduLLM GPT model."""

from collections.abc import Mapping
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from model.bpe_gpt import (
    BpeGPT,
    bpe_model_parameter_count,
    bpe_next_token_loss,
    load_bpe_model_config,
)
from tokenizer.bpe_tokenizer import BPETokenizer
from training.bpe_checkpoint import (
    bpe_tokenizer_fingerprint,
    load_bpe_checkpoint,
    save_bpe_checkpoint,
)
from training.bpe_dataset import (
    bpe_dataset_tokenizer_fingerprint,
    load_bpe_dataset,
    make_bpe_dataloaders,
    split_bpe_segments,
    validate_bpe_training_config,
)


ENGINE_CONFIG_KEYS = {
    "block_size", "batch_size", "train_split", "random_seed", "max_training_steps",
    "learning_rate", "weight_decay", "gradient_clipping", "evaluation_interval",
    "checkpoint_interval", "device",
}


def validate_bpe_dataset_tokenizer(
    artifact: Mapping[str, Any], tokenizer: BPETokenizer
) -> None:
    """Reject artifacts whose fingerprint or stored IDs disagree with BPE.

    Phase 12 artifacts predate the fingerprint field, so their full text is
    re-encoded as a compatibility check instead of trusting vocabulary size.
    """
    if artifact["vocab_size"] != tokenizer.vocab_size:
        raise ValueError("BPE dataset vocabulary size does not match tokenizer")
    artifact_fingerprint = artifact.get("tokenizer_fingerprint")
    current_fingerprint = bpe_dataset_tokenizer_fingerprint(tokenizer)
    if artifact_fingerprint is not None and artifact_fingerprint != current_fingerprint:
        raise ValueError("BPE dataset tokenizer fingerprint does not match loaded vocabulary")
    for segment in artifact["segments"]:
        if (
            tokenizer.decode(segment["token_ids"]) != segment["text"]
            or tokenizer.encode(segment["text"]) != segment["token_ids"]
        ):
            raise ValueError(
                f"BPE dataset sentence {segment['sentence_index']} token IDs do not match tokenizer"
            )


def validate_bpe_engine_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Require every setting used by the BPE training engine."""
    checked = validate_bpe_training_config(config)
    missing = sorted(ENGINE_CONFIG_KEYS - set(checked))
    if missing:
        raise ValueError("BPE engine config is missing: " + ", ".join(missing))
    for name in ("learning_rate", "weight_decay", "gradient_clipping"):
        value = checked[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
    if checked["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive")
    if checked["weight_decay"] < 0:
        raise ValueError("weight_decay must be non-negative")
    if checked["gradient_clipping"] <= 0:
        raise ValueError("gradient_clipping must be positive")
    return checked


def _all_finite_gradients(model: BpeGPT) -> bool:
    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    return bool(gradients) and all(
        gradient is not None and torch.isfinite(gradient).all().item()
        for gradient in gradients
    )


def bpe_training_step(
    model: BpeGPT,
    optimizer: torch.optim.Optimizer,
    batch: tuple[torch.Tensor, torch.Tensor],
    gradient_clipping: float,
) -> tuple[float, float]:
    """Run one CPU optimizer update and return loss and pre-clip gradient norm."""
    if not isinstance(model, BpeGPT):
        raise TypeError("model must be a BpeGPT instance")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not isinstance(batch, (tuple, list)) or len(batch) != 2:
        raise ValueError("batch must contain input and target tensors")
    inputs, targets = batch
    if not isinstance(inputs, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError("BPE batch values must be tensors")
    if inputs.ndim != 2 or targets.shape != inputs.shape:
        raise ValueError("BPE inputs and targets must have matching (batch, sequence) shapes")
    if isinstance(gradient_clipping, bool) or not isinstance(gradient_clipping, (int, float)):
        raise ValueError("gradient_clipping must be a positive finite number")
    if not math.isfinite(gradient_clipping) or gradient_clipping <= 0:
        raise ValueError("gradient_clipping must be a positive finite number")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = bpe_next_token_loss(logits, targets)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("BPE training loss is not finite")
    loss.backward()
    if not _all_finite_gradients(model):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("one or more BPE model gradients are not finite")
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=float(gradient_clipping), error_if_nonfinite=True
    )
    if not torch.isfinite(gradient_norm).item():
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("BPE gradient norm is not finite")
    optimizer.step()
    return float(loss.detach().item()), float(gradient_norm.detach().item())


def evaluate_bpe_loss(model: BpeGPT, loader: DataLoader) -> float:
    """Evaluate every batch without gradient tracking or parameter updates."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    try:
        with torch.no_grad():
            for inputs, targets in loader:
                logits = model(inputs)
                loss = bpe_next_token_loss(logits, targets)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("BPE evaluation loss is not finite")
                token_count = targets.numel()
                total_loss += float(loss.item()) * token_count
                total_tokens += token_count
    finally:
        model.train(was_training)
    if total_tokens == 0:
        raise ValueError("BPE evaluation loader has no target tokens")
    return total_loss / total_tokens


def evaluate_bpe_losses(
    model: BpeGPT,
    training_loader: DataLoader,
    validation_loader: DataLoader,
) -> dict[str, float]:
    """Return full-loader train and validation losses without updating weights."""
    return {
        "training_loss": evaluate_bpe_loss(model, training_loader),
        "validation_loss": evaluate_bpe_loss(model, validation_loader),
    }


def _append_history(path: Path, record: dict[str, Any]) -> None:
    """Append one run to separate BPE history using an atomic file replacement."""
    if path.exists():
        try:
            history = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"could not read BPE training history {path}: {error}") from error
        if not isinstance(history, dict) or not isinstance(history.get("runs"), list):
            raise ValueError("BPE training history must contain a runs list")
    else:
        history = {"runs": []}
    history["runs"].append(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        os.close(descriptor)
        temporary_path = Path(temporary_name)
        temporary_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def run_bpe_training(
    training_config: Mapping[str, Any],
    model_config_path: str | Path,
    dataset_path: str | Path,
    tokenizer_path: str | Path,
    checkpoint_directory: str | Path,
    history_path: str | Path,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Run a configured BPE training experiment; this is called by its CLI only."""
    config = validate_bpe_engine_config(training_config)
    tokenizer = BPETokenizer.load(tokenizer_path)
    artifact = load_bpe_dataset(dataset_path)
    validate_bpe_dataset_tokenizer(artifact, tokenizer)

    model_config = load_bpe_model_config(model_config_path, tokenizer)
    if model_config["block_size"] != config["block_size"]:
        raise ValueError("BPE model block_size must match training config block_size")
    token_segments = [segment["token_ids"] for segment in artifact["segments"]]
    train_dataset, validation_dataset, split_metadata = split_bpe_segments(
        token_segments,
        block_size=config["block_size"],
        train_split=config["train_split"],
        random_seed=config["random_seed"],
        vocab_size=tokenizer.vocab_size,
    )
    training_loader, validation_loader = make_bpe_dataloaders(
        train_dataset,
        validation_dataset,
        batch_size=config["batch_size"],
        random_seed=config["random_seed"],
    )
    model = BpeGPT(tokenizer, model_config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )

    start_step = 0
    previous_metrics: dict[str, Any] = {}
    if resume_from is not None:
        restored = load_bpe_checkpoint(resume_from, model, optimizer, tokenizer)
        stored_config = restored["training_config"]
        for key in (
            "block_size", "batch_size", "train_split", "random_seed", "learning_rate",
            "weight_decay", "gradient_clipping", "device",
        ):
            if stored_config[key] != config[key]:
                raise ValueError(f"resume config differs from checkpoint setting: {key}")
        start_step = restored["training_step"]
        previous_metrics = restored["metrics"]
        if start_step >= config["max_training_steps"]:
            raise ValueError("resume checkpoint already reached max_training_steps")

    initial_metrics = evaluate_bpe_losses(model, training_loader, validation_loader)
    initial_training_loss = previous_metrics.get(
        "initial_training_loss", initial_metrics["training_loss"]
    )
    initial_validation_loss = previous_metrics.get(
        "initial_validation_loss", initial_metrics["validation_loss"]
    )
    progress: list[dict[str, Any]] = []
    if start_step == 0:
        progress.append({"step": 0, **initial_metrics, "learning_rate": config["learning_rate"]})
    print(
        f"step={start_step}/{config['max_training_steps']} "
        f"train_loss={initial_metrics['training_loss']:.6f} "
        f"validation_loss={initial_metrics['validation_loss']:.6f} "
        f"lr={config['learning_rate']:.6g}"
    )

    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]
    loader_iterator = iter(training_loader)
    started = time.perf_counter()
    latest_metrics = initial_metrics
    latest_step_loss = initial_metrics["training_loss"]
    checkpoint_paths: list[str] = []
    for step in range(start_step + 1, config["max_training_steps"] + 1):
        try:
            batch = next(loader_iterator)
        except StopIteration:
            loader_iterator = iter(training_loader)
            batch = next(loader_iterator)
        latest_step_loss, gradient_norm = bpe_training_step(
            model, optimizer, batch, config["gradient_clipping"]
        )
        if step % config["evaluation_interval"] == 0 or step == config["max_training_steps"]:
            latest_metrics = evaluate_bpe_losses(model, training_loader, validation_loader)
            event = {
                "step": step,
                **latest_metrics,
                "step_loss": latest_step_loss,
                "gradient_norm": gradient_norm,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": time.perf_counter() - started,
            }
            progress.append(event)
            print(
                f"step={step}/{config['max_training_steps']} "
                f"train_loss={latest_metrics['training_loss']:.6f} "
                f"validation_loss={latest_metrics['validation_loss']:.6f} "
                f"lr={optimizer.param_groups[0]['lr']:.6g} "
                f"elapsed={event['elapsed_seconds']:.1f}s"
            )
        if step % config["checkpoint_interval"] == 0 or step == config["max_training_steps"]:
            checkpoint = Path(checkpoint_directory) / f"edullm_bpe_step_{step:06d}.pt"
            checkpoint_metrics = {
                "initial_training_loss": float(initial_training_loss),
                "initial_validation_loss": float(initial_validation_loss),
                "training_loss": float(latest_metrics["training_loss"]),
                "validation_loss": float(latest_metrics["validation_loss"]),
                "step_loss": float(latest_step_loss),
            }
            save_bpe_checkpoint(
                checkpoint, model, optimizer, step, config, checkpoint_metrics, tokenizer
            )
            checkpoint_paths.append(str(checkpoint))

    parameters_updated = any(
        not torch.equal(before, after.detach())
        for before, after in zip(parameters_before, model.parameters())
    )
    if not parameters_updated:
        raise RuntimeError("BPE training completed but no model parameter changed")
    result = {
        "training_step": config["max_training_steps"],
        "initial_training_loss": float(initial_training_loss),
        "final_training_loss": float(latest_metrics["training_loss"]),
        "initial_validation_loss": float(initial_validation_loss),
        "final_validation_loss": float(latest_metrics["validation_loss"]),
        "parameters_updated": parameters_updated,
        "trainable_parameters": bpe_model_parameter_count(model),
        "elapsed_seconds": time.perf_counter() - started,
        "checkpoints": checkpoint_paths,
        "split": split_metadata,
    }
    history_record = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_config": config,
        "model_config": model.config,
        "tokenizer_fingerprint": bpe_tokenizer_fingerprint(tokenizer),
        "result": result,
        "metrics": progress,
        "resumed_from": str(resume_from) if resume_from is not None else None,
    }
    _append_history(Path(history_path), history_record)
    return result
