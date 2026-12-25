"""CPU-oriented next-token training loop for the EduLLM model."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from collections.abc import Mapping
from typing import Any

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.edu_model import EduModel, next_token_loss
from model.utils import count_parameters, load_model_config
from training.checkpoint import load_training_checkpoint, save_training_checkpoint
from training.config import load_training_config, validate_training_config
from training.dataset import load_token_ids, split_token_ids


def _finite_gradients(model: EduModel) -> bool:
    """Return whether every present trainable gradient is finite."""
    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    return bool(gradients) and all(
        gradient is not None and torch.isfinite(gradient).all().item()
        for gradient in gradients
    )


def training_step(
    model: EduModel,
    optimizer: torch.optim.Optimizer,
    batch: tuple[torch.Tensor, torch.Tensor],
    gradient_clipping: float,
) -> tuple[float, float]:
    """Run one optimizer update and return loss and pre-clip gradient norm."""
    inputs, targets = batch
    if not isinstance(inputs, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError("training batch must contain input and target tensors")
    if inputs.ndim != 2 or targets.ndim != 2 or inputs.shape != targets.shape:
        raise ValueError("training inputs and targets must have matching (batch, sequence) shapes")
    if isinstance(gradient_clipping, bool) or not isinstance(gradient_clipping, (int, float)):
        raise ValueError("gradient_clipping must be a positive number")
    if not 0 < gradient_clipping < float("inf"):
        raise ValueError("gradient_clipping must be a finite positive number")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = next_token_loss(logits, targets)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("training loss is not finite")
    loss.backward()
    if not _finite_gradients(model):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("one or more model gradients are not finite")
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=float(gradient_clipping), error_if_nonfinite=True
    )
    if not torch.isfinite(gradient_norm).item():
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("gradient norm is not finite")
    optimizer.step()
    return float(loss.detach().item()), float(gradient_norm.detach().item())


def _mean_loader_loss(
    model: EduModel,
    loader: DataLoader,
    evaluation_batches: int,
) -> float:
    """Average loss over a bounded number of batches without updating weights."""
    losses: list[float] = []
    for batch_index, (inputs, targets) in enumerate(loader):
        if batch_index >= evaluation_batches:
            break
        logits = model(inputs)
        loss = next_token_loss(logits, targets)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("evaluation loss is not finite")
        losses.append(float(loss.item()))
    if not losses:
        raise ValueError("evaluation loader did not provide any batches")
    return sum(losses) / len(losses)


def evaluate_losses(
    model: EduModel,
    training_loader: DataLoader,
    validation_loader: DataLoader,
    evaluation_batches: int,
) -> dict[str, float]:
    """Evaluate train and validation loss with no gradients or weight updates."""
    if isinstance(evaluation_batches, bool) or not isinstance(evaluation_batches, int) or evaluation_batches <= 0:
        raise ValueError("evaluation_batches must be a positive integer")
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            return {
                "training_loss": _mean_loader_loss(model, training_loader, evaluation_batches),
                "validation_loss": _mean_loader_loss(model, validation_loader, evaluation_batches),
            }
    finally:
        model.train(was_training)


def _save_history(history_path: Path, run_record: dict[str, Any]) -> None:
    """Append one run record to JSON history using an atomic file replacement."""
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"could not read training history {history_path}: {error}") from error
        if not isinstance(history, dict) or not isinstance(history.get("runs"), list):
            raise ValueError(f"training history has an invalid structure: {history_path}")
    else:
        history = {"runs": []}
    history["runs"].append(run_record)

    history_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{history_path.name}.", suffix=".tmp", dir=history_path.parent
        )
        os.close(descriptor)
        temporary_path = Path(temporary_name)
        temporary_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary_path, history_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def run_training(
    training_config: Mapping[str, Any],
    model_config: Mapping[str, Any],
    encoded_dataset_path: str | Path,
    checkpoint_directory: str | Path,
    history_path: str | Path,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Train up to the configured step limit, evaluate, and save artifacts."""
    config = validate_training_config(training_config)
    if config["device"] != "cpu":
        raise ValueError("run_training only supports CPU execution")
    if config["block_size"] != model_config["max_sequence_length"]:
        raise ValueError("training block_size must match the model max_sequence_length")
    random.seed(config["random_seed"])
    torch.manual_seed(config["random_seed"])
    model = EduModel(model_config)
    if model.device.type != "cpu":
        raise RuntimeError("CPU-only training was requested but the model is not on CPU")

    tokens = load_token_ids(encoded_dataset_path, vocab_size=model.config["vocab_size"])
    train_dataset, validation_dataset = split_token_ids(
        tokens,
        block_size=config["block_size"],
        train_split=config["train_split"],
        validation_split=config["validation_split"],
        random_seed=config["random_seed"],
        vocab_size=model.config["vocab_size"],
    )
    generator = torch.Generator(device="cpu").manual_seed(config["random_seed"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=generator,
    )
    training_evaluation_loader = DataLoader(
        train_dataset, batch_size=config["batch_size"], shuffle=False
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=config["batch_size"], shuffle=False
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    start_step = 0
    resume_metrics: dict[str, Any] = {}
    if resume_from is not None:
        restored = load_training_checkpoint(resume_from, model, optimizer)
        stored_config = restored["training_config"]
        for key in (
            "block_size",
            "batch_size",
            "train_split",
            "validation_split",
            "learning_rate",
            "weight_decay",
            "gradient_clipping",
            "random_seed",
            "device",
        ):
            if stored_config[key] != config[key]:
                raise ValueError(f"resume config differs from checkpoint setting: {key}")
        start_step = restored["training_step"]
        resume_metrics = restored["metrics"]
        if start_step >= config["max_training_steps"]:
            raise ValueError("resume checkpoint has already reached max_training_steps")

    initial_metrics = evaluate_losses(
        model, training_evaluation_loader, validation_loader, config["evaluation_batches"]
    )
    initial_training_loss = resume_metrics.get("initial_training_loss", initial_metrics["training_loss"])
    progress: list[dict[str, Any]] = []
    if start_step == 0:
        progress.append(
            {
                "step": 0,
                **initial_metrics,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": 0.0,
            }
        )

    started = time.perf_counter()
    print(
        f"step={start_step}/{config['max_training_steps']} "
        f"train_loss={initial_metrics['training_loss']:.6f} "
        f"validation_loss={initial_metrics['validation_loss']:.6f} "
        f"lr={optimizer.param_groups[0]['lr']:.6g} elapsed=0.0s"
    )
    loader_iterator = iter(train_loader)
    last_step_loss = float(initial_metrics["training_loss"])
    last_metrics = initial_metrics
    checkpoint_paths: list[str] = []
    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]

    for step in range(start_step + 1, config["max_training_steps"] + 1):
        try:
            batch = next(loader_iterator)
        except StopIteration:
            loader_iterator = iter(train_loader)
            batch = next(loader_iterator)
        last_step_loss, gradient_norm = training_step(
            model, optimizer, batch, config["gradient_clipping"]
        )
        should_evaluate = (
            step % config["evaluation_interval"] == 0
            or step == config["max_training_steps"]
        )
        if should_evaluate:
            last_metrics = evaluate_losses(
                model,
                training_evaluation_loader,
                validation_loader,
                config["evaluation_batches"],
            )
            elapsed = time.perf_counter() - started
            event = {
                "step": step,
                **last_metrics,
                "step_loss": last_step_loss,
                "gradient_norm": gradient_norm,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": elapsed,
            }
            progress.append(event)
            print(
                f"step={step}/{config['max_training_steps']} "
                f"train_loss={last_metrics['training_loss']:.6f} "
                f"validation_loss={last_metrics['validation_loss']:.6f} "
                f"lr={optimizer.param_groups[0]['lr']:.6g} elapsed={elapsed:.1f}s"
            )

        if step % config["checkpoint_interval"] == 0 or step == config["max_training_steps"]:
            checkpoint_path = Path(checkpoint_directory) / f"edullm_step_{step:06d}.pt"
            metrics = {
                "initial_training_loss": initial_training_loss,
                "training_loss": last_metrics["training_loss"],
                "validation_loss": last_metrics["validation_loss"],
                "step_loss": last_step_loss,
            }
            save_training_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                step,
                config,
                metrics,
            )
            checkpoint_paths.append(str(checkpoint_path))

    parameters_updated = any(
        not torch.equal(before, after.detach())
        for before, after in zip(parameters_before, model.parameters())
    )
    if not parameters_updated:
        raise RuntimeError("training completed but no model parameter changed")
    elapsed_total = time.perf_counter() - started
    result = {
        "initial_training_loss": float(initial_training_loss),
        "final_training_loss": float(last_metrics["training_loss"]),
        "validation_loss": float(last_metrics["validation_loss"]),
        "last_step_loss": float(last_step_loss),
        "training_step": config["max_training_steps"],
        "parameters_updated": parameters_updated,
        "trainable_parameters": count_parameters(model, trainable_only=True),
        "elapsed_seconds": elapsed_total,
        "checkpoints": checkpoint_paths,
        "progress": progress,
    }
    history_record = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_config": config,
        "model_config": model.config,
        "result": {key: value for key, value in result.items() if key != "progress"},
        "metrics": progress,
        "resumed_from": str(resume_from) if resume_from is not None else None,
    }
    _save_history(Path(history_path), history_record)
    return result


def main() -> None:
    """Load project configuration and run the configured CPU experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-config", type=Path,
        help="training JSON (defaults to config/training_config.json)",
    )
    parser.add_argument(
        "--model-config", type=Path,
        help="model JSON (defaults to config/model_config.json)",
    )
    parser.add_argument(
        "--encoded-dataset", type=Path,
        help="encoded IDs (defaults to data/encoded_dataset.txt)",
    )
    parser.add_argument(
        "--vocab-file", type=Path,
        help="vocabulary JSON matching the encoded dataset (defaults to data/vocab.json)",
    )
    parser.add_argument(
        "--checkpoint-dir", type=Path,
        help="checkpoint output directory (defaults to checkpoints)",
    )
    parser.add_argument(
        "--history-path", type=Path,
        help="history JSON (defaults to checkpoints/training_history.json)",
    )
    parser.add_argument("--resume", type=Path, help="resume from a training checkpoint")
    parser.add_argument(
        "--max-steps",
        type=int,
        help="override configured maximum steps (use a larger value when resuming)",
    )
    args = parser.parse_args()

    training_config_path = args.training_config or PROJECT_ROOT / "config" / "training_config.json"
    model_config_path = args.model_config or PROJECT_ROOT / "config" / "model_config.json"
    encoded_dataset_path = args.encoded_dataset or PROJECT_ROOT / "data" / "encoded_dataset.txt"
    checkpoint_directory = args.checkpoint_dir or PROJECT_ROOT / "checkpoints"
    history_path = args.history_path or checkpoint_directory / "training_history.json"

    training_config = load_training_config(training_config_path)
    if args.max_steps is not None:
        training_config["max_training_steps"] = args.max_steps
        training_config = validate_training_config(training_config)
    vocabulary_path = args.vocab_file or PROJECT_ROOT / "data" / "vocab.json"
    vocabulary_data = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    model_config = load_model_config(
        model_config_path,
        vocab_size=len(vocabulary_data["vocabulary"]),
    )
    run_training(
        training_config,
        model_config,
        encoded_dataset_path,
        checkpoint_directory,
        history_path,
        resume_from=args.resume,
    )


if __name__ == "__main__":
    main()
