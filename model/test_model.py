"""Run one synthetic CPU forward pass; this script does not train the model."""

import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.edu_model import EduModel, next_token_loss
from model.utils import count_parameters, load_model_config


def main() -> None:
    """Load project settings and demonstrate model output and loss shapes."""
    torch.manual_seed(42)
    vocab_path = PROJECT_ROOT / "data" / "vocab.json"
    vocab_data = json.loads(vocab_path.read_text(encoding="utf-8"))
    vocabulary = vocab_data["vocabulary"]
    mapping = vocab_data["char_to_id"]
    if not isinstance(vocabulary, list) or len(mapping) != len(vocabulary):
        raise ValueError("vocab.json must contain matching vocabulary and char_to_id entries")
    if set(mapping.values()) != set(range(len(vocabulary))):
        raise ValueError("vocab.json character IDs must be contiguous and match vocabulary size")

    config = load_model_config(
        PROJECT_ROOT / "config" / "model_config.json", vocab_size=len(vocabulary)
    )
    model = EduModel(config)
    model.eval()
    batch_size = 2
    inputs = torch.randint(
        low=0,
        high=config["vocab_size"],
        size=(batch_size, config["block_size"]),
        device=model.device,
    )
    targets = torch.randint(
        low=0,
        high=config["vocab_size"],
        size=(batch_size, config["block_size"]),
        device=model.device,
    )

    with torch.no_grad():
        logits = model(inputs)
        loss = next_token_loss(logits, targets)
    if not torch.isfinite(logits).all().item() or not torch.isfinite(loss).item():
        raise RuntimeError("model demonstration produced a non-finite output")

    print(f"Device: {model.device}")
    print(f"Input shape: {tuple(inputs.shape)}")
    print(f"Output shape: {tuple(logits.shape)}")
    print(f"Synthetic target shape: {tuple(targets.shape)}")
    print(f"Sample cross-entropy loss: {loss.item():.6f}")
    print(f"Trainable parameters: {count_parameters(model, trainable_only=True):,}")
    print("All logits and loss are finite. No training was performed.")


if __name__ == "__main__":
    main()
