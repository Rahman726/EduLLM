"""Demonstrate the Phase 4 dataset and CPU DataLoader without model training."""

import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

# Allow this file to be launched directly from the project root or elsewhere.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.dataset import load_token_ids, load_training_config, split_token_ids


def main() -> None:
    """Load the encoded text, print one batch, and verify target alignment."""
    data_directory = PROJECT_ROOT / "data"
    config = load_training_config(PROJECT_ROOT / "config" / "training_config.json")
    vocab_data = json.loads((data_directory / "vocab.json").read_text(encoding="utf-8"))
    vocab_size = len(vocab_data["vocabulary"])
    token_ids = load_token_ids(data_directory / "encoded_dataset.txt", vocab_size=vocab_size)
    train_dataset, validation_dataset = split_token_ids(
        token_ids,
        block_size=config["block_size"],
        train_split=config["train_split"],
        validation_split=config["validation_split"],
        random_seed=config["random_seed"],
        vocab_size=vocab_size,
    )

    loader_generator = torch.Generator().manual_seed(config["random_seed"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=loader_generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
    )

    inputs, targets = next(iter(train_loader))
    # In a next-token batch, each target position matches the next input
    # position, except for the target's final token.
    if inputs.shape[1] > 1 and not (targets[:, :-1] == inputs[:, 1:]).all().item():
        raise RuntimeError("batch alignment check failed: targets are not shifted by one token")

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(validation_dataset)}")
    print(f"Training batch shape: inputs {tuple(inputs.shape)}, targets {tuple(targets.shape)}")
    print(f"Validation batch shape: {tuple(next(iter(validation_loader))[0].shape)}")
    print("Sample input batch:")
    print(inputs)
    print("Sample target batch:")
    print(targets)
    print("Shift check passed: target[:, :-1] equals input[:, 1:].")


if __name__ == "__main__":
    main()
