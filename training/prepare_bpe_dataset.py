"""Prepare a separate segmented BPE dataset and demonstrate CPU DataLoaders."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.bpe_dataset import (
    build_bpe_dataset_artifact,
    load_bpe_dataset,
    load_bpe_training_config,
    make_bpe_dataloaders,
    split_bpe_segments,
)


def main() -> None:
    """Build encoded sentence segments without starting model training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path,
        default=PROJECT_ROOT / "data" / "educational_cleaned.txt",
    )
    parser.add_argument(
        "--vocabulary", type=Path,
        default=PROJECT_ROOT / "tokenizer" / "experiments" / "educational_bpe_vocab.json",
    )
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "data" / "encoded_dataset_bpe.json",
    )
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "config" / "bpe_training_config.json",
    )
    args = parser.parse_args()

    config = load_bpe_training_config(args.config)
    payload = build_bpe_dataset_artifact(args.source, args.vocabulary, args.output)
    loaded = load_bpe_dataset(args.output)
    segments = [segment["token_ids"] for segment in loaded["segments"]]
    train, validation, split = split_bpe_segments(
        segments,
        block_size=config["block_size"],
        train_split=config["train_split"],
        random_seed=config["random_seed"],
        vocab_size=loaded["vocab_size"],
    )
    train_loader, validation_loader = make_bpe_dataloaders(
        train, validation,
        batch_size=config["batch_size"],
        random_seed=config["random_seed"],
    )
    sample_inputs, sample_targets = next(iter(train_loader))
    print(f"Encoded BPE dataset: {args.output}")
    print(f"Vocabulary size: {loaded['vocab_size']}")
    print(f"Dataset statistics: {payload['statistics']}")
    print(f"Train/validation split metadata: {split}")
    print(f"Train batches: {len(train_loader)}; validation batches: {len(validation_loader)}")
    print(f"Sample input batch shape: {tuple(sample_inputs.shape)}")
    print(f"Sample target batch shape: {tuple(sample_targets.shape)}")
    print("No Transformer was trained.")


if __name__ == "__main__":
    main()
