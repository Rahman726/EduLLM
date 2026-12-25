"""Command-line entry point for an explicit BPE Transformer training run."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.bpe_dataset import load_bpe_training_config
from training.bpe_trainer import run_bpe_training


def main() -> None:
    """Load BPE-specific artifacts and start training when explicitly invoked."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path,
        default=PROJECT_ROOT / "data" / "encoded_dataset_bpe.json",
    )
    parser.add_argument(
        "--tokenizer", type=Path,
        default=PROJECT_ROOT / "tokenizer" / "experiments" / "educational_bpe_vocab.json",
    )
    parser.add_argument(
        "--model-config", type=Path,
        default=PROJECT_ROOT / "config" / "bpe_model_config.json",
    )
    parser.add_argument(
        "--training-config", "--config", dest="training_config", type=Path,
        default=PROJECT_ROOT / "config" / "bpe_training_config.json",
    )
    parser.add_argument(
        "--checkpoint-dir", type=Path,
        default=PROJECT_ROOT / "checkpoints" / "bpe",
    )
    parser.add_argument(
        "--history-path", type=Path,
        default=PROJECT_ROOT / "checkpoints" / "bpe_training_history.json",
    )
    parser.add_argument("--resume", type=Path, help="resume from a BPE checkpoint")
    args = parser.parse_args()

    config = load_bpe_training_config(args.training_config)
    result = run_bpe_training(
        config,
        model_config_path=args.model_config,
        dataset_path=args.dataset,
        tokenizer_path=args.tokenizer,
        checkpoint_directory=args.checkpoint_dir,
        history_path=args.history_path,
        resume_from=args.resume,
    )
    print(f"BPE training result: {result}")


if __name__ == "__main__":
    main()
