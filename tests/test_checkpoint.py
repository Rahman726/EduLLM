"""Tests for safe model checkpoint persistence."""

import tempfile
import unittest
from pathlib import Path

import torch

from model.checkpoint import load_checkpoint, save_checkpoint
from model.edu_model import EduModel


SMALL_CONFIG = {
    "vocab_size": 12,
    "embedding_dim": 8,
    "block_size": 5,
    "hidden_dim": 16,
    "dropout": 0.0,
    "model_type": "feed_forward",
    "device": "cpu",
}


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_round_trip_preserves_model_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "model.pt"
            model = EduModel(SMALL_CONFIG).eval()
            inputs = torch.tensor([[1, 2, 3]])
            expected_output = model(inputs)

            saved_path = save_checkpoint(model, path)
            restored, config = load_checkpoint(path, expected_config=SMALL_CONFIG)
            restored.eval()

            self.assertEqual(saved_path, path)
            self.assertEqual(config["vocab_size"], SMALL_CONFIG["vocab_size"])
            self.assertEqual(config["num_heads"], 1)
            self.assertTrue(torch.equal(expected_output, restored(inputs)))

    def test_multi_block_checkpoint_round_trip(self) -> None:
        config = {
            **SMALL_CONFIG,
            "num_heads": 2,
            "num_transformer_blocks": 2,
            "feed_forward_expansion_factor": 2,
            "max_sequence_length": 5,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "stacked_model.pt"
            original = EduModel(config).eval()
            inputs = torch.tensor([[1, 2, 3]])
            expected = original(inputs)
            save_checkpoint(original, path, config=config)

            restored, restored_config = load_checkpoint(path, expected_config=config, device="cpu")
            restored.eval()

            self.assertEqual(restored_config["num_transformer_blocks"], 2)
            self.assertTrue(torch.equal(expected, restored(inputs)))

    def test_save_refuses_to_overwrite_without_explicit_flag(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "model.pt"
            model = EduModel(SMALL_CONFIG)
            save_checkpoint(model, path)
            original_bytes = path.read_bytes()

            with self.assertRaisesRegex(FileExistsError, "overwrite=True"):
                save_checkpoint(model, path)
            self.assertEqual(path.read_bytes(), original_bytes)

            save_checkpoint(model, path, overwrite=True)
            self.assertTrue(path.is_file())

    def test_missing_and_invalid_checkpoint_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "missing.pt"
            with self.assertRaisesRegex(FileNotFoundError, "checkpoint file not found"):
                load_checkpoint(path)
            path.write_text("not a checkpoint", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "could not read checkpoint"):
                load_checkpoint(path)

    def test_rejects_incompatible_vocabulary_or_architecture(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "model.pt"
            save_checkpoint(EduModel(SMALL_CONFIG), path)
            incompatible = dict(SMALL_CONFIG)
            incompatible["vocab_size"] = 13

            with self.assertRaisesRegex(ValueError, "incompatible.*vocab_size"):
                load_checkpoint(path, expected_config=incompatible)


if __name__ == "__main__":
    unittest.main()
