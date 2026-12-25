"""Tests for loading a compatible trained checkpoint for inference."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from model.edu_model import EduModel
from model.inference import load_tokenizer, load_trained_model
from training.checkpoint import save_training_checkpoint
from tokenizer.basic_tokenizer import CharacterTokenizer


SMALL_MODEL_CONFIG = {
    "vocab_size": 3,
    "embedding_dim": 4,
    "block_size": 2,
    "hidden_dim": 8,
    "dropout": 0.0,
    "model_type": "causal_attention",
    "device": "cpu",
    "num_heads": 2,
    "attention_dropout": 0.0,
    "use_causal_mask": True,
    "attention_bias": True,
    "num_transformer_blocks": 1,
    "feed_forward_expansion_factor": 2,
    "max_sequence_length": 2,
}


class InferenceTests(unittest.TestCase):
    def _write_vocab(self, path: Path) -> None:
        path.write_text(
            json.dumps({"vocabulary": ["a", "b", "c"], "char_to_id": {"a": 0, "b": 1, "c": 2}}),
            encoding="utf-8",
        )

    def test_loads_latest_compatible_trained_checkpoint_on_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            checkpoints = root / "checkpoints"
            checkpoints.mkdir()
            vocabulary_path = root / "vocab.json"
            model_config_path = root / "model.json"
            self._write_vocab(vocabulary_path)
            model_config_path.write_text(json.dumps(SMALL_MODEL_CONFIG), encoding="utf-8")
            model = EduModel(SMALL_MODEL_CONFIG)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            training_config = {
                "block_size": 2,
                "batch_size": 2,
                "train_split": 0.9,
                "validation_split": 0.1,
                "learning_rate": 0.001,
                "max_training_steps": 3,
                "evaluation_interval": 1,
                "evaluation_batches": 1,
                "weight_decay": 0.0,
                "gradient_clipping": 1.0,
                "random_seed": 1,
                "checkpoint_interval": 1,
                "device": "cpu",
            }
            save_training_checkpoint(
                checkpoints / "edullm_step_000002.pt", model, optimizer, 2,
                training_config, {"training_loss": 1.0, "validation_loss": 1.1},
            )
            save_training_checkpoint(
                checkpoints / "edullm_step_000003.pt", model, optimizer, 3,
                training_config, {"training_loss": 0.9, "validation_loss": 1.0},
            )

            loaded, tokenizer, info = load_trained_model(
                checkpoints, vocabulary_path, model_config_path
            )

            self.assertEqual(info["training_step"], 3)
            self.assertEqual(tokenizer.vocab, ["a", "b", "c"])
            self.assertFalse(loaded.training)
            self.assertEqual(next(loaded.parameters()).device.type, "cpu")

    def test_does_not_load_random_model_without_training_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            checkpoints = root / "checkpoints"
            checkpoints.mkdir()
            vocabulary_path = root / "vocab.json"
            model_config_path = root / "model.json"
            self._write_vocab(vocabulary_path)
            model_config_path.write_text(json.dumps(SMALL_MODEL_CONFIG), encoding="utf-8")

            with self.assertRaisesRegex(FileNotFoundError, "no trained EduLLM checkpoints"):
                load_trained_model(checkpoints, vocabulary_path, model_config_path)

    def test_rejects_inconsistent_tokenizer_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "vocab.json"
            path.write_text(
                json.dumps({"vocabulary": ["a", "b"], "char_to_id": {"a": 1, "b": 0}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "mapping does not match"):
                load_tokenizer(path)

    def test_expanded_vocabulary_is_rejected_with_old_checkpoint_config(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            checkpoints = root / "checkpoints"
            checkpoints.mkdir()
            tokenizer = CharacterTokenizer.with_standard_english_vocabulary("abc")
            vocabulary_path = root / "vocab_extended.json"
            vocabulary_path.write_text(
                json.dumps({"vocabulary": tokenizer.vocab, "char_to_id": tokenizer.char_to_id}),
                encoding="utf-8",
            )
            model_config_path = root / "model.json"
            model_config_path.write_text(json.dumps(SMALL_MODEL_CONFIG), encoding="utf-8")
            model = EduModel(SMALL_MODEL_CONFIG)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            training_config = {
                "block_size": 2,
                "batch_size": 2,
                "train_split": 0.9,
                "validation_split": 0.1,
                "learning_rate": 0.001,
                "max_training_steps": 1,
                "evaluation_interval": 1,
                "evaluation_batches": 1,
                "weight_decay": 0.0,
                "gradient_clipping": 1.0,
                "random_seed": 1,
                "checkpoint_interval": 1,
                "device": "cpu",
            }
            save_training_checkpoint(
                checkpoints / "edullm_step_000001.pt",
                model,
                optimizer,
                1,
                training_config,
                {"training_loss": 1.0, "validation_loss": 1.1},
            )

            with self.assertRaisesRegex(ValueError, "does not match tokenizer"):
                load_trained_model(checkpoints, vocabulary_path, model_config_path)


if __name__ == "__main__":
    unittest.main()
