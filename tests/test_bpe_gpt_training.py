"""Tests for the separate BPE GPT model and training engine."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model.bpe_gpt import (
    BpeGPT,
    bpe_model_parameter_count,
    bpe_next_token_loss,
    load_bpe_model_config,
    validate_bpe_model_config,
)
from tokenizer.bpe_tokenizer import BPETokenizer
from training.bpe_checkpoint import (
    bpe_tokenizer_fingerprint,
    load_bpe_checkpoint,
    save_bpe_checkpoint,
)
from training.bpe_dataset import BpeNextTokenDataset
from training.bpe_trainer import (
    _append_history,
    bpe_training_step,
    evaluate_bpe_losses,
    validate_bpe_dataset_tokenizer,
    validate_bpe_engine_config,
)


ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = ROOT / "tokenizer" / "experiments" / "educational_bpe_vocab.json"
MODEL_CONFIG_PATH = ROOT / "config" / "bpe_model_config.json"
TRAINING_CONFIG = {
    "block_size": 16,
    "batch_size": 8,
    "train_split": 0.9,
    "random_seed": 42,
    "max_training_steps": 100,
    "learning_rate": 0.0003,
    "weight_decay": 0.01,
    "gradient_clipping": 1.0,
    "evaluation_interval": 10,
    "checkpoint_interval": 50,
    "device": "cpu",
}


class BpeGPTCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer = BPETokenizer.load(TOKENIZER_PATH)
        cls.config = load_bpe_model_config(MODEL_CONFIG_PATH, cls.tokenizer)

    def test_vocab_size_is_derived_from_tokenizer_and_shapes_match(self) -> None:
        model = BpeGPT(self.tokenizer, self.config)
        self.assertEqual(self.tokenizer.vocab_size, 300)
        self.assertEqual(model.config["vocab_size"], self.tokenizer.vocab_size)
        self.assertEqual(tuple(model.embeddings.token_embedding.embedding.weight.shape), (300, 32))
        self.assertEqual(tuple(model.output_projection.weight.shape), (300, 32))
        self.assertEqual(tuple(model.output_projection.bias.shape), (300,))

    def test_forward_shape_and_parameter_count(self) -> None:
        model = BpeGPT(self.tokenizer, self.config)
        logits = model(torch.randint(0, 300, (2, 16), dtype=torch.long))
        self.assertEqual(tuple(logits.shape), (2, 16, 300))
        self.assertEqual(bpe_model_parameter_count(model), 37164)
        self.assertEqual(next(model.parameters()).device.type, "cpu")

    def test_rejects_vocabulary_and_model_dimension_mismatches(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not match BPE tokenizer"):
            validate_bpe_model_config(dict(self.config, vocab_size=75), self.tokenizer)
        with self.assertRaisesRegex(ValueError, "hidden_dim must equal"):
            validate_bpe_model_config(dict(self.config, hidden_dim=32), self.tokenizer)

    def test_rejects_invalid_token_ids_and_long_context(self) -> None:
        model = BpeGPT(self.tokenizer, self.config)
        with self.assertRaises(ValueError):
            model(torch.tensor([[300]], dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "exceeds block_size"):
            model(torch.zeros((1, 17), dtype=torch.long))

    def test_cross_entropy_is_finite_and_checks_targets(self) -> None:
        model = BpeGPT(self.tokenizer, self.config)
        logits = model(torch.randint(0, 300, (2, 4), dtype=torch.long))
        targets = torch.randint(0, 300, (2, 4), dtype=torch.long)
        self.assertTrue(torch.isfinite(bpe_next_token_loss(logits, targets)).item())
        with self.assertRaisesRegex(ValueError, "target IDs"):
            bpe_next_token_loss(logits, torch.full((2, 4), 300, dtype=torch.long))


class BpeTrainingEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer = BPETokenizer.load(TOKENIZER_PATH)
        cls.config = load_bpe_model_config(MODEL_CONFIG_PATH, cls.tokenizer)

    def test_training_step_has_finite_gradients_and_updates_temporary_model(self) -> None:
        model = BpeGPT(self.tokenizer, self.config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
        batch = (
            torch.randint(0, 300, (2, 6), dtype=torch.long),
            torch.randint(0, 300, (2, 6), dtype=torch.long),
        )
        before = [parameter.detach().clone() for parameter in model.parameters()]
        loss, norm = bpe_training_step(model, optimizer, batch, 1.0)
        self.assertTrue(torch.isfinite(torch.tensor(loss)).item())
        self.assertTrue(torch.isfinite(torch.tensor(norm)).item())
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.parameters()))

    def test_dataset_compatibility_checks_exact_fingerprint_and_token_ids(self) -> None:
        artifact = {
            "vocab_size": self.tokenizer.vocab_size,
            "tokenizer_fingerprint": bpe_tokenizer_fingerprint(self.tokenizer),
            "segments": [{"sentence_index": 0, "text": "A short sentence.",
                          "token_ids": self.tokenizer.encode("A short sentence.")}],
        }
        validate_bpe_dataset_tokenizer(artifact, self.tokenizer)

        mismatch = dict(artifact, tokenizer_fingerprint="0" * 64)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            validate_bpe_dataset_tokenizer(mismatch, self.tokenizer)

        invalid_ids = dict(artifact, tokenizer_fingerprint=None)
        invalid_ids["segments"] = [dict(artifact["segments"][0], token_ids=[ord("?")])]
        with self.assertRaisesRegex(ValueError, "token IDs do not match"):
            validate_bpe_dataset_tokenizer(invalid_ids, self.tokenizer)

    def test_validation_is_finite_and_does_not_update_parameters(self) -> None:
        model = BpeGPT(self.tokenizer, self.config)
        train = DataLoader(BpeNextTokenDataset([list(range(60, 100))], 16, 300), batch_size=8)
        validation = DataLoader(BpeNextTokenDataset([list(range(120, 150))], 16, 300), batch_size=8)
        model.train()
        before = [parameter.detach().clone() for parameter in model.parameters()]
        losses = evaluate_bpe_losses(model, train, validation)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)).item() for value in losses.values()))
        self.assertTrue(model.training)
        self.assertTrue(all(torch.equal(old, new) for old, new in zip(before, model.parameters())))

    def test_checkpoint_restores_model_optimizer_and_step_without_overwrite(self) -> None:
        model = BpeGPT(self.tokenizer, self.config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
        batch = (torch.randint(0, 300, (2, 4)), torch.randint(0, 300, (2, 4)))
        bpe_training_step(model, optimizer, batch, 1.0)
        expected = [parameter.detach().clone() for parameter in model.parameters()]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bpe_checkpoint.pt"
            save_bpe_checkpoint(path, model, optimizer, 7, TRAINING_CONFIG, {"loss": 3.1}, self.tokenizer)
            restored_model = BpeGPT(self.tokenizer, self.config)
            restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=0.0003)
            metadata = load_bpe_checkpoint(path, restored_model, restored_optimizer, self.tokenizer)
            self.assertEqual(metadata["training_step"], 7)
            self.assertTrue(all(torch.equal(old, new) for old, new in zip(expected, restored_model.parameters())))
            with self.assertRaises(FileExistsError):
                save_bpe_checkpoint(path, model, optimizer, 8, TRAINING_CONFIG, {"loss": 3.0}, self.tokenizer)

    def test_checkpoint_rejects_different_tokenizer_fingerprint(self) -> None:
        model = BpeGPT(self.tokenizer, self.config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bpe_checkpoint.pt"
            save_bpe_checkpoint(path, model, optimizer, 2, TRAINING_CONFIG, {"loss": 3.4}, self.tokenizer)
            alternate = BPETokenizer.train("text", vocab_size=256)
            alternate_config = load_bpe_model_config(MODEL_CONFIG_PATH, alternate)
            alternate_model = BpeGPT(alternate, alternate_config)
            alternate_optimizer = torch.optim.AdamW(alternate_model.parameters(), lr=0.0003)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_bpe_checkpoint(path, alternate_model, alternate_optimizer, alternate)

    def test_engine_config_validation_rejects_invalid_values(self) -> None:
        self.assertEqual(validate_bpe_engine_config(TRAINING_CONFIG)["max_training_steps"], 100)
        for key, value in (
            ("max_training_steps", 0),
            ("learning_rate", 0),
            ("learning_rate", float("nan")),
            ("device", "cuda"),
        ):
            invalid = dict(TRAINING_CONFIG)
            invalid[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_bpe_engine_config(invalid)

    def test_history_is_appended_in_a_separate_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "bpe_history.json"
            _append_history(path, {"result": {"step": 1}})
            _append_history(path, {"result": {"step": 2}})
            import json

            history = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual([run["result"]["step"] for run in history["runs"]], [1, 2])


if __name__ == "__main__":
    unittest.main()
