"""Tests for the Phase 8 training loop, validation, and resume behavior."""

from contextlib import redirect_stdout
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from model.edu_model import EduModel, next_token_loss
from training.config import load_training_config, validate_training_config
from training.train import evaluate_losses, run_training, training_step


SMALL_MODEL_CONFIG = {
    "vocab_size": 8,
    "embedding_dim": 4,
    "block_size": 4,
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
    "max_sequence_length": 4,
}


def small_training_config(max_steps: int = 1) -> dict[str, object]:
    return {
        "block_size": 4,
        "batch_size": 2,
        "train_split": 0.9,
        "validation_split": 0.1,
        "learning_rate": 0.001,
        "max_training_steps": max_steps,
        "evaluation_interval": 1,
        "evaluation_batches": 1,
        "weight_decay": 0.0,
        "gradient_clipping": 1.0,
        "random_seed": 13,
        "checkpoint_interval": 1,
        "device": "cpu",
    }


class TrainingConfigTests(unittest.TestCase):
    def test_validates_and_loads_phase8_settings(self) -> None:
        config = small_training_config()
        self.assertEqual(validate_training_config(config), config)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "training.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(load_training_config(path), config)

    def test_rejects_invalid_training_values(self) -> None:
        config = small_training_config()
        invalid_values = (
            ("learning_rate", 0, "learning_rate must be positive"),
            ("max_training_steps", 0, "max_training_steps must be a positive integer"),
            ("evaluation_batches", -2, "evaluation_batches must be a positive integer"),
            ("gradient_clipping", float("nan"), "gradient_clipping must be a finite"),
            ("device", "cuda", "device must be 'cpu'"),
            ("train_split", 0.7, "must add up to 1.0"),
        )
        for key, value, message in invalid_values:
            changed = dict(config)
            changed[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                validate_training_config(changed)


class TrainingStepTests(unittest.TestCase):
    def test_step_calculates_loss_gradients_and_updates_parameters(self) -> None:
        model = EduModel(SMALL_MODEL_CONFIG)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        inputs = torch.randint(0, 8, (2, 4))
        targets = torch.randint(0, 8, (2, 4))
        before = [parameter.detach().clone() for parameter in model.parameters()]

        loss, gradient_norm = training_step(model, optimizer, (inputs, targets), 1.0)

        self.assertTrue(torch.isfinite(torch.tensor(loss)).item())
        self.assertTrue(torch.isfinite(torch.tensor(gradient_norm)).item())
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))
        self.assertTrue(
            all(
                parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
                for parameter in model.parameters()
            )
        )

    def test_next_token_loss_is_finite_for_training_batch(self) -> None:
        model = EduModel(SMALL_MODEL_CONFIG)
        inputs = torch.randint(0, 8, (2, 4))
        targets = torch.randint(0, 8, (2, 4))
        loss = next_token_loss(model(inputs), targets)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())


class EvaluationTests(unittest.TestCase):
    def test_evaluation_is_finite_and_does_not_update_weights(self) -> None:
        model = EduModel(SMALL_MODEL_CONFIG)
        model.train()
        inputs = torch.randint(0, 8, (6, 4))
        targets = torch.randint(0, 8, (6, 4))
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
        before = [parameter.detach().clone() for parameter in model.parameters()]

        metrics = evaluate_losses(model, loader, loader, evaluation_batches=2)

        self.assertTrue(torch.isfinite(torch.tensor(metrics["training_loss"])).item())
        self.assertTrue(torch.isfinite(torch.tensor(metrics["validation_loss"])).item())
        self.assertTrue(model.training)  # the prior train/eval mode is restored
        self.assertTrue(all(torch.equal(old, new) for old, new in zip(before, model.parameters())))


class TrainingResumeTests(unittest.TestCase):
    def test_short_run_saves_checkpoint_then_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            encoded_path = root / "encoded.txt"
            checkpoint_dir = root / "checkpoints"
            history_path = checkpoint_dir / "training_history.json"
            encoded_path.write_text(" ".join(str(index % 8) for index in range(100)), encoding="utf-8")

            with redirect_stdout(io.StringIO()):
                first = run_training(
                    small_training_config(1),
                    SMALL_MODEL_CONFIG,
                    encoded_path,
                    checkpoint_dir,
                    history_path,
                )
                first_checkpoint = checkpoint_dir / "edullm_step_000001.pt"
                resumed = run_training(
                    small_training_config(2),
                    SMALL_MODEL_CONFIG,
                    encoded_path,
                    checkpoint_dir,
                    history_path,
                    resume_from=first_checkpoint,
                )

            self.assertTrue(first["parameters_updated"])
            self.assertTrue(resumed["parameters_updated"])
            self.assertEqual(resumed["training_step"], 2)
            self.assertTrue((checkpoint_dir / "edullm_step_000002.pt").is_file())
            history = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(len(history["runs"]), 2)
            self.assertEqual(history["runs"][1]["resumed_from"], str(first_checkpoint))


if __name__ == "__main__":
    unittest.main()
