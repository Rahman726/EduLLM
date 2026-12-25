"""Tests for model configuration, device, and summary utilities."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from model.edu_model import EduModel
from model.utils import count_parameters, load_model_config, model_summary, resolve_device, validate_model_config


SMALL_CONFIG = {
    "vocab_size": 12,
    "embedding_dim": 8,
    "block_size": 5,
    "hidden_dim": 16,
    "dropout": 0.0,
    "model_type": "feed_forward",
    "device": "cpu",
}


class ModelUtilsTests(unittest.TestCase):
    def test_parameter_count_and_model_summary(self) -> None:
        model = EduModel(SMALL_CONFIG)
        total = sum(parameter.numel() for parameter in model.parameters())

        self.assertEqual(count_parameters(model), total)
        self.assertEqual(count_parameters(model, trainable_only=True), total)
        self.assertIn(f"{total:,} trainable", model_summary(model))
        self.assertIn("device=cpu", model_summary(model))

    def test_cpu_device_and_cuda_fallback(self) -> None:
        self.assertEqual(resolve_device("cpu"), torch.device("cpu"))
        if not torch.cuda.is_available():
            self.assertEqual(resolve_device("cuda"), torch.device("cpu"))
        self.assertEqual(resolve_device("auto").type, "cpu" if not torch.cuda.is_available() else "cuda")

    def test_validates_config_and_tokenizer_vocabulary_size(self) -> None:
        validated = validate_model_config(SMALL_CONFIG, vocab_size=12)
        self.assertEqual(validated["vocab_size"], SMALL_CONFIG["vocab_size"])
        self.assertEqual(validated["num_heads"], 1)  # compatible default for Phase 5 configs
        self.assertTrue(validated["use_causal_mask"])
        self.assertEqual(validated["attention_dropout"], SMALL_CONFIG["dropout"])
        with self.assertRaisesRegex(ValueError, "does not match tokenizer"):
            validate_model_config(SMALL_CONFIG, vocab_size=11)

    def test_rejects_invalid_model_settings(self) -> None:
        for field, invalid_value, message in (
            ("embedding_dim", 0, "embedding_dim must be a positive integer"),
            ("dropout", 1.0, "dropout must be a finite number"),
            ("model_type", "transformer", "model_type must be 'feed_forward' or"),
            ("device", "mps", "device must be 'cpu', 'cuda', or 'auto'"),
        ):
            config = dict(SMALL_CONFIG)
            config[field] = invalid_value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                validate_model_config(config)

    def test_validates_attention_dimensions_and_flags(self) -> None:
        invalid_configs = (
            ({**SMALL_CONFIG, "num_heads": 3}, "divisible by num_heads"),
            ({**SMALL_CONFIG, "attention_dropout": 1.0}, "attention_dropout"),
            ({**SMALL_CONFIG, "use_causal_mask": "yes"}, "use_causal_mask must be a boolean"),
            ({**SMALL_CONFIG, "attention_bias": 0}, "attention_bias must be a boolean"),
            ({**SMALL_CONFIG, "num_transformer_blocks": 0}, "num_transformer_blocks must be a positive integer"),
            ({**SMALL_CONFIG, "feed_forward_expansion_factor": 0}, "feed_forward_expansion_factor must be a positive integer"),
            ({**SMALL_CONFIG, "max_sequence_length": 4}, "max_sequence_length must match block_size"),
        )
        for config, message in invalid_configs:
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, message):
                validate_model_config(config)

    def test_loads_json_config(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "model.json"
            path.write_text(json.dumps(SMALL_CONFIG), encoding="utf-8")

            loaded = load_model_config(path, vocab_size=12)
            self.assertEqual(loaded["vocab_size"], 12)
            self.assertEqual(loaded["num_heads"], 1)


if __name__ == "__main__":
    unittest.main()
