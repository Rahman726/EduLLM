"""Preflight checks for the expanded-vocabulary training setup (no training)."""

import json
from pathlib import Path
import unittest

import torch

from model.edu_model import EduModel
from model.utils import load_model_config
from training.config import load_training_config
from training.dataset import load_token_ids, split_token_ids
from tokenizer.basic_tokenizer import STANDARD_ENGLISH_CHARACTERS, CharacterTokenizer


ROOT = Path(__file__).resolve().parents[1]


class ExpandedTrainingCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab_data = json.loads(
            (ROOT / "data" / "vocab_training_ready.json").read_text(encoding="utf-8")
        )
        cls.vocab = cls.vocab_data["vocabulary"]
        cls.encoded_path = ROOT / "data" / "encoded_dataset_training_ready.txt"
        cls.tokens = load_token_ids(cls.encoded_path, vocab_size=len(cls.vocab))

    def test_training_ready_data_uses_all_75_vocabulary_ids(self) -> None:
        self.assertEqual(len(self.vocab), 75)
        self.assertTrue(set(STANDARD_ENGLISH_CHARACTERS).issubset(set(self.vocab)))
        self.assertEqual(set(self.tokens), set(range(75)))
        tokenizer = CharacterTokenizer.from_vocabulary(self.vocab)
        source = (ROOT / "data" / "educational_training_ready_cleaned.txt").read_text(
            encoding="utf-8"
        )
        self.assertEqual(tokenizer.decode(self.tokens), source)

    def test_old_token_ids_keep_their_prefix_mapping(self) -> None:
        old = json.loads((ROOT / "data" / "vocab.json").read_text(encoding="utf-8"))
        self.assertEqual(self.vocab[: len(old["vocabulary"])], old["vocabulary"])
        self.assertEqual(len(old["vocabulary"]), 42)

    def test_extended_model_embedding_and_projection_have_75_rows(self) -> None:
        config = load_model_config(ROOT / "config" / "model_config_extended.json", vocab_size=75)
        model = EduModel(config)
        self.assertEqual(tuple(model.embeddings.token_embedding.embedding.weight.shape), (75, 32))
        self.assertEqual(tuple(model.output_projection.weight.shape), (75, 32))
        self.assertEqual(tuple(model(torch.zeros((2, 16), dtype=torch.long)).shape), (2, 16, 75))

    def test_original_42_character_model_config_is_rejected_for_extended_vocab(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not match tokenizer vocab_size 75"):
            load_model_config(ROOT / "config" / "model_config.json", vocab_size=75)

    def test_training_split_is_configured_and_produces_nonempty_regions(self) -> None:
        config = load_training_config(ROOT / "config" / "training_config_extended.json")
        self.assertEqual(config["train_split"], 0.9)
        self.assertEqual(config["validation_split"], 0.1)
        self.assertEqual(config["block_size"], 16)
        train, validation = split_token_ids(
            self.tokens,
            block_size=config["block_size"],
            train_split=config["train_split"],
            validation_split=config["validation_split"],
            random_seed=config["random_seed"],
            vocab_size=75,
        )
        self.assertGreater(len(train), 0)
        self.assertGreater(len(validation), 0)
        self.assertEqual(train.block_size, 16)
        self.assertEqual(validation.block_size, 16)


if __name__ == "__main__":
    unittest.main()
