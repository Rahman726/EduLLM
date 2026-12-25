"""Tests for next-token datasets, safe splits, and training configuration."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from training.dataset import (
    NextTokenDataset,
    load_token_ids,
    load_training_config,
    split_token_ids,
    validate_training_config,
)


class NextTokenDatasetTests(unittest.TestCase):
    def test_input_target_alignment_and_block_size(self) -> None:
        dataset = NextTokenDataset([10, 20, 30, 40, 50], block_size=3)

        inputs, targets = dataset[0]

        self.assertEqual(inputs.tolist(), [10, 20, 30])
        self.assertEqual(targets.tolist(), [20, 30, 40])
        self.assertEqual(inputs.shape, (3,))
        self.assertEqual(targets.shape, (3,))

    def test_dataset_length_and_last_index(self) -> None:
        dataset = NextTokenDataset([1, 2, 3, 4, 5], block_size=3)

        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset[1][0].tolist(), [2, 3, 4])
        self.assertEqual(dataset[1][1].tolist(), [3, 4, 5])
        with self.assertRaises(IndexError):
            dataset[2]

    def test_tensor_dtype_is_long(self) -> None:
        inputs, targets = NextTokenDataset([1, 2, 3], block_size=2)[0]

        self.assertEqual(inputs.dtype, torch.long)
        self.assertEqual(targets.dtype, torch.long)

    def test_rejects_invalid_token_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "negative"):
            NextTokenDataset([1, -1, 2], block_size=1)
        with self.assertRaisesRegex(TypeError, "must be an integer"):
            NextTokenDataset([1, "2", 3], block_size=1)  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "outside vocabulary size"):
            NextTokenDataset([0, 3, 1], block_size=1, vocab_size=3)

    def test_empty_and_too_short_datasets_have_clear_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            NextTokenDataset([], block_size=2)
        with self.assertRaisesRegex(ValueError, "at least block_size \+ 1"):
            NextTokenDataset([1, 2], block_size=2)

    def test_multiple_regions_do_not_create_cross_boundary_windows(self) -> None:
        dataset = NextTokenDataset([[1, 2, 3, 4], [10, 11, 12, 13]], block_size=2)

        self.assertEqual(len(dataset), 4)
        self.assertEqual(dataset[1][0].tolist(), [2, 3])
        self.assertEqual(dataset[2][0].tolist(), [10, 11])

    def test_data_loader_compatibility(self) -> None:
        dataset = NextTokenDataset(list(range(12)), block_size=3)
        inputs, targets = next(iter(DataLoader(dataset, batch_size=4)))

        self.assertEqual(inputs.shape, (4, 3))
        self.assertEqual(targets.shape, (4, 3))
        self.assertTrue(torch.equal(targets[:, :-1], inputs[:, 1:]))


class SplitTests(unittest.TestCase):
    def test_split_is_reproducible_with_the_same_seed(self) -> None:
        tokens = list(range(100))

        first_train, first_validation = split_token_ids(tokens, 3, random_seed=17)
        second_train, second_validation = split_token_ids(tokens, 3, random_seed=17)

        self.assertEqual(first_train.segments, second_train.segments)
        self.assertEqual(first_validation.segments, second_validation.segments)

    def test_train_and_validation_regions_do_not_overlap(self) -> None:
        tokens = list(range(100))
        train, validation = split_token_ids(tokens, 3, random_seed=9)
        train_tokens = {token for region in train.segments for token in region}
        validation_tokens = {token for region in validation.segments for token in region}

        self.assertEqual(train_tokens & validation_tokens, set())
        self.assertEqual(train_tokens | validation_tokens, set(tokens))

    def test_split_handles_too_small_input_safely(self) -> None:
        with self.assertRaisesRegex(ValueError, "separate training and validation"):
            split_token_ids([1, 2, 3, 4, 5, 6], block_size=3)


class EncodedFileTests(unittest.TestCase):
    def test_load_token_ids_and_validate_vocabulary_range(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "tokens.txt"
            path.write_text("0 2 1\n", encoding="utf-8")

            self.assertEqual(load_token_ids(path, vocab_size=3), [0, 2, 1])
            path.write_text("0 3", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside vocabulary size"):
                load_token_ids(path, vocab_size=3)

    def test_missing_and_malformed_encoded_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "missing.txt"
            with self.assertRaisesRegex(FileNotFoundError, "encoded dataset file not found"):
                load_token_ids(path)
            path.write_text("1 nope 2", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not an integer"):
                load_token_ids(path)


class TrainingConfigTests(unittest.TestCase):
    def test_validates_and_loads_configuration(self) -> None:
        config = {
            "block_size": 16,
            "batch_size": 8,
            "train_split": 0.9,
            "validation_split": 0.1,
            "random_seed": 42,
        }
        self.assertEqual(validate_training_config(config), config)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "training.json"
            path.write_text('{"block_size":16,"batch_size":8,"train_split":0.9,'
                            '"validation_split":0.1,"random_seed":42}', encoding="utf-8")
            self.assertEqual(load_training_config(path), config)

    def test_rejects_invalid_configuration_values(self) -> None:
        config = {
            "block_size": 16,
            "batch_size": 8,
            "train_split": 0.9,
            "validation_split": 0.1,
            "random_seed": 42,
        }
        for field, invalid_value, message in (
            ("block_size", 0, "block_size must be a positive integer"),
            ("batch_size", -1, "batch_size must be a positive integer"),
            ("train_split", 1.1, "train_split must be greater than 0"),
            ("validation_split", 0.2, "must add up to 1.0"),
            ("random_seed", -1, "random_seed must be a non-negative integer"),
        ):
            changed = dict(config)
            changed[field] = invalid_value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                validate_training_config(changed)

    def test_rejects_missing_and_invalid_json_configuration_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "training.json"
            with self.assertRaisesRegex(FileNotFoundError, "training configuration not found"):
                load_training_config(path)
            path.write_text("{bad json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                load_training_config(path)


if __name__ == "__main__":
    unittest.main()
