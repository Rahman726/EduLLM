"""Tests for the isolated BPE training data preparation pipeline."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tokenizer.bpe_tokenizer import BPETokenizer
from training.bpe_dataset import (
    BpeNextTokenDataset,
    bpe_dataset_tokenizer_fingerprint,
    build_bpe_dataset_artifact,
    load_bpe_dataset,
    load_bpe_training_config,
    make_bpe_dataloaders,
    split_bpe_segments,
    split_educational_sentences,
    validate_bpe_training_config,
)


ROOT = Path(__file__).resolve().parents[1]
BPE_VOCAB = ROOT / "tokenizer" / "experiments" / "educational_bpe_vocab.json"
EDUCATIONAL_TEXT = ROOT / "data" / "educational_cleaned.txt"


class BpePreparationTests(unittest.TestCase):
    def test_sentence_split_preserves_all_topic_prose(self) -> None:
        text = EDUCATIONAL_TEXT.read_text(encoding="utf-8")
        segments = split_educational_sentences(text)
        self.assertEqual(len(segments), 13)
        self.assertEqual(
            {segment["topic"] for segment in segments},
            {"Computer Science", "Mathematics", "General Science", "English"},
        )
        self.assertTrue(all(segment["text"].endswith((".", "!", "?")) for segment in segments))

    def test_sentence_split_accepts_expanded_corpus_topics(self) -> None:
        segments = split_educational_sentences(
            "Artificial Intelligence and Machine Learning\n"
            "Models should be tested on held-out examples.\n"
            "Robotics and IoT\n"
            "A sensor measures a changing environment."
        )
        self.assertEqual(
            [segment["topic"] for segment in segments],
            ["Artificial Intelligence and Machine Learning", "Robotics and IoT"],
        )

    def test_builds_valid_separate_artifact_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "encoded_bpe.json"
            payload = build_bpe_dataset_artifact(EDUCATIONAL_TEXT, BPE_VOCAB, output_path)
            loaded = load_bpe_dataset(output_path)
            self.assertEqual(payload, loaded)
            self.assertEqual(loaded["vocab_size"], 300)
            self.assertEqual(loaded["statistics"]["prose_sentences"], 13)
            self.assertEqual(loaded["statistics"]["encoded_token_count"], 719)
            self.assertEqual(loaded["statistics"]["source_characters_not_encoded_as_tokens"], 66)
            self.assertEqual(
                loaded["tokenizer_fingerprint"],
                bpe_dataset_tokenizer_fingerprint(BPETokenizer.load(BPE_VOCAB)),
            )
            with self.assertRaises(FileExistsError):
                build_bpe_dataset_artifact(EDUCATIONAL_TEXT, BPE_VOCAB, output_path)

    def test_rejects_invalid_artifact_token_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "invalid.json"
            path.write_text(
                json.dumps({
                    "format": "EduLLMBpeTrainingDataset",
                    "format_version": 1,
                    "vocab_size": 300,
                    "statistics": {"prose_sentences": 1, "encoded_token_count": 1},
                    "segments": [{
                        "sentence_index": 0, "topic": "English", "text": "sample.",
                        "character_count": 7, "token_ids": [300],
                    }],
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "outside vocabulary size"):
                load_bpe_dataset(path)


class BpeNextTokenDatasetTests(unittest.TestCase):
    def test_input_target_alignment_and_dataset_length(self) -> None:
        dataset = BpeNextTokenDataset([[10, 20, 30, 40, 50]], block_size=3, vocab_size=300)
        inputs, targets = dataset[0]
        self.assertEqual(inputs.tolist(), [10, 20, 30])
        self.assertEqual(targets.tolist(), [20, 30, 40])
        self.assertEqual(len(dataset), 2)
        self.assertEqual(inputs.dtype, torch.long)
        self.assertEqual(targets.dtype, torch.long)

    def test_windows_never_cross_sentence_segment_boundaries(self) -> None:
        first = list(range(10, 20))
        second = list(range(100, 110))
        dataset = BpeNextTokenDataset([first, second], block_size=4, vocab_size=300)
        self.assertEqual(len(dataset), 12)
        for index in range(len(dataset)):
            inputs, targets = dataset[index]
            self.assertEqual(targets[:-1].tolist(), inputs[1:].tolist())
            self.assertTrue(all(value < 100 for value in inputs.tolist()) or all(value >= 100 for value in inputs.tolist()))

    def test_empty_short_and_invalid_segments_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            BpeNextTokenDataset([], block_size=3)
        with self.assertRaisesRegex(ValueError, r"at least block_size \+ 1"):
            BpeNextTokenDataset([[1, 2, 3]], block_size=3)
        with self.assertRaisesRegex(ValueError, "outside vocabulary"):
            BpeNextTokenDataset([[1, 2, 300, 4]], block_size=2, vocab_size=300)
        with self.assertRaises(TypeError):
            BpeNextTokenDataset([[1, True, 3]], block_size=1)

    def test_rejects_out_of_range_dataset_indices(self) -> None:
        dataset = BpeNextTokenDataset([[1, 2, 3]], block_size=1)
        with self.assertRaises(IndexError):
            _ = dataset[len(dataset)]


class BpeSplitAndLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        artifact = load_bpe_dataset(ROOT / "data" / "encoded_dataset_bpe.json")
        cls.segments = [segment["token_ids"] for segment in artifact["segments"]]
        cls.vocab_size = artifact["vocab_size"]

    def test_sentence_level_split_is_reproducible_and_leakage_safe(self) -> None:
        first = split_bpe_segments(self.segments, 16, 0.9, 42, self.vocab_size)
        second = split_bpe_segments(self.segments, 16, 0.9, 42, self.vocab_size)
        train, validation, metadata = first
        _, _, repeated_metadata = second
        self.assertEqual(metadata, repeated_metadata)
        self.assertEqual(metadata["train_segment_count"], 12)
        self.assertEqual(metadata["validation_segment_count"], 1)
        self.assertTrue(metadata["no_segment_overlap"])
        self.assertFalse(set(metadata["train_segment_indices"]) & set(metadata["validation_segment_indices"]))
        self.assertEqual(len(train), metadata["train_window_count"])
        self.assertEqual(len(validation), metadata["validation_window_count"])
        self.assertEqual(len(train) + len(validation), 511)

    def test_dataloaders_return_cpu_long_batches_with_expected_shapes(self) -> None:
        train, validation, _ = split_bpe_segments(self.segments, 16, 0.9, 42, self.vocab_size)
        train_loader, validation_loader = make_bpe_dataloaders(train, validation, 8, 42)
        inputs, targets = next(iter(train_loader))
        self.assertEqual(tuple(inputs.shape), (8, 16))
        self.assertEqual(tuple(targets.shape), (8, 16))
        self.assertEqual(inputs.dtype, torch.long)
        self.assertEqual(targets.dtype, torch.long)
        self.assertEqual(inputs.device.type, "cpu")
        self.assertIsInstance(validation_loader, DataLoader)
        self.assertEqual(len(validation_loader), 7)


class BpeTrainingConfigTests(unittest.TestCase):
    def test_loads_separate_bpe_config(self) -> None:
        config = load_bpe_training_config(ROOT / "config" / "bpe_training_config.json")
        self.assertEqual(config["block_size"], 16)
        self.assertEqual(config["batch_size"], 8)
        self.assertEqual(config["train_split"], 0.9)

    def test_rejects_invalid_configuration(self) -> None:
        config = {"block_size": 16, "batch_size": 8, "train_split": 0.9, "random_seed": 42}
        for key, value in (("block_size", 0), ("batch_size", -1), ("train_split", 1), ("random_seed", -1)):
            invalid = dict(config)
            invalid[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_bpe_training_config(invalid)


if __name__ == "__main__":
    unittest.main()
