"""Tests for Phase 3 dataset encoding."""

import json
import tempfile
import unittest
from pathlib import Path

from data.encode_dataset import encode_dataset
from tokenizer.basic_tokenizer import CharacterTokenizer


class EncodeDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)
        self.source = self.directory / "source.txt"
        self.encoded = self.directory / "encoded_dataset.txt"
        self.vocab = self.directory / "vocab.json"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_encodes_saves_vocabulary_and_reconstructs_exactly(self) -> None:
        text = "Math is clear!\nScience asks why?"
        self.source.write_text(text, encoding="utf-8")

        result = encode_dataset(self.source, self.encoded, self.vocab)

        saved_ids = [int(value) for value in self.encoded.read_text(encoding="utf-8").split()]
        saved_vocab = json.loads(self.vocab.read_text(encoding="utf-8"))
        tokenizer = CharacterTokenizer(text)

        self.assertEqual(saved_ids, result["token_ids"])
        self.assertEqual(tokenizer.decode(saved_ids), text)
        self.assertEqual(result["reconstructed_text"], text)
        self.assertEqual(saved_vocab["vocabulary"], tokenizer.vocab)
        self.assertEqual(saved_vocab["char_to_id"], tokenizer.char_to_id)

    def test_missing_dataset_has_clear_error(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "dataset file not found"):
            encode_dataset(self.source, self.encoded, self.vocab)

    def test_invalid_utf8_has_clear_error(self) -> None:
        self.source.write_bytes(b"valid text\xff")

        with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
            encode_dataset(self.source, self.encoded, self.vocab)

    def test_empty_dataset_has_clear_error(self) -> None:
        self.source.write_text(" \n\t", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "dataset is empty"):
            encode_dataset(self.source, self.encoded, self.vocab)

    def test_invalid_input_path_type_has_clear_error(self) -> None:
        with self.assertRaises(TypeError):
            encode_dataset(None, self.encoded, self.vocab)  # type: ignore[arg-type]

    def test_extended_vocabulary_round_trip_adds_standard_characters(self) -> None:
        text = "What is computer science?"
        self.source.write_text(text, encoding="utf-8")

        result = encode_dataset(
            self.source,
            self.encoded,
            self.vocab,
            include_standard_english_characters=True,
        )

        self.assertEqual(result["reconstructed_text"], text)
        self.assertEqual(len(result["vocabulary"]), 75)
        self.assertEqual(result["vocabulary"][: len(sorted(set(text)))], sorted(set(text)))


if __name__ == "__main__":
    unittest.main()
