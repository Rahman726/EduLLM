"""Tests for cleaning and preparing the original educational dataset."""

import tempfile
import unittest
from pathlib import Path

from data.prepare_dataset import clean_text, dataset_statistics, prepare_dataset


class CleanTextTests(unittest.TestCase):
    def test_normalizes_line_endings_and_whitespace(self) -> None:
        source = "  Math   uses numbers.\r\n\t\rScience\tchecks evidence.  \r"

        self.assertEqual(clean_text(source), "Math uses numbers.\nScience checks evidence.")

    def test_removes_empty_lines_and_preserves_punctuation(self) -> None:
        source = "\nHello,   learner!\n   \nIs  2 + 2 = 4?\n"

        self.assertEqual(clean_text(source), "Hello, learner!\nIs 2 + 2 = 4?")

    def test_empty_text_stays_empty(self) -> None:
        self.assertEqual(clean_text(" \r\n\t"), "")

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            clean_text(None)  # type: ignore[arg-type]


class DatasetStatisticsTests(unittest.TestCase):
    def test_reports_requested_statistics(self) -> None:
        self.assertEqual(
            dataset_statistics("A a!\nB?"),
            {"lines": 2, "characters": 7, "words": 3, "unique_characters": 7},
        )

    def test_empty_text_has_zero_statistics(self) -> None:
        self.assertEqual(
            dataset_statistics(""),
            {"lines": 0, "characters": 0, "words": 0, "unique_characters": 0},
        )


class PrepareDatasetTests(unittest.TestCase):
    def test_reads_cleans_writes_and_returns_statistics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "source.txt"
            destination = Path(temporary_directory) / "cleaned.txt"
            source.write_bytes(b"Math   has patterns.\r\n\r\nScience checks evidence.  \r")

            stats = prepare_dataset(source, destination)

            self.assertEqual(destination.read_text(encoding="utf-8"), "Math has patterns.\nScience checks evidence.\n")
            self.assertEqual(
                stats,
                {
                    "lines": 2,
                    "characters": len("Math has patterns.\nScience checks evidence."),
                    "words": 6,
                    "unique_characters": len(set("Math has patterns.\nScience checks evidence.")),
                },
            )


if __name__ == "__main__":
    unittest.main()
