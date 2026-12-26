"""Tests for the isolated EduLLM original-corpus provenance validator."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from data.validate_corpus import validate_corpus
from tokenizer.bpe_tokenizer import BPETokenizer


class CorpusValidationTests(unittest.TestCase):
    def write_fixture(self, root: Path, documents: list[tuple[str, str, dict | None]]) -> Path:
        entries = []
        for relative_path, text, overrides in documents:
            path = root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = text.encode("utf-8")
            path.write_bytes(raw)
            entry = {
                "title": Path(relative_path).stem,
                "topic": "Computer Science",
                "path": relative_path,
                "source_type": "original_project_content",
                "author": "EduLLM project",
                "original_url": None,
                "license": "Project-original; no external license claimed.",
                "attribution_requirements": "No external attribution applies.",
                "date_accessed": None,
                "restrictions": "Do not add external content without recording its terms.",
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            if overrides:
                entry.update(overrides)
            entries.append(entry)
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({
            "format": "EduLLMOriginalEducationalCorpus",
            "format_version": 1,
            "documents": entries,
        }), encoding="utf-8")
        return manifest

    def test_valid_original_document_counts_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            root.mkdir()
            manifest = self.write_fixture(
                root,
                [("computer_science/intro.txt", "Algorithms solve problems. Tests check behavior.", None)],
            )
            report = validate_corpus(root, manifest, tokenizer_path=None)
            self.assertTrue(report["valid"], report["errors"])
            self.assertEqual(report["totals"]["documents"], 1)
            self.assertEqual(report["totals"]["sentences"], 2)
            self.assertEqual(report["source_type_breakdown"], {"original_project_content": 1})
            self.assertEqual(report["manifest_path"], "manifest.json")
            self.assertNotIn(str(root), json.dumps(report))

    def test_duplicate_documents_and_sentences_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            root.mkdir()
            manifest = self.write_fixture(root, [
                ("a/one.txt", "A clear sentence. A second sentence.", None),
                ("b/two.txt", "A clear sentence. A second sentence.", None),
            ])
            report = validate_corpus(root, manifest, tokenizer_path=None)
            self.assertFalse(report["valid"])
            self.assertEqual(report["totals"]["duplicate_documents"], 1)
            self.assertEqual(report["totals"]["duplicate_sentences"], 2)

    def test_empty_document_repetition_and_checksum_mismatch_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            root.mkdir()
            manifest = self.write_fixture(root, [
                ("empty.txt", "", {"sha256": "0" * 64}),
                ("repeat.txt", "echo echo echo echo.", {"sha256": "0" * 64}),
            ])
            report = validate_corpus(root, manifest, tokenizer_path=None)
            self.assertFalse(report["valid"])
            self.assertTrue(any("empty" in error for error in report["errors"]))
            self.assertTrue(any("checksum" in error for error in report["errors"]))
            self.assertTrue(any("repetition" in error for error in report["errors"]))

    def test_malformed_utf8_is_reported_without_silent_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            root.mkdir()
            path = root / "broken.txt"
            path.write_bytes(b"Valid start. \xff invalid byte.")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "format": "EduLLMOriginalEducationalCorpus",
                "format_version": 1,
                "documents": [{
                    "title": "broken", "topic": "Computer Science", "path": "broken.txt",
                    "source_type": "original_project_content", "author": "EduLLM",
                    "license": "Project-original", "attribution_requirements": "None external.",
                    "restrictions": "Review before redistribution.", "sha256": "0" * 64,
                    "original_url": None, "date_accessed": None,
                }],
            }), encoding="utf-8")
            report = validate_corpus(root, manifest, tokenizer_path=None)
            self.assertFalse(report["valid"])
            self.assertIn("broken.txt", report["malformed_text_files"])

    def test_external_source_requires_complete_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            root.mkdir()
            manifest = self.write_fixture(root, [
                ("external.txt", "A sourced sentence.", {
                    "source_type": "external", "original_url": None,
                    "date_accessed": None, "license": "CC BY",
                }),
            ])
            report = validate_corpus(root, manifest, tokenizer_path=None)
            self.assertFalse(report["valid"])
            self.assertTrue(any("source URL" in error for error in report["errors"]))
            self.assertTrue(any("access date" in error for error in report["errors"]))

    def test_existing_bpe_tokenizer_round_trip_is_checked(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            root.mkdir()
            manifest = self.write_fixture(root, [
                ("science/text.txt", "Water changes state when energy moves.", None),
            ])
            vocab_path = Path(temporary) / "vocab.json"
            BPETokenizer.train("water changes state energy", vocab_size=256).save(vocab_path)
            report = validate_corpus(root, manifest, vocab_path)
            self.assertTrue(report["valid"], report["errors"])
            self.assertGreater(report["totals"]["bpe_tokens"], 0)
            self.assertEqual(
                report["topic_distribution"]["Computer Science"]["tokens"],
                report["totals"]["bpe_tokens"],
            )
            self.assertTrue(report["checks"]["bpe_exact_round_trip"])


if __name__ == "__main__":
    unittest.main()
