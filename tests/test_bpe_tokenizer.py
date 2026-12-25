"""Tests for EduLLM's independent byte-level BPE tokenizer."""

import json
import tempfile
import unittest
from pathlib import Path

from tokenizer.bpe_tokenizer import BASE_VOCAB_SIZE, BPETokenizer


class BPETokenizerTrainingTests(unittest.TestCase):
    def test_basic_encoding_and_decoding_round_trip(self) -> None:
        tokenizer = BPETokenizer.train("banana bandana banana", vocab_size=280)
        text = "banana bandana banana"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertLess(len(tokenizer.encode(text)), len(text.encode("utf-8")))

    def test_repeated_pairs_are_merged_in_frequency_order(self) -> None:
        tokenizer = BPETokenizer.train("ababab", vocab_size=258, min_pair_frequency=2)
        self.assertEqual(tokenizer.vocab_size, 258)
        self.assertEqual(tokenizer.merge_rules[0], (ord("a"), ord("b"), 256))
        self.assertEqual(tokenizer.merge_rules[1], (256, 256, 257))
        self.assertEqual(tokenizer.encode("ababab"), [257, 256])
        self.assertEqual(tokenizer.decode([257, 256]), "ababab")

    def test_pair_frequency_threshold_stops_merging(self) -> None:
        tokenizer = BPETokenizer.train("abc", vocab_size=300, min_pair_frequency=2)
        self.assertEqual(tokenizer.vocab_size, BASE_VOCAB_SIZE)
        self.assertEqual(tokenizer.merge_rules, [])

    def test_vocabulary_and_token_to_id_mapping_are_consistent(self) -> None:
        tokenizer = BPETokenizer.train("abababab", vocab_size=260, min_pair_frequency=2)
        self.assertEqual(tokenizer.vocab_size, len(tokenizer.tokens))
        self.assertEqual(len(tokenizer.token_to_id), tokenizer.vocab_size)
        for token_id, token_bytes in enumerate(tokenizer.tokens):
            self.assertEqual(tokenizer.token_to_id[token_bytes], token_id)
        for left_id, right_id, new_id in tokenizer.merge_rules:
            self.assertEqual(
                tokenizer.tokens[new_id],
                tokenizer.tokens[left_id] + tokenizer.tokens[right_id],
            )

    def test_save_and_load_round_trip_preserves_encoding(self) -> None:
        tokenizer = BPETokenizer.train("educational educational", vocab_size=285)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "bpe_vocab.json"
            tokenizer.save(path)
            restored = BPETokenizer.load(path)
            text = "educational educational!"
            self.assertEqual(restored.encode(text), tokenizer.encode(text))
            self.assertEqual(restored.decode(restored.encode(text)), text)
            self.assertEqual(restored.tokens, tokenizer.tokens)
            self.assertEqual(restored.merge_rules, tokenizer.merge_rules)
            with self.assertRaises(FileExistsError):
                tokenizer.save(path)

    def test_saved_mapping_corruption_is_rejected(self) -> None:
        tokenizer = BPETokenizer.train("banana banana", vocab_size=275)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "bpe_vocab.json"
            tokenizer.save(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["token_to_id"]["00"] = 9
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mapping"):
                BPETokenizer.load(path)

    def test_unseen_text_uses_byte_fallback_without_unknown_ids(self) -> None:
        tokenizer = BPETokenizer.train("small training sample", vocab_size=275)
        unseen = "A never-seen phrase: xyz 2048!"
        ids = tokenizer.encode(unseen)
        self.assertTrue(all(0 <= token_id < tokenizer.vocab_size for token_id in ids))
        self.assertEqual(tokenizer.decode(ids), unseen)

    def test_unicode_text_round_trip(self) -> None:
        tokenizer = BPETokenizer.train("café café", vocab_size=275)
        text = "naïve café — 🌍"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_empty_training_and_input(self) -> None:
        tokenizer = BPETokenizer.train("", vocab_size=280)
        self.assertEqual(tokenizer.vocab_size, BASE_VOCAB_SIZE)
        self.assertEqual(tokenizer.encode(""), [])
        self.assertEqual(tokenizer.decode([]), "")

    def test_invalid_configuration_and_token_ids_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 256"):
            BPETokenizer.train("text", vocab_size=255)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            BPETokenizer.train("text", min_pair_frequency=0)
        tokenizer = BPETokenizer.train("text")
        with self.assertRaisesRegex(ValueError, "invalid token ID"):
            tokenizer.decode([tokenizer.vocab_size])
        with self.assertRaises(TypeError):
            tokenizer.decode([True])

    def test_unencodable_surrogate_is_rejected_clearly(self) -> None:
        tokenizer = BPETokenizer.train("simple")
        with self.assertRaisesRegex(ValueError, "valid UTF-8"):
            tokenizer.encode("\ud800")


if __name__ == "__main__":
    unittest.main()
