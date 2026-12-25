"""Automated tests for the basic character tokenizer."""

import unittest

from tokenizer.basic_tokenizer import CharacterTokenizer, STANDARD_ENGLISH_CHARACTERS


class CharacterTokenizerTests(unittest.TestCase):
    def test_vocabulary_and_mappings(self) -> None:
        tokenizer = CharacterTokenizer("banana")

        self.assertEqual(tokenizer.vocab, ["a", "b", "n"])
        self.assertEqual(tokenizer.char_to_id, {"a": 0, "b": 1, "n": 2})
        self.assertEqual(tokenizer.id_to_char, {0: "a", 1: "b", 2: "n"})

    def test_hello_round_trip(self) -> None:
        tokenizer = CharacterTokenizer("hello")

        self.assertEqual(tokenizer.decode(tokenizer.encode("hello")), "hello")

    def test_educational_ai_round_trip(self) -> None:
        tokenizer = CharacterTokenizer("educational AI")

        self.assertEqual(tokenizer.decode(tokenizer.encode("educational AI")), "educational AI")

    def test_empty_text(self) -> None:
        tokenizer = CharacterTokenizer("")

        self.assertEqual(tokenizer.vocab, [])
        self.assertEqual(tokenizer.encode(""), [])
        self.assertEqual(tokenizer.decode([]), "")

    def test_repeated_characters_are_preserved(self) -> None:
        tokenizer = CharacterTokenizer("aaaa")

        self.assertEqual(tokenizer.vocab, ["a"])
        self.assertEqual(tokenizer.encode("aaaa"), [0, 0, 0, 0])
        self.assertEqual(tokenizer.decode([0, 0, 0, 0]), "aaaa")

    def test_unknown_character_raises_value_error(self) -> None:
        tokenizer = CharacterTokenizer("hello")

        with self.assertRaisesRegex(ValueError, "unknown character"):
            tokenizer.encode("z")

    def test_invalid_token_id_raises_value_error(self) -> None:
        tokenizer = CharacterTokenizer("hello")

        with self.assertRaisesRegex(ValueError, "invalid token ID"):
            tokenizer.decode([99])

    def test_non_integer_token_id_raises_type_error(self) -> None:
        tokenizer = CharacterTokenizer("hello")

        with self.assertRaisesRegex(TypeError, "token ID must be an integer"):
            tokenizer.decode(["0"])

    def test_non_string_inputs_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            CharacterTokenizer(123)  # type: ignore[arg-type]

        tokenizer = CharacterTokenizer("hello")
        with self.assertRaises(TypeError):
            tokenizer.encode(123)  # type: ignore[arg-type]

    def test_standard_english_vocabulary_supports_requested_characters(self) -> None:
        tokenizer = CharacterTokenizer.with_standard_english_vocabulary("educational text")
        required = set(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,?!:;'\"-() \n"
        )

        self.assertTrue(required.issubset(set(tokenizer.vocab)))
        self.assertEqual(len(tokenizer.vocab), len(set(tokenizer.vocab)))
        self.assertEqual(len(tokenizer.vocab), 75)
        prompt = "What is computer science?"
        self.assertEqual(tokenizer.decode(tokenizer.encode(prompt)), prompt)

    def test_extended_vocabulary_preserves_all_existing_token_ids(self) -> None:
        text = "Computer science uses 0, 1, and 8.\n"
        existing = CharacterTokenizer(text)
        extended = CharacterTokenizer.with_standard_english_vocabulary(text)

        self.assertEqual(extended.vocab[: len(existing.vocab)], existing.vocab)
        for character, old_id in existing.char_to_id.items():
            self.assertEqual(extended.char_to_id[character], old_id)

    def test_explicit_saved_vocabulary_preserves_its_order(self) -> None:
        tokenizer = CharacterTokenizer.from_vocabulary(["b", "a", "?"])

        self.assertEqual(tokenizer.encode("b?a"), [0, 2, 1])
        self.assertEqual(tokenizer.decode([0, 2, 1]), "b?a")

    def test_rejects_invalid_explicit_or_extra_vocabulary_characters(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            CharacterTokenizer.from_vocabulary(["a", "a"])
        with self.assertRaisesRegex(ValueError, "single-character"):
            CharacterTokenizer("abc", extra_characters=["word"])

    def test_old_corpus_vocabulary_still_rejects_unseen_characters_explicitly(self) -> None:
        tokenizer = CharacterTokenizer("what is science")

        with self.assertRaisesRegex(ValueError, "unknown character 'W'"):
            tokenizer.encode("What")


if __name__ == "__main__":
    unittest.main()
