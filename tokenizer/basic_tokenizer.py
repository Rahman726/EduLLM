"""A small character-level tokenizer implemented with Python's built-ins."""

from collections.abc import Iterable


STANDARD_ENGLISH_CHARACTERS = tuple(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
    ".,?!:;'\"-()"
    " \n"
)


class CharacterTokenizer:
    """Map individual characters to stable integer IDs and back.

    The vocabulary is created from the text passed to the constructor. Its
    sorted order makes the same set of characters produce the same IDs.
    """

    def __init__(self, text: str, extra_characters: Iterable[str] | None = None) -> None:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        # Preserve the original sorted, corpus-derived vocabulary as a prefix.
        self.vocab = sorted(set(text))
        if extra_characters is not None:
            for character in extra_characters:
                if not isinstance(character, str) or len(character) != 1:
                    raise ValueError("extra_characters must contain single-character strings")
                if character not in self.vocab:
                    self.vocab.append(character)
        self._build_mappings()

    def _build_mappings(self) -> None:
        """Create both directions of the ID mapping from the ordered vocabulary."""
        if len(set(self.vocab)) != len(self.vocab):
            raise ValueError("vocabulary cannot contain duplicate characters")
        self.char_to_id = {character: token_id for token_id, character in enumerate(self.vocab)}
        self.id_to_char = {token_id: character for character, token_id in self.char_to_id.items()}

    @classmethod
    def with_standard_english_vocabulary(cls, text: str) -> "CharacterTokenizer":
        """Keep the corpus vocabulary IDs, then append common English characters.

        Appending instead of sorting the combined set preserves every existing
        ID for the same source text. Models still need a matching vocabulary size.
        """
        return cls(text, extra_characters=STANDARD_ENGLISH_CHARACTERS)

    @classmethod
    def from_vocabulary(cls, vocabulary: Iterable[str]) -> "CharacterTokenizer":
        """Construct a tokenizer from a saved ordered vocabulary without sorting it."""
        if isinstance(vocabulary, (str, bytes)):
            raise TypeError("vocabulary must be an iterable of single-character strings")
        values = list(vocabulary)
        if any(not isinstance(character, str) or len(character) != 1 for character in values):
            raise ValueError("vocabulary must contain only single-character strings")
        if len(set(values)) != len(values):
            raise ValueError("vocabulary cannot contain duplicate characters")
        tokenizer = cls.__new__(cls)
        tokenizer.vocab = values
        tokenizer._build_mappings()
        return tokenizer

    def encode(self, text: str) -> list[int]:
        """Convert text to character IDs, rejecting characters outside the vocabulary."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        encoded = []
        for character in text:
            try:
                encoded.append(self.char_to_id[character])
            except KeyError as error:
                raise ValueError(
                    f"unknown character {character!r}; it is not in this tokenizer vocabulary"
                ) from error
        return encoded

    def decode(self, token_ids: Iterable[int]) -> str:
        """Convert valid character IDs back to text."""
        if isinstance(token_ids, (str, bytes)):
            raise TypeError("token_ids must be an iterable of integers")

        try:
            iterator = iter(token_ids)
        except TypeError as error:
            raise TypeError("token_ids must be an iterable of integers") from error

        characters = []
        for token_id in iterator:
            # bool is an int subclass, but it is not a meaningful token ID here.
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError(f"token ID must be an integer, got {type(token_id).__name__}")
            try:
                characters.append(self.id_to_char[token_id])
            except KeyError as error:
                raise ValueError(f"invalid token ID: {token_id}") from error
        return "".join(characters)
