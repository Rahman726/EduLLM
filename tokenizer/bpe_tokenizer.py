"""A small byte-level BPE tokenizer implemented with the Python standard library."""

from collections import Counter
import json
import os
from pathlib import Path
import tempfile
from typing import Iterable


BASE_VOCAB_SIZE = 256
FORMAT_NAME = "EduLLMByteBPE"
FORMAT_VERSION = 1


class BPETokenizer:
    """Train and use byte-pair merges while preserving arbitrary UTF-8 text.

    IDs 0 through 255 always represent the corresponding single byte. Learned
    tokens are appended after those base entries, so unseen text never needs an
    unknown-token replacement: its UTF-8 bytes are always representable.
    """

    def __init__(
        self,
        tokens: list[bytes],
        merge_rules: list[tuple[int, int, int]],
        min_pair_frequency: int,
    ) -> None:
        self._validate_state(tokens, merge_rules, min_pair_frequency)
        self.tokens = list(tokens)
        self.merge_rules = list(merge_rules)
        self.min_pair_frequency = min_pair_frequency
        self.vocab_size = len(self.tokens)
        self.token_to_id = {token: token_id for token_id, token in enumerate(self.tokens)}

    @staticmethod
    def _validate_state(
        tokens: list[bytes],
        merge_rules: list[tuple[int, int, int]],
        min_pair_frequency: int,
    ) -> None:
        if not isinstance(tokens, list) or len(tokens) < BASE_VOCAB_SIZE:
            raise ValueError("BPE vocabulary must contain all 256 base byte tokens")
        if any(not isinstance(token, bytes) or not token for token in tokens):
            raise ValueError("BPE tokens must be non-empty byte strings")
        if tokens[:BASE_VOCAB_SIZE] != [bytes((value,)) for value in range(BASE_VOCAB_SIZE)]:
            raise ValueError("BPE vocabulary must start with byte IDs 0 through 255")
        if len(set(tokens)) != len(tokens):
            raise ValueError("BPE vocabulary contains duplicate byte tokens")
        if isinstance(min_pair_frequency, bool) or not isinstance(min_pair_frequency, int) or min_pair_frequency <= 0:
            raise ValueError("min_pair_frequency must be a positive integer")
        if not isinstance(merge_rules, list):
            raise ValueError("merge_rules must be a list")

        for expected_id, rule in enumerate(merge_rules, start=BASE_VOCAB_SIZE):
            if not isinstance(rule, tuple) or len(rule) != 3:
                raise ValueError(f"merge rule {expected_id - BASE_VOCAB_SIZE + 1} is invalid")
            left_id, right_id, new_id = rule
            if any(isinstance(value, bool) or not isinstance(value, int) for value in rule):
                raise ValueError("merge rule IDs must be integers")
            if new_id != expected_id or left_id < 0 or right_id < 0 or left_id >= new_id or right_id >= new_id:
                raise ValueError("merge rules must refer to earlier tokens and append IDs in order")
            if new_id >= len(tokens) or tokens[new_id] != tokens[left_id] + tokens[right_id]:
                raise ValueError("merged token bytes do not match their merge rule")
        if BASE_VOCAB_SIZE + len(merge_rules) != len(tokens):
            raise ValueError("BPE vocabulary size does not match its merge rules")

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int = 300,
        min_pair_frequency: int = 2,
    ) -> "BPETokenizer":
        """Learn frequent adjacent byte-token pairs from ``text``.

        Pair-frequency ties are resolved by the byte content of the left and
        right token, giving repeatable vocabularies for the same input.
        Training stops at ``vocab_size`` or when no pair meets the minimum.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be an integer at least {BASE_VOCAB_SIZE}")
        if isinstance(min_pair_frequency, bool) or not isinstance(min_pair_frequency, int) or min_pair_frequency <= 0:
            raise ValueError("min_pair_frequency must be a positive integer")
        try:
            raw_bytes = text.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("text contains characters that cannot be encoded as valid UTF-8") from error

        tokens = [bytes((value,)) for value in range(BASE_VOCAB_SIZE)]
        sequence = list(raw_bytes)
        merge_rules: list[tuple[int, int, int]] = []
        token_to_id = {token: token_id for token_id, token in enumerate(tokens)}

        while len(tokens) < vocab_size:
            pair_counts = Counter(zip(sequence, sequence[1:]))
            eligible = [
                (pair, count)
                for pair, count in pair_counts.items()
                if count >= min_pair_frequency
                and tokens[pair[0]] + tokens[pair[1]] not in token_to_id
            ]
            if not eligible:
                break

            # Highest frequency wins. Byte strings provide a stable tie-break.
            (left_id, right_id), _ = min(
                eligible,
                key=lambda item: (
                    -item[1],
                    tokens[item[0][0]],
                    tokens[item[0][1]],
                ),
            )
            new_token = tokens[left_id] + tokens[right_id]
            new_id = len(tokens)
            tokens.append(new_token)
            token_to_id[new_token] = new_id
            merge_rules.append((left_id, right_id, new_id))

            merged_sequence: list[int] = []
            position = 0
            while position < len(sequence):
                if (
                    position + 1 < len(sequence)
                    and sequence[position] == left_id
                    and sequence[position + 1] == right_id
                ):
                    merged_sequence.append(new_id)
                    position += 2
                else:
                    merged_sequence.append(sequence[position])
                    position += 1
            sequence = merged_sequence

        return cls(tokens, merge_rules, min_pair_frequency)

    def encode(self, text: str) -> list[int]:
        """Encode text as UTF-8 byte IDs, then apply the saved merges in order."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        try:
            token_ids = list(text.encode("utf-8"))
        except UnicodeEncodeError as error:
            raise ValueError("text contains characters that cannot be encoded as valid UTF-8") from error

        for left_id, right_id, new_id in self.merge_rules:
            merged: list[int] = []
            position = 0
            while position < len(token_ids):
                if (
                    position + 1 < len(token_ids)
                    and token_ids[position] == left_id
                    and token_ids[position + 1] == right_id
                ):
                    merged.append(new_id)
                    position += 2
                else:
                    merged.append(token_ids[position])
                    position += 1
            token_ids = merged
        return token_ids

    def decode(self, token_ids: Iterable[int]) -> str:
        """Join token bytes and decode once, preserving multi-byte Unicode."""
        if isinstance(token_ids, (str, bytes)):
            raise TypeError("token_ids must be an iterable of integer token IDs")
        try:
            iterator = iter(token_ids)
        except TypeError as error:
            raise TypeError("token_ids must be an iterable of integer token IDs") from error

        output = bytearray()
        for position, token_id in enumerate(iterator, start=1):
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError(f"token ID at position {position} must be an integer")
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"invalid token ID at position {position}: {token_id}")
            output.extend(self.tokens[token_id])
        try:
            return output.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("token IDs do not decode to valid UTF-8 text") from error

    def save(self, path: str | Path, overwrite: bool = False) -> Path:
        """Save vocabulary and merge rules as JSON; refuse overwrite by default."""
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a bool")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION,
            "base_vocab_size": BASE_VOCAB_SIZE,
            "vocab_size": self.vocab_size,
            "min_pair_frequency": self.min_pair_frequency,
            "tokens_hex": [token.hex() for token in self.tokens],
            "token_to_id": {token.hex(): token_id for token_id, token in enumerate(self.tokens)},
            "merge_rules": [list(rule) for rule in self.merge_rules],
        }

        temp_path: Path | None = None
        try:
            descriptor, temp_name = tempfile.mkstemp(
                prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
            )
            temp_path = Path(temp_name)
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
                json.dump(payload, output, ensure_ascii=True, indent=2)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            if overwrite:
                os.replace(temp_path, destination)
            else:
                # Linking is atomic and fails if another file already exists.
                os.link(temp_path, destination)
                temp_path.unlink()
            return destination
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        """Load a saved tokenizer and validate every mapping and merge rule."""
        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise FileNotFoundError(f"BPE vocabulary file not found: {source}") from error
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"could not read BPE vocabulary {source}: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError("BPE vocabulary file must contain a JSON object")
        if payload.get("format") != FORMAT_NAME or payload.get("format_version") != FORMAT_VERSION:
            raise ValueError("unsupported BPE vocabulary format or version")
        if payload.get("base_vocab_size") != BASE_VOCAB_SIZE:
            raise ValueError("BPE vocabulary has an incompatible base byte vocabulary")

        try:
            token_hex = payload["tokens_hex"]
            mapping = payload["token_to_id"]
            rules_data = payload["merge_rules"]
            if not isinstance(token_hex, list) or not isinstance(mapping, dict) or not isinstance(rules_data, list):
                raise ValueError("BPE tokens, mapping, and merge rules have invalid types")
            tokens = [bytes.fromhex(value) for value in token_hex]
            if any(not isinstance(value, str) for value in token_hex):
                raise ValueError("BPE token byte values must be hexadecimal strings")
            merge_rules = [tuple(rule) for rule in rules_data]
            min_pair_frequency = payload["min_pair_frequency"]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"BPE vocabulary data is invalid: {error}") from error

        if payload.get("vocab_size") != len(tokens):
            raise ValueError("declared BPE vocabulary size does not match token list")
        expected_mapping = {token.hex(): token_id for token_id, token in enumerate(tokens)}
        if mapping != expected_mapping:
            raise ValueError("BPE token-to-ID mapping does not match token list")
        return cls(tokens, merge_rules, min_pair_frequency)
