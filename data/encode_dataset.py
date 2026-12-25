"""Encode the cleaned educational text with EduLLM's character tokenizer."""

import json
import argparse
from pathlib import Path
import sys
from typing import Any

# Running this file directly puts data/ on sys.path; add the project root so
# the existing tokenizer package can be imported without installation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.basic_tokenizer import CharacterTokenizer


def encode_dataset(
    input_path: str | Path,
    encoded_path: str | Path,
    vocab_path: str | Path,
    include_standard_english_characters: bool = False,
) -> dict[str, Any]:
    """Encode a UTF-8 text file and save IDs plus the tokenizer vocabulary.

    The output files are written only after decoding the IDs reproduces the
    input exactly. The returned dictionary is useful for scripts and tests.
    """
    source = Path(input_path)
    encoded_destination = Path(encoded_path)
    vocab_destination = Path(vocab_path)

    try:
        text = source.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise FileNotFoundError(f"dataset file not found: {source}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"dataset is not valid UTF-8: {source}") from error
    except OSError as error:
        raise OSError(f"could not read dataset file {source}: {error}") from error

    if not text.strip():
        raise ValueError(f"dataset is empty: {source}")

    if not isinstance(include_standard_english_characters, bool):
        raise TypeError("include_standard_english_characters must be a bool")
    tokenizer = (
        CharacterTokenizer.with_standard_english_vocabulary(text)
        if include_standard_english_characters
        else CharacterTokenizer(text)
    )
    token_ids = tokenizer.encode(text)
    reconstructed_text = tokenizer.decode(token_ids)
    if reconstructed_text != text:
        raise ValueError("tokenizer verification failed: decoded text does not match input")

    # IDs are stored as readable, space-separated integers, one line per file.
    encoded_destination.write_text(
        " ".join(str(token_id) for token_id in token_ids) + "\n",
        encoding="utf-8",
    )
    vocabulary_data = {
        "vocabulary": tokenizer.vocab,
        "char_to_id": tokenizer.char_to_id,
    }
    vocab_destination.write_text(
        json.dumps(vocabulary_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "token_ids": token_ids,
        "vocabulary": tokenizer.vocab,
        "char_to_id": tokenizer.char_to_id,
        "reconstructed_text": reconstructed_text,
    }


def main() -> None:
    """Encode the bundled data, optionally into separate expanded-vocab files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extended-english-vocabulary",
        action="store_true",
        help="append standard English characters while preserving existing corpus IDs",
    )
    parser.add_argument("--encoded-output", type=Path, help="optional output token-ID file")
    parser.add_argument("--vocab-output", type=Path, help="optional output vocabulary JSON")
    args = parser.parse_args()
    data_directory = Path(__file__).resolve().parent
    if args.extended_english_vocabulary:
        default_encoded = data_directory / "encoded_dataset_extended.txt"
        default_vocab = data_directory / "vocab_extended.json"
    else:
        default_encoded = data_directory / "encoded_dataset.txt"
        default_vocab = data_directory / "vocab.json"
    encoded_path = args.encoded_output or default_encoded
    vocab_path = args.vocab_output or default_vocab
    if args.extended_english_vocabulary:
        for output_path in (encoded_path, vocab_path):
            if output_path.exists():
                raise FileExistsError(f"refusing to overwrite existing expanded vocabulary output: {output_path}")
    result = encode_dataset(
        data_directory / "educational_cleaned.txt",
        encoded_path,
        vocab_path,
        include_standard_english_characters=args.extended_english_vocabulary,
    )
    print(f"Encoded dataset saved to: {encoded_path}")
    print(f"Vocabulary saved to: {vocab_path}")
    print(f"Token count: {len(result['token_ids'])}")
    print(f"Vocabulary size: {len(result['vocabulary'])}")
    print("Exact reconstruction verified.")


if __name__ == "__main__":
    main()
