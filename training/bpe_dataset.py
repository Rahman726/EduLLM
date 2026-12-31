"""Separate BPE corpus preparation and next-token datasets for EduLLM."""

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from tokenizer.bpe_tokenizer import BPETokenizer


DATASET_FORMAT = "EduLLMBpeTrainingDataset"
DATASET_VERSION = 1
TOPICS = (
    "Computer Science",
    "Mathematics",
    "General Science",
    "English",
    "Physics",
    "Biology",
    "Chemistry",
    "Artificial Intelligence and Machine Learning",
    "Robotics and IoT",
    "Everyday General Knowledge",
    "English Language",
)


def validate_bpe_training_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate block, batch, split, and seed settings for the BPE pipeline."""
    if not isinstance(config, Mapping):
        raise ValueError("BPE training configuration must be a JSON object")
    required = {"block_size", "batch_size", "train_split", "random_seed"}
    missing = sorted(required - set(config))
    if missing:
        raise ValueError("BPE training configuration is missing: " + ", ".join(missing))
    for name in ("block_size", "batch_size"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    split = config["train_split"]
    if isinstance(split, bool) or not isinstance(split, (int, float)) or not 0 < split < 1:
        raise ValueError("train_split must be greater than 0 and less than 1")
    seed = config["random_seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("random_seed must be a non-negative integer")
    optional_positive_integers = (
        "max_training_steps", "evaluation_interval", "checkpoint_interval"
    )
    for name in optional_positive_integers:
        if name in config and (
            isinstance(config[name], bool) or not isinstance(config[name], int) or config[name] <= 0
        ):
            raise ValueError(f"{name} must be a positive integer")
    if "learning_rate" in config:
        value = config["learning_rate"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("learning_rate must be a finite positive number")
    if "weight_decay" in config:
        value = config["weight_decay"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("weight_decay must be a finite non-negative number")
    if "gradient_clipping" in config:
        value = config["gradient_clipping"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("gradient_clipping must be a finite positive number")
    if "device" in config and config["device"] != "cpu":
        raise ValueError("BPE training supports CPU device only")
    return dict(config)


def load_bpe_training_config(path: str | Path) -> dict[str, Any]:
    """Read a separate BPE pipeline configuration file."""
    config_path = Path(path)
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"BPE training config not found: {config_path}") from error
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read BPE training config {config_path}: {error}") from error
    return validate_bpe_training_config(payload)


def split_educational_sentences(text: str) -> list[dict[str, str]]:
    """Return topic-tagged prose sentences, leaving headings as metadata."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    current_topic: str | None = None
    segments: list[dict[str, str]] = []
    for line_number, raw_line in enumerate(normalized.split("\n"), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line in TOPICS:
            current_topic = line
            continue
        if current_topic is None:
            raise ValueError(f"dataset line {line_number} appears before a recognized topic heading")
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", line) if part.strip()]
        for sentence in sentences:
            segments.append({"topic": current_topic, "text": sentence})
    if not segments:
        raise ValueError("educational dataset contains no prose sentences")
    return segments


def bpe_dataset_tokenizer_fingerprint(tokenizer: BPETokenizer) -> str:
    """Fingerprint exact token IDs and merge order for dataset provenance."""
    if not isinstance(tokenizer, BPETokenizer):
        raise TypeError("tokenizer must be a BPETokenizer")
    state = {
        "tokens_hex": [token.hex() for token in tokenizer.tokens],
        "merge_rules": tokenizer.merge_rules,
    }
    encoded = json.dumps(state, separators=(",", ":"), sort_keys=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def build_bpe_dataset_artifact(
    source_path: str | Path,
    tokenizer_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Encode educational sentences separately and save a new JSON artifact.

    The topic headings remain metadata rather than training tokens. Each prose
    sentence is a separate segment so future windows never cross sentence or
    topic boundaries. The output path is created exclusively and is never
    silently overwritten.
    """
    source = Path(source_path)
    destination = Path(output_path)
    try:
        text = source.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise FileNotFoundError(f"BPE source dataset not found: {source}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"BPE source dataset is not valid UTF-8: {source}") from error

    tokenizer = BPETokenizer.load(tokenizer_path)
    sentence_segments = split_educational_sentences(text)
    encoded_segments = []
    for sentence_index, segment in enumerate(sentence_segments):
        encoded_segments.append(
            {
                "sentence_index": sentence_index,
                "topic": segment["topic"],
                "token_ids": tokenizer.encode(segment["text"]),
                "character_count": len(segment["text"]),
                "text": segment["text"],
            }
        )

    all_ids = [token_id for segment in encoded_segments for token_id in segment["token_ids"]]
    if not all_ids:
        raise ValueError("BPE encoding produced no token IDs")
    reconstructed = " ".join(
        tokenizer.decode(segment["token_ids"]) for segment in encoded_segments
    )
    expected = " ".join(segment["text"] for segment in sentence_segments)
    if reconstructed != expected:
        raise ValueError("BPE dataset verification failed: encoded sentences did not reconstruct")

    topic_statistics: dict[str, dict[str, int]] = {}
    for topic in TOPICS:
        topic_segments = [segment for segment in encoded_segments if segment["topic"] == topic]
        topic_statistics[topic] = {
            "sentences": len(topic_segments),
            "characters": sum(segment["character_count"] for segment in topic_segments),
            "tokens": sum(len(segment["token_ids"]) for segment in topic_segments),
        }
    prose_character_count = sum(segment["character_count"] for segment in encoded_segments)
    payload = {
        "format": DATASET_FORMAT,
        "format_version": DATASET_VERSION,
        "source_file": str(source),
        "tokenizer_file": str(tokenizer_path),
        "tokenizer_fingerprint": bpe_dataset_tokenizer_fingerprint(tokenizer),
        "vocab_size": tokenizer.vocab_size,
        "statistics": {
            "source_characters_including_headings": len(text),
            "prose_sentences": len(encoded_segments),
            "prose_characters": prose_character_count,
            "source_characters_not_encoded_as_tokens": len(text) - prose_character_count,
            "topic_headings_kept_as_metadata": True,
            "encoded_token_count": len(all_ids),
            "minimum_tokens_per_sentence": min(len(s["token_ids"]) for s in encoded_segments),
            "maximum_tokens_per_sentence": max(len(s["token_ids"]) for s in encoded_segments),
            "average_tokens_per_sentence": round(len(all_ids) / len(encoded_segments), 2),
            "topic_distribution": topic_statistics,
            "exact_reconstruction": True,
        },
        "segments": encoded_segments,
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2)
        output.write("\n")
    return payload


def load_bpe_dataset(path: str | Path) -> dict[str, Any]:
    """Load and validate the segmented BPE dataset JSON artifact."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"BPE encoded dataset not found: {source}") from error
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read BPE encoded dataset {source}: {error}") from error
    if not isinstance(payload, dict) or payload.get("format") != DATASET_FORMAT:
        raise ValueError("file is not an EduLLM BPE training dataset")
    if payload.get("format_version") != DATASET_VERSION:
        raise ValueError("unsupported BPE dataset format version")
    fingerprint = payload.get("tokenizer_fingerprint")
    # Older Phase 12 artifacts lack this optional provenance field. The
    # training engine validates their IDs by re-encoding every stored sentence.
    if fingerprint is not None and (
        not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(character not in "0123456789abcdef" for character in fingerprint)
    ):
        raise ValueError("BPE dataset tokenizer_fingerprint must be a SHA-256 hex digest")
    vocab_size = payload.get("vocab_size")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 256:
        raise ValueError("BPE dataset vocab_size must be an integer of at least 256")
    segments = payload.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("BPE dataset must contain a non-empty segments list")
    statistics = payload.get("statistics")
    if not isinstance(statistics, dict):
        raise ValueError("BPE dataset statistics must be a JSON object")
    total_ids = 0
    sentence_indices: set[int] = set()
    for segment_number, segment in enumerate(segments, start=1):
        if not isinstance(segment, dict) or not isinstance(segment.get("token_ids"), list):
            raise ValueError(f"BPE dataset segment {segment_number} is malformed")
        index = segment.get("sentence_index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index in sentence_indices:
            raise ValueError(f"BPE dataset segment {segment_number} has an invalid sentence_index")
        sentence_indices.add(index)
        if not isinstance(segment.get("topic"), str) or not isinstance(segment.get("text"), str):
            raise ValueError(f"BPE dataset segment {segment_number} needs topic and text strings")
        if segment.get("character_count") != len(segment["text"]):
            raise ValueError(f"BPE dataset segment {segment_number} has an incorrect character count")
        for token_number, token_id in enumerate(segment["token_ids"], start=1):
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise ValueError(
                    f"token {token_number} in segment {segment_number} must be an integer"
                )
            if token_id < 0 or token_id >= vocab_size:
                raise ValueError(
                    f"token {token_number} in segment {segment_number} is outside "
                    f"vocabulary size {vocab_size}: {token_id}"
                )
        total_ids += len(segment["token_ids"])
    if statistics.get("prose_sentences") != len(segments):
        raise ValueError("BPE dataset sentence statistics do not match segment count")
    if statistics.get("encoded_token_count") != total_ids:
        raise ValueError("BPE dataset token statistics do not match encoded IDs")
    return payload


class BpeNextTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Make fixed-size next-token windows without crossing segment boundaries."""

    def __init__(
        self,
        token_segments: Sequence[Sequence[int]],
        block_size: int = 16,
        vocab_size: int = 300,
    ) -> None:
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 256:
            raise ValueError("vocab_size must be an integer of at least 256")
        if not isinstance(token_segments, Sequence) or isinstance(token_segments, (str, bytes)):
            raise TypeError("token_segments must be a sequence of token sequences")
        if not token_segments:
            raise ValueError("token_segments must not be empty")

        checked_segments: list[tuple[int, ...]] = []
        for segment_number, segment in enumerate(token_segments, start=1):
            if not isinstance(segment, Sequence) or isinstance(segment, (str, bytes)):
                raise TypeError(f"token segment {segment_number} must be a sequence")
            if len(segment) <= block_size:
                raise ValueError(
                    f"token segment {segment_number} has {len(segment)} IDs; "
                    f"at least block_size + 1 ({block_size + 1}) are required"
                )
            checked: list[int] = []
            for position, token_id in enumerate(segment, start=1):
                if isinstance(token_id, bool) or not isinstance(token_id, int):
                    raise TypeError(
                        f"token {position} in segment {segment_number} must be an integer"
                    )
                if token_id < 0 or token_id >= vocab_size:
                    raise ValueError(
                        f"token {position} in segment {segment_number} is outside "
                        f"vocabulary size {vocab_size}: {token_id}"
                    )
                checked.append(token_id)
            checked_segments.append(tuple(checked))

        self.segments = tuple(checked_segments)
        self.block_size = block_size
        self.vocab_size = vocab_size
        self._sample_counts = tuple(len(segment) - block_size for segment in self.segments)
        self._length = sum(self._sample_counts)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("dataset index must be an integer")
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError("dataset index out of range")
        local_index = index
        for segment, sample_count in zip(self.segments, self._sample_counts):
            if local_index < sample_count:
                start = local_index
                inputs = segment[start : start + self.block_size]
                targets = segment[start + 1 : start + self.block_size + 1]
                return (
                    torch.tensor(inputs, dtype=torch.long),
                    torch.tensor(targets, dtype=torch.long),
                )
            local_index -= sample_count
        raise IndexError("dataset index out of range")


def split_bpe_segments(
    token_segments: Sequence[Sequence[int]],
    block_size: int = 16,
    train_split: float = 0.9,
    random_seed: int = 42,
    vocab_size: int = 300,
) -> tuple[BpeNextTokenDataset, BpeNextTokenDataset, dict[str, Any]]:
    """Split whole sentence segments, then create windows independently.

    No sentence is divided between train and validation. The returned metadata
    lists every assigned segment index so callers can audit the split.
    """
    if isinstance(train_split, bool) or not isinstance(train_split, (int, float)) or not 0 < train_split < 1:
        raise ValueError("train_split must be greater than 0 and less than 1")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int) or random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer")
    # Validate all source segments before the seeded assignment; no short
    # sentence or invalid token is silently dropped.
    full_dataset = BpeNextTokenDataset(token_segments, block_size, vocab_size)
    segment_count = len(full_dataset.segments)
    if segment_count < 2:
        raise ValueError("at least two sentence segments are required for a split")

    validation_count = max(1, min(segment_count - 1, round(segment_count * (1 - train_split))))
    shuffled_indices = list(range(segment_count))
    random.Random(random_seed).shuffle(shuffled_indices)
    validation_indices = sorted(shuffled_indices[:validation_count])
    validation_set = set(validation_indices)
    training_indices = [i for i in range(segment_count) if i not in validation_set]
    train_dataset = BpeNextTokenDataset(
        [full_dataset.segments[i] for i in training_indices], block_size, vocab_size
    )
    validation_dataset = BpeNextTokenDataset(
        [full_dataset.segments[i] for i in validation_indices], block_size, vocab_size
    )
    metadata = {
        "train_segment_indices": training_indices,
        "validation_segment_indices": validation_indices,
        "train_segment_count": len(training_indices),
        "validation_segment_count": len(validation_indices),
        "train_window_count": len(train_dataset),
        "validation_window_count": len(validation_dataset),
        "no_segment_overlap": not (set(training_indices) & validation_set),
    }
    return train_dataset, validation_dataset, metadata


def make_bpe_dataloaders(
    train_dataset: BpeNextTokenDataset,
    validation_dataset: BpeNextTokenDataset,
    batch_size: int = 8,
    random_seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Create deterministic CPU-friendly training and ordered validation loaders."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int) or random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer")
    generator = torch.Generator(device="cpu").manual_seed(random_seed)
    training_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)
    return training_loader, validation_loader
