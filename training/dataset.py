"""Datasets and configuration helpers for next-character training batches."""

import json
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


def load_token_ids(path: str | Path, vocab_size: int | None = None) -> list[int]:
    """Load whitespace-separated integer token IDs with helpful validation."""
    token_path = Path(path)
    try:
        content = token_path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise FileNotFoundError(f"encoded dataset file not found: {token_path}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"encoded dataset is not valid UTF-8: {token_path}") from error

    tokens: list[int] = []
    for position, value in enumerate(content.split(), start=1):
        try:
            token_id = int(value)
        except ValueError as error:
            raise ValueError(f"token {position} is not an integer: {value!r}") from error
        if token_id < 0:
            raise ValueError(f"token {position} is negative: {token_id}")
        if vocab_size is not None and token_id >= vocab_size:
            raise ValueError(
                f"token {position} has ID {token_id}, outside vocabulary size {vocab_size}"
            )
        tokens.append(token_id)
    return tokens


class NextTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Return fixed-size input and one-step-shifted target tensors.

    A flat token sequence creates one continuous region. A sequence of token
    sequences creates separate regions; windows never cross their boundaries.
    Each item has ``block_size`` input IDs and ``block_size`` target IDs.
    """

    def __init__(
        self,
        token_ids: Sequence[int] | Sequence[Sequence[int]],
        block_size: int,
        vocab_size: int | None = None,
    ) -> None:
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        if vocab_size is not None and (
            isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0
        ):
            raise ValueError("vocab_size must be a positive integer")
        if isinstance(token_ids, (str, bytes)):
            raise TypeError("token_ids must be a sequence of integers")

        values = list(token_ids)
        if not values:
            raise ValueError("token dataset is empty")

        # Support one sequence or several independent split regions.
        if isinstance(values[0], int) and not isinstance(values[0], bool):
            raw_segments = [values]
        elif isinstance(values[0], Sequence) and not isinstance(values[0], (str, bytes)):
            raw_segments = [list(segment) for segment in values]
        else:
            raise TypeError("token_ids must contain integers or sequences of integers")

        checked_segments: list[tuple[int, ...]] = []
        for segment_number, segment in enumerate(raw_segments, start=1):
            if not segment:
                continue
            checked: list[int] = []
            for token_number, token_id in enumerate(segment, start=1):
                if isinstance(token_id, bool) or not isinstance(token_id, int):
                    raise TypeError(
                        f"token {token_number} in region {segment_number} must be an integer"
                    )
                if token_id < 0:
                    raise ValueError(
                        f"token {token_number} in region {segment_number} is negative: {token_id}"
                    )
                if vocab_size is not None and token_id >= vocab_size:
                    raise ValueError(
                        f"token {token_number} in region {segment_number} has ID {token_id}, "
                        f"outside vocabulary size {vocab_size}"
                    )
                checked.append(token_id)
            checked_segments.append(tuple(checked))

        if not checked_segments:
            raise ValueError("token dataset is empty")
        if any(len(segment) <= block_size for segment in checked_segments):
            raise ValueError(
                f"each token region must contain at least block_size + 1 ({block_size + 1}) IDs"
            )

        self.block_size = block_size
        self.segments = tuple(checked_segments)
        self._segment_sample_counts = tuple(len(segment) - block_size for segment in self.segments)
        self._length = sum(self._segment_sample_counts)

    def __len__(self) -> int:
        """Return the number of valid next-token windows."""
        return self._length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the input window and its target shifted forward by one ID."""
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("dataset index must be an integer")
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError("dataset index out of range")

        # Translate the global dataset index to a start position in one region.
        local_index = index
        for segment, sample_count in zip(self.segments, self._segment_sample_counts):
            if local_index < sample_count:
                start = local_index
                inputs = segment[start : start + self.block_size]
                targets = segment[start + 1 : start + self.block_size + 1]
                return (
                    torch.tensor(inputs, dtype=torch.long),
                    torch.tensor(targets, dtype=torch.long),
                )
            local_index -= sample_count

        # The bounds check above makes this unreachable, but keeps the return
        # type explicit if the indexing code is changed later.
        raise IndexError("dataset index out of range")


def split_token_ids(
    token_ids: Sequence[int],
    block_size: int,
    train_split: float = 0.9,
    validation_split: float = 0.1,
    random_seed: int = 42,
    vocab_size: int | None = None,
) -> tuple[NextTokenDataset, NextTokenDataset]:
    """Split into disjoint contiguous regions, then build independent datasets.

    Up to 100 equal-sized source regions are assigned to train or validation
    with a seeded shuffle. Since each source token belongs to one region only,
    no input or target window can overlap across the two resulting datasets.
    """
    _validate_split_values(train_split, validation_split, random_seed)
    # Reuse dataset validation before slicing the source sequence.
    checked = NextTokenDataset(token_ids, block_size, vocab_size=vocab_size)
    if len(checked.segments) != 1:
        raise ValueError("split_token_ids expects one flat token sequence")
    tokens = checked.segments[0]

    region_count = min(100, len(tokens) // (block_size + 1))
    if region_count < 2:
        required = 2 * (block_size + 1)
        raise ValueError(
            f"not enough token IDs to create separate training and validation regions; "
            f"at least {required} IDs are required"
        )

    validation_region_count = round(region_count * validation_split)
    validation_region_count = max(1, min(region_count - 1, validation_region_count))
    region_size, extra_tokens = divmod(len(tokens), region_count)
    regions: list[tuple[int, ...]] = []
    start = 0
    for region_index in range(region_count):
        size = region_size + (1 if region_index < extra_tokens else 0)
        regions.append(tokens[start : start + size])
        start += size

    shuffled_indices = list(range(region_count))
    random.Random(random_seed).shuffle(shuffled_indices)
    validation_indices = set(shuffled_indices[:validation_region_count])
    train_regions = [region for index, region in enumerate(regions) if index not in validation_indices]
    validation_regions = [region for index, region in enumerate(regions) if index in validation_indices]

    return (
        NextTokenDataset(train_regions, block_size, vocab_size=vocab_size),
        NextTokenDataset(validation_regions, block_size, vocab_size=vocab_size),
    )


def _validate_split_values(
    train_split: float,
    validation_split: float,
    random_seed: int,
) -> None:
    """Check split ratios and seed before using them."""
    for name, value in (("train_split", train_split), ("validation_split", validation_split)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number between 0 and 1")
        if value <= 0 or value >= 1:
            raise ValueError(f"{name} must be greater than 0 and less than 1")
    if not math.isclose(train_split + validation_split, 1.0, abs_tol=1e-9):
        raise ValueError("train_split and validation_split must add up to 1.0")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int) or random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer")


def validate_training_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate required training settings and return a plain dictionary."""
    if not isinstance(config, Mapping):
        raise ValueError("training configuration must be a JSON object")
    required = {"block_size", "batch_size", "train_split", "validation_split", "random_seed"}
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"training configuration is missing: {', '.join(missing)}")

    for name in ("block_size", "batch_size"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    _validate_split_values(
        config["train_split"], config["validation_split"], config["random_seed"]
    )
    return dict(config)


def load_training_config(path: str | Path) -> dict[str, Any]:
    """Read and validate a JSON training configuration file."""
    config_path = Path(path)
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"training configuration not found: {config_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in training configuration {config_path}: {error}") from error
    return validate_training_config(config)
