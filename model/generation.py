"""Autoregressive character-level text generation for EduLLM."""

import json
import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from tokenizer.basic_tokenizer import CharacterTokenizer


DECODING_STRATEGIES = {"greedy", "temperature", "top_k"}


def validate_generation_config(
    config: Mapping[str, Any], vocab_size: int
) -> dict[str, Any]:
    """Validate generation settings against the tokenizer vocabulary size."""
    if not isinstance(config, Mapping):
        raise ValueError("generation configuration must be a JSON object")
    required = {"max_new_tokens", "temperature", "top_k", "decoding_strategy", "random_seed"}
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"generation configuration is missing: {', '.join(missing)}")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")

    max_new_tokens = config["max_new_tokens"]
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    temperature = config["temperature"]
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("temperature must be a finite number greater than zero")
    top_k = config["top_k"]
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= vocab_size:
        raise ValueError(f"top_k must be an integer between 1 and vocab_size ({vocab_size})")
    if config["decoding_strategy"] not in DECODING_STRATEGIES:
        options = ", ".join(sorted(DECODING_STRATEGIES))
        raise ValueError(f"decoding_strategy must be one of: {options}")
    seed = config["random_seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("random_seed must be a non-negative integer")
    return dict(config)


def load_generation_config(path: str, vocab_size: int) -> dict[str, Any]:
    """Read and validate a JSON generation configuration."""
    from pathlib import Path

    config_path = Path(path)
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"generation configuration not found: {config_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in generation configuration {config_path}: {error}") from error
    return validate_generation_config(config, vocab_size)


def _choose_next_token(
    next_logits: torch.Tensor,
    strategy: str,
    temperature: float,
    top_k: int,
    generator: torch.Generator,
) -> int:
    """Choose one token ID using greedy, temperature, or top-k decoding."""
    if strategy == "greedy":
        return int(torch.argmax(next_logits).item())
    scaled_logits = next_logits / temperature
    if strategy == "top_k":
        values, indices = torch.topk(scaled_logits, k=top_k)
        probabilities = torch.softmax(values, dim=-1)
        choice = torch.multinomial(probabilities, num_samples=1, generator=generator)
        return int(indices[choice].item())
    probabilities = torch.softmax(scaled_logits, dim=-1)
    choice = torch.multinomial(probabilities, num_samples=1, generator=generator)
    return int(choice.item())


def generate_text(
    model: nn.Module,
    tokenizer: CharacterTokenizer,
    prompt: str,
    max_new_tokens: int = 40,
    decoding_strategy: str = "greedy",
    temperature: float = 1.0,
    top_k: int | None = None,
    random_seed: int = 42,
) -> str:
    """Generate a continuation, cropping context while retaining the full prompt.

    ``top_k`` strategy samples only among its k highest-scoring IDs. The
    temperature strategy samples from the full vocabulary after rescaling logits.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(tokenizer, CharacterTokenizer):
        raise TypeError("tokenizer must be a CharacterTokenizer")
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    if not prompt:
        raise ValueError("prompt must not be empty")
    effective_top_k = min(5, len(tokenizer.vocab)) if top_k is None else top_k
    config = validate_generation_config(
        {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": effective_top_k,
            "decoding_strategy": decoding_strategy,
            "random_seed": random_seed,
        },
        vocab_size=len(tokenizer.vocab),
    )
    try:
        token_ids = tokenizer.encode(prompt)
    except ValueError as error:
        raise ValueError(
            f"{error}. The active checkpoint supports {len(tokenizer.vocab)} characters; "
            "a checkpoint trained with an expanded vocabulary is required for new characters."
        ) from error
    if not token_ids:
        raise ValueError("prompt must contain at least one character")
    model_config = getattr(model, "config", {})
    context_size = model_config.get("max_sequence_length", model_config.get("block_size"))
    if isinstance(context_size, bool) or not isinstance(context_size, int) or context_size <= 0:
        raise ValueError("model config must define a positive block_size or max_sequence_length")
    model_device = next(model.parameters(), torch.empty(0)).device
    if model_device.type != "cpu":
        raise ValueError("text generation is configured for CPU-only inference")
    generator = torch.Generator(device="cpu").manual_seed(config["random_seed"])
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for _ in range(config["max_new_tokens"]):
                # Keep the newest context window; the original prompt remains in token_ids.
                context = token_ids[-context_size:]
                input_tensor = torch.tensor([context], dtype=torch.long, device=model_device)
                logits = model(input_tensor)
                if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] != len(context):
                    raise ValueError("model must return logits shaped (1, sequence_length, vocab_size)")
                if logits.shape[-1] != len(tokenizer.vocab):
                    raise ValueError("model output vocabulary size does not match tokenizer")
                next_logits = logits[0, -1]
                if not torch.isfinite(next_logits).all().item():
                    raise FloatingPointError("model produced non-finite next-token logits")
                next_id = _choose_next_token(
                    next_logits,
                    config["decoding_strategy"],
                    config["temperature"],
                    config["top_k"],
                    generator,
                )
                token_ids.append(next_id)
    finally:
        model.train(was_training)
    return tokenizer.decode(token_ids)
