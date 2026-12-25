"""Tests for greedy, temperature, and top-k character generation."""

import unittest

import torch
from torch import nn

from model.generation import generate_text, validate_generation_config
from tokenizer.basic_tokenizer import CharacterTokenizer


class ToyModel(nn.Module):
    """Small deterministic next-character model used only by unit tests."""

    def __init__(self, vocab_size: int = 4, block_size: int = 2, logits: list[float] | None = None):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.config = {"vocab_size": vocab_size, "block_size": block_size}
        self.fixed_logits = logits
        self.context_lengths: list[int] = []

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        self.context_lengths.append(token_ids.shape[1])
        batch, sequence = token_ids.shape
        output = torch.zeros(batch, sequence, self.config["vocab_size"])
        for batch_index in range(batch):
            next_id = (int(token_ids[batch_index, -1]) + 1) % self.config["vocab_size"]
            scores = self.fixed_logits or [0.0] * self.config["vocab_size"]
            output[batch_index, -1] = torch.tensor(scores)
            if self.fixed_logits is None:
                output[batch_index, -1, next_id] = 2.0
        return output


class GenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = CharacterTokenizer("abcd")

    def test_greedy_decoding_selects_highest_logit_and_decodes(self) -> None:
        model = ToyModel(logits=[0.0, 0.5, 3.0, 1.0])

        result = generate_text(model, self.tokenizer, "a", max_new_tokens=2, decoding_strategy="greedy")

        self.assertEqual(result, "acc")

    def test_temperature_sampling_is_deterministic_with_seed(self) -> None:
        model = ToyModel(logits=[0.0, 0.0, 0.0, 0.0])
        first = generate_text(
            model, self.tokenizer, "a", 8, "temperature", temperature=0.7, random_seed=25
        )
        second = generate_text(
            model, self.tokenizer, "a", 8, "temperature", temperature=0.7, random_seed=25
        )

        self.assertEqual(first, second)

    def test_top_k_limits_sampling_to_k_best_ids(self) -> None:
        model = ToyModel(logits=[0.0, 3.0, 4.0, 20.0])

        result = generate_text(
            model, self.tokenizer, "a", 10, "top_k", temperature=1.0, top_k=2, random_seed=4
        )

        self.assertTrue(set(result[1:]).issubset({"c", "d"}))

    def test_long_prompt_is_retained_and_model_context_is_cropped(self) -> None:
        model = ToyModel(block_size=2)

        result = generate_text(model, self.tokenizer, "abcd", max_new_tokens=2)

        self.assertTrue(result.startswith("abcd"))
        self.assertEqual(model.context_lengths, [2, 2])

    def test_rejects_empty_and_unknown_character_prompts(self) -> None:
        model = ToyModel()
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            generate_text(model, self.tokenizer, "")
        with self.assertRaisesRegex(ValueError, "unknown character.*expanded vocabulary"):
            generate_text(model, self.tokenizer, "z")

    def test_rejects_bad_temperature_and_top_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "temperature.*greater than zero"):
            validate_generation_config(
                {"max_new_tokens": 1, "temperature": 0, "top_k": 2, "decoding_strategy": "temperature", "random_seed": 1},
                vocab_size=4,
            )
        with self.assertRaisesRegex(ValueError, "top_k.*between 1 and vocab_size"):
            validate_generation_config(
                {"max_new_tokens": 1, "temperature": 1.0, "top_k": 5, "decoding_strategy": "top_k", "random_seed": 1},
                vocab_size=4,
            )

    def test_rejects_invalid_strategy_and_non_string_prompt(self) -> None:
        with self.assertRaisesRegex(ValueError, "decoding_strategy"):
            generate_text(ToyModel(), self.tokenizer, "a", decoding_strategy="nucleus")
        with self.assertRaises(TypeError):
            generate_text(ToyModel(), self.tokenizer, None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
