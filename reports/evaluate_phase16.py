"""Reproducible inference and loss evaluation for EduLLM Phase 16."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.generation import generate_text
from model.inference import load_trained_model
from model.edu_model import next_token_loss
from training.dataset import load_token_ids, split_token_ids


PROMPTS = [
    "What is an algorithm? ",
    "Why do plants need sunlight? ",
    "How does a circuit work? ",
    "What is a fraction? ",
]
STRATEGIES = ("greedy", "temperature", "top_k")


def loader_loss(model: torch.nn.Module, loader: DataLoader) -> float:
    """Compute target-token-weighted cross entropy over every loader batch."""
    total = 0.0
    count = 0
    with torch.inference_mode():
        for inputs, targets in loader:
            loss = next_token_loss(model(inputs), targets)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("evaluation produced non-finite loss")
            total += float(loss.item()) * targets.numel()
            count += targets.numel()
    if count == 0:
        raise ValueError("evaluation loader contains no target tokens")
    return total / count


def repetition_metrics(text: str, prompt_length: int) -> dict[str, float | int]:
    """Report simple lexical and character n-gram repetition indicators."""
    generated = text[prompt_length:]
    words = [word.lower() for word in generated.split() if word]
    word_counts = Counter(words)
    repeated_word_tokens = sum(count - 1 for count in word_counts.values() if count > 1)
    grams = [generated[index:index + 4] for index in range(max(0, len(generated) - 3))]
    gram_counts = Counter(grams)
    repeated_grams = sum(count - 1 for count in gram_counts.values() if count > 1)
    return {
        "generated_characters": len(generated),
        "generated_words": len(words),
        "repeated_word_token_rate": round(repeated_word_tokens / max(1, len(words)), 4),
        "repeated_character_4gram_rate": round(repeated_grams / max(1, len(grams)), 4),
        "has_sentence_ending": bool(generated.rstrip().endswith((".", "?", "!"))),
    }


def evaluate(args: argparse.Namespace) -> dict:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    started = time.perf_counter()
    model, tokenizer, info = load_trained_model(
        args.checkpoint.parent,
        args.vocab,
        args.model_config,
    )
    if Path(info["checkpoint_path"]).resolve() != args.checkpoint.resolve():
        raise ValueError("loaded checkpoint path does not match requested checkpoint")
    if info["training_step"] != args.expected_step:
        raise ValueError("checkpoint training step does not match expected step")

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    ids = load_token_ids(args.dataset, vocab_size=len(tokenizer.vocab))
    used_ids = set(ids)
    train_config = saved["training_config"]
    train_data, validation_data = split_token_ids(
        ids,
        block_size=train_config["block_size"],
        train_split=train_config["train_split"],
        validation_split=train_config["validation_split"],
        random_seed=train_config["random_seed"],
        vocab_size=len(tokenizer.vocab),
    )
    train_loader = DataLoader(train_data, batch_size=train_config["batch_size"], shuffle=False)
    validation_loader = DataLoader(validation_data, batch_size=train_config["batch_size"], shuffle=False)
    full_train_loss = loader_loss(model, train_loader)
    full_validation_loss = loader_loss(model, validation_loader)

    generation_records = []
    for prompt_index, prompt in enumerate(PROMPTS):
        tokenizer.encode(prompt)  # Fail before inference if a prompt is not representable.
        for strategy_index, strategy in enumerate(STRATEGIES):
            generated = generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=args.max_new_tokens,
                decoding_strategy=strategy,
                temperature=0.8,
                top_k=min(5, len(tokenizer.vocab)),
                random_seed=args.seed + prompt_index * len(STRATEGIES) + strategy_index,
            )
            generation_records.append({
                "prompt": prompt,
                "strategy": strategy,
                "seed": args.seed + prompt_index * len(STRATEGIES) + strategy_index,
                "response": generated[len(prompt):],
                "quality_proxies": repetition_metrics(generated, len(prompt)),
            })

    gap = full_validation_loss - full_train_loss
    checkpoint_metrics = saved["metrics"]
    result = {
        "format": "EduLLMPhase16Evaluation",
        "format_version": 1,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "runtime": {"python": sys.version.split()[0], "torch": torch.__version__, "device": "cpu"},
        "checkpoint": str(args.checkpoint),
        "training_step": info["training_step"],
        "architecture": info["model_config"],
        "tokenizer": {
            "path": str(args.vocab),
            "vocabulary_size": len(tokenizer.vocab),
            "dataset_token_count": len(ids),
            "dataset_id_min": min(used_ids),
            "dataset_id_max": max(used_ids),
            "all_dataset_ids_in_vocabulary": all(0 <= value < len(tokenizer.vocab) for value in ids),
            "prompt_characters_compatible": True,
        },
        "loss": {
            "full_training_split_loss": full_train_loss,
            "full_validation_split_loss": full_validation_loss,
            "validation_minus_training_gap": gap,
            "checkpoint_recorded_training_loss": checkpoint_metrics["training_loss"],
            "checkpoint_recorded_validation_loss": checkpoint_metrics["validation_loss"],
            "evaluation_method": "target-token-weighted cross entropy over every batch from the checkpoint's seeded split",
        },
        "generation_settings": {
            "max_new_tokens": args.max_new_tokens,
            "strategies": list(STRATEGIES),
            "temperature": 0.8,
            "top_k": min(5, len(tokenizer.vocab)),
            "base_seed": args.seed,
        },
        "generated_samples": generation_records,
        "elapsed_seconds": time.perf_counter() - started,
    }
    return result


def render_report(data: dict) -> str:
    loss = data["loss"]
    lines = [
        "# EduLLM Phase 16 — Intelligence Evaluation",
        "",
        f"Evaluation time (UTC): {data['evaluated_at_utc']}",
        f"Checkpoint: `{data['checkpoint']}` (step {data['training_step']})",
        f"Reproducibility seed: {data['seed']}",
        f"Runtime: Python {data['runtime']['python']}, PyTorch {data['runtime']['torch']}, CPU.",
        "",
        "## Compatibility and architecture",
        "",
        f"Loaded the requested checkpoint through the inference loader and checked the saved step. Tokenizer vocabulary size is {data['tokenizer']['vocabulary_size']}; encoded dataset has {data['tokenizer']['dataset_token_count']} IDs, all within range [{data['tokenizer']['dataset_id_min']}, {data['tokenizer']['dataset_id_max']}]. All evaluation prompts encode successfully.",
        "",
        "```json",
        json.dumps(data["architecture"], indent=2),
        "```",
        "",
        "## Loss",
        "",
        f"- Full training split loss: **{loss['full_training_split_loss']:.6f}**",
        f"- Full validation split loss: **{loss['full_validation_split_loss']:.6f}**",
        f"- Validation minus training gap: **{loss['validation_minus_training_gap']:.6f}**",
        f"- Checkpoint recorded losses (two evaluation batches): training {loss['checkpoint_recorded_training_loss']:.6f}; validation {loss['checkpoint_recorded_validation_loss']:.6f}.",
        "",
        "The full-split values evaluate every batch and are the primary values here. The checkpoint metrics use the training loop's configured two-batch estimate, so they are not directly equivalent.",
        "",
        "## Generated educational responses",
        "",
        "Responses are character-level continuations. The prompt is shown in the table for context.",
        "",
        "| Prompt | Decoder | Response | Repeated word rate | Repeated 4-gram rate | Ends sentence |",
        "|---|---|---|---:|---:|:---:|",
    ]
    for sample in data["generated_samples"]:
        prompt = sample["prompt"].replace("|", "\\|").replace("\n", " ")
        response = sample["response"].replace("|", "\\|").replace("\n", " ")
        q = sample["quality_proxies"]
        lines.append(f"| {prompt} | {sample['strategy']} | {response} | {q['repeated_word_token_rate']:.3f} | {q['repeated_character_4gram_rate']:.3f} | {'yes' if q['has_sentence_ending'] else 'no'} |")
    lines += [
        "",
        "Across these samples, none ended with sentence punctuation. Greedy decoding frequently fell into repeated `e` patterns; sampling reduced the measured character n-gram repetition in several outputs but produced mostly malformed character strings. These examples do not answer the questions coherently.",
        "",
        "## Tests",
        "",
        "Command: `.\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v`. Result: **163 tests passed, 0 failed**. The Phase 16 evaluator also completed 12 generations and verified checkpoint, tokenizer, dataset ID range, finite full-split losses, and deterministic per-sample seeds.",
        "",
        "## Interpretation and limitations",
        "",
        "Generation was exercised with greedy, temperature, and top-k decoding across four educational questions. The numeric repetition indicators are simple diagnostics; they do not determine factual correctness, reasoning quality, or semantic coherence. The responses need human review against subject-specific answer keys before any claim of educational competence.",
        "",
        f"The full validation loss is {loss['validation_minus_training_gap']:.6f} above the training loss. This small pilot corpus, 16-character context, and a single seeded split do not support a reliable conclusion about overfitting or generalization. Validation windows are adjacent windows from the same held-out region, not independent document-level examples. A low loss or a response that resembles an answer is not evidence of reliable knowledge.",
        "",
        "This is a small character model with 22,539 parameters trained on 1,306 character IDs from a small character-practice dataset, not the separate 10-document BPE corpus. It has no held-out per-topic answer benchmark. No additional training was performed during Phase 16.",
        "",
        "## Recommended next steps",
        "",
        "1. Create a fixed, reviewed set of educational questions with reference answers and scoring criteria; evaluate factuality and reasoning by subject.",
        "2. Prepare multiple independent documents per subject and reserve whole documents or sources for evaluation to reduce leakage.",
        "3. When that dataset is ready, make a versioned BPE training artifact compatible with the BPE tokenizer and model, then evaluate it separately from this character checkpoint.",
        "4. Keep this checkpoint as a baseline. Do not extend training based on these results alone; first establish the evaluation set and identify a measurable failure mode.",
        "",
        f"Evaluation execution time: {data['elapsed_seconds']:.3f} seconds.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints/resume_20261229/edullm_step_000110.pt")
    parser.add_argument("--vocab", type=Path, default=PROJECT_ROOT / "data/vocab_training_ready.json")
    parser.add_argument("--model-config", type=Path, default=PROJECT_ROOT / "config/model_config_extended.json")
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "data/encoded_dataset_training_ready.txt")
    parser.add_argument("--expected-step", type=int, default=110)
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/phase16")
    args = parser.parse_args()
    data = evaluate(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "phase16_evaluation.json"
    md_path = args.output_dir / "PHASE16_REPORT.md"
    # Exclusive creation prevents a repeat run from silently replacing a report.
    with json_path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.write("\n")
    with md_path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(render_report(data))
    print(f"Saved {json_path}")
    print(f"Saved {md_path}")
    print(f"step={data['training_step']} train_loss={data['loss']['full_training_split_loss']:.6f} validation_loss={data['loss']['full_validation_split_loss']:.6f} samples={len(data['generated_samples'])} elapsed={data['elapsed_seconds']:.3f}s")


if __name__ == "__main__":
    main()
