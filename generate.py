"""Interactive terminal demo for the latest trained EduLLM checkpoint."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.generation import generate_text, load_generation_config
from model.inference import load_trained_model


def main() -> None:
    """Load trained weights once, then accept prompts until the user exits."""
    data_directory = PROJECT_ROOT / "data"
    model, tokenizer, info = load_trained_model(
        PROJECT_ROOT / "checkpoints",
        data_directory / "vocab.json",
        PROJECT_ROOT / "config" / "model_config.json",
    )
    settings = load_generation_config(
        str(PROJECT_ROOT / "config" / "generation_config.json"),
        vocab_size=len(tokenizer.vocab),
    )
    print(
        f"EduLLM inference on CPU using training step {info['training_step']} "
        f"({info['checkpoint_path'].name}). Enter 'quit' or 'exit' to stop."
    )
    print("This small educational model may generate incorrect text.")

    while True:
        try:
            prompt = input("\nPrompt: ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting EduLLM.")
            return
        if prompt.strip().lower() in {"quit", "exit"}:
            print("Exiting EduLLM.")
            return

        strategy_choice = input("Decoding [g=greedy, t=temperature, k=top-k] (Enter=default): ").strip().lower()
        strategy = {"g": "greedy", "t": "temperature", "k": "top_k", "": settings["decoding_strategy"]}.get(strategy_choice)
        if strategy is None:
            print("Choose g, t, or k.")
            continue
        try:
            generated = generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=settings["max_new_tokens"],
                decoding_strategy=strategy,
                temperature=settings["temperature"],
                top_k=settings["top_k"],
                random_seed=settings["random_seed"],
            )
        except (TypeError, ValueError, FloatingPointError) as error:
            print(f"Could not generate from that prompt: {error}")
            continue
        print(f"EduLLM: {generated[len(prompt):]}")


if __name__ == "__main__":
    main()
