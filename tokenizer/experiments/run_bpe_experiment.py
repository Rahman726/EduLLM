"""Train and inspect a small BPE vocabulary using existing cleaned EduLLM text."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe_tokenizer import BPETokenizer


def main() -> None:
    """Run a tokenizer-only experiment without changing dataset/model files."""
    data_path = PROJECT_ROOT / "data" / "educational_cleaned.txt"
    output_directory = Path(__file__).resolve().parent
    vocabulary_path = output_directory / "educational_bpe_vocab.json"
    summary_path = output_directory / "educational_bpe_summary.json"

    for path in (vocabulary_path, summary_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing experiment output: {path}")

    text = data_path.read_text(encoding="utf-8")
    tokenizer = BPETokenizer.train(text, vocab_size=300, min_pair_frequency=2)
    token_ids = tokenizer.encode(text)
    reconstructed = tokenizer.decode(token_ids)
    if reconstructed != text:
        raise RuntimeError("BPE experiment failed exact text reconstruction")

    tokenizer.save(vocabulary_path)
    summary = {
        "dataset": str(data_path.relative_to(PROJECT_ROOT)),
        "vocab_size_requested": 300,
        "vocab_size_learned": tokenizer.vocab_size,
        "min_pair_frequency": tokenizer.min_pair_frequency,
        "merge_count": len(tokenizer.merge_rules),
        "utf8_bytes": len(text.encode("utf-8")),
        "encoded_token_count": len(token_ids),
        "token_reduction_percent": round(
            100 * (1 - len(token_ids) / max(1, len(text.encode("utf-8")))), 2
        ),
        "exact_reconstruction": True,
        "vocabulary_file": vocabulary_path.name,
    }
    with summary_path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(summary, output, indent=2)
        output.write("\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
