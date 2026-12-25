"""Clean EduLLM's plain-text educational dataset and report basic statistics."""

from pathlib import Path


def clean_text(text: str) -> str:
    """Normalize line endings, collapse whitespace, and discard blank lines.

    Punctuation and the order of non-whitespace characters are preserved.
    Whitespace between words becomes a single ordinary space.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines = []
    for line in normalized.split("\n"):
        # split/join removes leading/trailing whitespace and collapses runs.
        cleaned_line = " ".join(line.split())
        if cleaned_line:
            cleaned_lines.append(cleaned_line)
    return "\n".join(cleaned_lines)


def dataset_statistics(text: str) -> dict[str, int]:
    """Return line, character, word, and unique-character counts for text."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    lines = text.splitlines()
    return {
        "lines": len(lines),
        "characters": len(text),
        "words": len(text.split()),
        "unique_characters": len(set(text)),
    }


def prepare_dataset(input_path: str | Path, output_path: str | Path) -> dict[str, int]:
    """Read, clean, and save a dataset, then return statistics for its result."""
    source = Path(input_path)
    destination = Path(output_path)
    cleaned = clean_text(source.read_text(encoding="utf-8"))

    # Explicit newline handling makes the saved file consistent on Windows too.
    with destination.open("w", encoding="utf-8", newline="\n") as output_file:
        output_file.write(cleaned)
        if cleaned:
            output_file.write("\n")
    return dataset_statistics(cleaned)


def main() -> None:
    """Prepare the bundled dataset and print its cleaned-text statistics."""
    data_directory = Path(__file__).resolve().parent
    output_path = data_directory / "educational_cleaned.txt"
    stats = prepare_dataset(data_directory / "educational.txt", output_path)

    print(f"Cleaned dataset saved to: {output_path}")
    print(f"Lines: {stats['lines']}")
    print(f"Characters: {stats['characters']}")
    print(f"Words: {stats['words']}")
    print(f"Unique characters: {stats['unique_characters']}")


if __name__ == "__main__":
    main()
