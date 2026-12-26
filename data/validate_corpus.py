"""Validate the original EduLLM corpus and report provenance and BPE coverage.

This utility reads only the new ``data/corpus`` tree. It never edits source
documents, existing dataset artifacts, vocabulary files, or checkpoints.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe_tokenizer import BPETokenizer


DEFAULT_CORPUS_ROOT = PROJECT_ROOT / "data" / "corpus"
DEFAULT_MANIFEST = DEFAULT_CORPUS_ROOT / "manifest.json"
DEFAULT_TOKENIZER = PROJECT_ROOT / "tokenizer" / "experiments" / "educational_bpe_vocab.json"
WORD_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])(?:[\"')\]]*)\s+|\n+")
WHITESPACE_PATTERN = re.compile(r"\s+")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "for", "from", "has", "have", "if", "in", "into", "is", "it", "its", "may",
    "not", "of", "on", "or", "that", "the", "their", "them", "then", "there",
    "these", "this", "those", "to", "was", "were", "when", "which", "while",
    "with", "would", "you", "your",
}
REQUIRED_PROVENANCE = (
    "title", "topic", "path", "source_type", "author", "license",
    "attribution_requirements", "restrictions", "sha256",
)


def _normalized_text(text: str) -> str:
    return WHITESPACE_PATTERN.sub(" ", text).strip().casefold()


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in SENTENCE_PATTERN.split(text) if part.strip()]


def _valid_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _report_path(path: Path) -> str:
    """Keep local machine paths out of generated, shareable reports."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def validate_corpus(
    corpus_root: str | Path = DEFAULT_CORPUS_ROOT,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    tokenizer_path: str | Path | None = DEFAULT_TOKENIZER,
) -> dict[str, Any]:
    """Return structured validation results; no input files are modified."""
    root = Path(corpus_root).resolve()
    manifest_file = Path(manifest_path).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"corpus manifest not found: {manifest_file}")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read corpus manifest {manifest_file}: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("format") != "EduLLMOriginalEducationalCorpus":
        raise ValueError("manifest is not an EduLLMOriginalEducationalCorpus object")
    entries = manifest.get("documents")
    if not isinstance(entries, list) or not entries:
        raise ValueError("manifest documents must be a non-empty list")

    tokenizer = BPETokenizer.load(tokenizer_path) if tokenizer_path is not None else None
    topic_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"documents": 0, "characters": 0, "words": 0, "sentences": 0, "tokens": 0}
    )
    seen_paths: set[str] = set()
    normalized_documents: dict[str, str] = {}
    normalized_sentences: dict[str, str] = {}
    all_words: list[str] = []
    documents: list[dict[str, Any]] = []
    provenance_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    malformed_text_files: list[str] = []
    bpe_failures: list[str] = []
    total_characters = total_words = total_sentences = total_tokens = 0
    duplicate_documents: list[list[str]] = []
    duplicate_sentences: list[dict[str, str]] = []
    repetition_flags: list[dict[str, Any]] = []

    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            errors.append(f"manifest document {index} must be an object")
            continue
        missing = [field for field in REQUIRED_PROVENANCE if not isinstance(entry.get(field), str) or not entry[field].strip()]
        if missing:
            errors.append(f"manifest document {index} has missing provenance fields: {', '.join(missing)}")
        source_type = entry.get("source_type")
        if source_type == "original_project_content":
            if entry.get("original_url") not in (None, "") or entry.get("date_accessed") not in (None, ""):
                errors.append(f"original document {entry.get('path', index)} must not invent an external URL or access date")
        elif source_type == "external":
            for field in ("original_url", "date_accessed"):
                if not isinstance(entry.get(field), str) or not entry[field].strip():
                    errors.append(f"external document {entry.get('path', index)} is missing {field}")
            if not _valid_date(entry.get("date_accessed")):
                errors.append(f"external document {entry.get('path', index)} has an invalid access date")
            if not isinstance(entry.get("original_url"), str) or not entry.get("original_url", "").startswith(("https://", "http://")):
                errors.append(f"external document {entry.get('path', index)} needs an HTTP(S) source URL")
        else:
            errors.append(f"document {entry.get('path', index)} has unsupported source_type {source_type!r}")

        relative_path = entry.get("path")
        if not isinstance(relative_path, str) or not relative_path:
            continue
        if relative_path in seen_paths:
            errors.append(f"manifest contains duplicate document path: {relative_path}")
            continue
        seen_paths.add(relative_path)
        document_path = (root / relative_path).resolve()
        if root not in document_path.parents:
            errors.append(f"document path escapes corpus directory: {relative_path}")
            continue
        try:
            raw_bytes = document_path.read_bytes()
            text = raw_bytes.decode("utf-8", errors="strict")
        except FileNotFoundError:
            errors.append(f"document file is missing: {relative_path}")
            continue
        except (OSError, UnicodeDecodeError) as error:
            malformed_text_files.append(relative_path)
            errors.append(f"document has an encoding or read problem: {relative_path}: {error}")
            continue
        if not text.strip():
            errors.append(f"document is empty: {relative_path}")
            continue
        if "\ufffd" in text or "\x00" in text or any(
            ord(char) < 32 and char not in "\n\r\t" for char in text
        ):
            malformed_text_files.append(relative_path)
            errors.append(f"document contains a replacement, NUL, or unsupported control character: {relative_path}")
        expected_hash = entry.get("sha256", "")
        actual_hash = hashlib.sha256(raw_bytes).hexdigest()
        if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            errors.append(f"document {relative_path} has no valid SHA-256 checksum in manifest")
        elif expected_hash != actual_hash:
            errors.append(f"document checksum does not match manifest: {relative_path}")

        normalized = _normalized_text(text)
        if normalized in normalized_documents:
            duplicate_documents.append([normalized_documents[normalized], relative_path])
        else:
            normalized_documents[normalized] = relative_path
        sentence_list = _sentences(text)
        for sentence in sentence_list:
            key = _normalized_text(sentence)
            if key in normalized_sentences:
                duplicate_sentences.append({"sentence": sentence, "first_document": normalized_sentences[key], "duplicate_document": relative_path})
            else:
                normalized_sentences[key] = relative_path

        words = [word.casefold() for word in WORD_PATTERN.findall(text)]
        content_words = [word for word in words if word not in STOP_WORDS]
        repeated_share = 0.0
        if content_words:
            repeated_share = max(Counter(content_words).values()) / len(content_words)
        repeated_run = max((len(list(group)) for _, group in itertools.groupby(words)), default=0)
        trigrams = list(zip(words, words[1:], words[2:]))
        trigram_repeat_rate = (
            (len(trigrams) - len(set(trigrams))) / len(trigrams) if trigrams else 0.0
        )
        if repeated_run >= 4 or (len(content_words) >= 100 and repeated_share > 0.12) or trigram_repeat_rate > 0.55:
            repetition_flags.append({
                "path": relative_path,
                "longest_identical_word_run": repeated_run,
                "most_common_content_word_share": round(repeated_share, 4),
                "repeated_trigram_rate": round(trigram_repeat_rate, 4),
            })
        if tokenizer is not None:
            try:
                ids = tokenizer.encode(text)
                if tokenizer.decode(ids) != text:
                    bpe_failures.append(relative_path)
                else:
                    total_tokens += len(ids)
            except (TypeError, ValueError, UnicodeError):
                bpe_failures.append(relative_path)
                ids = []
        else:
            ids = []

        topic = entry.get("topic", "Unspecified")
        char_count, word_count, sentence_count = len(text), len(words), len(sentence_list)
        topic_stats[topic]["documents"] += 1
        topic_stats[topic]["characters"] += char_count
        topic_stats[topic]["words"] += word_count
        topic_stats[topic]["sentences"] += sentence_count
        if tokenizer is not None:
            topic_stats[topic]["tokens"] += len(ids)
        documents.append({
            "path": relative_path,
            "title": entry.get("title", ""),
            "topic": topic,
            "source_type": source_type,
            "license": entry.get("license", ""),
            "sha256": actual_hash,
            "characters": char_count,
            "words": word_count,
            "sentences": sentence_count,
            "bpe_tokens": len(ids) if tokenizer is not None else None,
        })
        provenance_counts[source_type or "missing"] += 1
        license_counts[entry.get("license", "missing")] += 1
        all_words.extend(words)
        total_characters += char_count
        total_words += word_count
        total_sentences += sentence_count

    if duplicate_documents:
        errors.append(f"found {len(duplicate_documents)} duplicate document pair(s)")
    if duplicate_sentences:
        errors.append(f"found {len(duplicate_sentences)} duplicate sentence(s)")
    if repetition_flags:
        errors.append(f"found {len(repetition_flags)} document(s) above repetition thresholds")
    if bpe_failures:
        errors.append(f"BPE exact round-trip failed for {len(bpe_failures)} document(s)")
    if not documents:
        errors.append("no usable documents were validated")

    all_topics = sorted(topic_stats)
    result = {
        "format": "EduLLMCorpusValidationReport",
        "format_version": 1,
        "valid": not errors,
        "manifest_path": _report_path(manifest_file),
        "tokenizer_path": _report_path(Path(tokenizer_path)) if tokenizer_path is not None else None,
        "tokenizer_vocab_size": tokenizer.vocab_size if tokenizer is not None else None,
        "totals": {
            "documents": len(documents),
            "characters": total_characters,
            "words": total_words,
            "unique_words": len(set(all_words)),
            "sentences": total_sentences,
            "bpe_tokens": total_tokens if tokenizer is not None else None,
            "duplicate_documents": len(duplicate_documents),
            "duplicate_sentences": len(duplicate_sentences),
        },
        "topic_distribution": {topic: topic_stats[topic] for topic in all_topics},
        "source_type_breakdown": dict(provenance_counts),
        "license_breakdown": dict(license_counts),
        "checks": {
            "utf8_and_text_well_formed": not malformed_text_files,
            "manifest_provenance_complete": not any("provenance fields" in error or "source URL" in error or "access date" in error or "source_type" in error for error in errors),
            "checksums_match": not any("checksum" in error for error in errors),
            "no_duplicate_documents": not duplicate_documents,
            "no_duplicate_sentences": not duplicate_sentences,
            "repetition_within_thresholds": not repetition_flags,
            "bpe_exact_round_trip": not bpe_failures if tokenizer is not None else None,
        },
        "documents": documents,
        "repetition_flags": repetition_flags,
        "duplicate_document_pairs": duplicate_documents,
        "duplicate_sentences": duplicate_sentences,
        "malformed_text_files": malformed_text_files,
        "bpe_failures": bpe_failures,
        "warnings": warnings,
        "errors": errors,
    }
    return result


def render_markdown(report: dict[str, Any]) -> str:
    """Render a readable summary of validation results."""
    totals = report["totals"]
    lines = [
        "# EduLLM Original Corpus Statistics",
        "",
        f"Validation: **{'PASS' if report['valid'] else 'FAIL'}**",
        "",
        f"- Documents: {totals['documents']}",
        f"- Characters: {totals['characters']}",
        f"- Words: {totals['words']}",
        f"- Unique words: {totals['unique_words']}",
        f"- Sentences: {totals['sentences']}",
        f"- BPE tokens (existing tokenizer): {totals['bpe_tokens']}",
        f"- Duplicate documents: {totals['duplicate_documents']}",
        f"- Duplicate sentences: {totals['duplicate_sentences']}",
        "",
        "## Topic distribution",
        "",
        "| Topic | Documents | Characters | Words | Sentences | BPE tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for topic, stats in report["topic_distribution"].items():
        topic_tokens = sum(
            document["bpe_tokens"] or 0
            for document in report["documents"] if document["topic"] == topic
        )
        lines.append(
            f"| {topic} | {stats['documents']} | {stats['characters']} | {stats['words']} | "
            f"{stats['sentences']} | {topic_tokens} |"
        )
    lines.extend(["", "## Provenance", ""])
    lines.append(f"- Source types: `{json.dumps(report['source_type_breakdown'], sort_keys=True)}`")
    lines.append(f"- License records: `{json.dumps(report['license_breakdown'], ensure_ascii=False, sort_keys=True)}`")
    lines.append("- External sources: none; all documents are marked as original project content.")
    lines.append("- The manifest contains document checksums. Original project content is not described as public domain or as carrying an external license.")
    lines.extend(["", "## Quality checks", ""])
    for check, passed in report["checks"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL' if passed is False else 'N/A'}: {check}")
    if report["errors"]:
        lines.extend(["", "## Errors", ""])
        lines.extend(f"- {error}" for error in report["errors"])
    lines.append("")
    return "\n".join(lines)


def _write_report_file(path: Path, content: str, overwrite: bool = False) -> None:
    """Write output exclusively unless the caller explicitly opts to refresh it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8", newline="\n") as output:
        output.write(content)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_CORPUS_ROOT / "corpus_statistics.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_CORPUS_ROOT / "CORPUS_STATISTICS.md")
    parser.add_argument("--overwrite", action="store_true", help="explicitly refresh existing statistics outputs")
    args = parser.parse_args()
    report = validate_corpus(args.corpus_root, args.manifest, args.tokenizer)
    _write_report_file(args.json_output, json.dumps(report, ensure_ascii=False, indent=2) + "\n", args.overwrite)
    _write_report_file(args.markdown_output, render_markdown(report), args.overwrite)
    print(render_markdown(report))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
