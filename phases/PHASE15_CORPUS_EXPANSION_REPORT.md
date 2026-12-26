# EduLLM Phase 15 — Educational Corpus Expansion Report

## Summary

Inspection found a separate corpus of **10 original educational documents** under `data/corpus/`, covering all requested subject areas. The document files were already present in the project at the start of this pass and were preserved. This pass added validation, provenance/checksum details, statistics, tests, and this report. Existing source text, the Phase 12 BPE artifact, the 300-token vocabulary, model configuration, checkpoints, and training history were not edited. The existing tokenizer was loaded only for exact encode/decode validation. The older `data/encoded_dataset_bpe.json` still represents the prior 13-sentence, 719-token corpus; it was not changed or treated as the new corpus artifact. No new training dataset or split artifact was created, and no model training was run.

The corpus is substantially larger than the original 13-sentence source, but 10 documents are still a pilot collection rather than a broad pretraining corpus. The documents currently have one source document per topic, which is not enough for a meaningful document-level train/validation/test split.

## Documents in the corpus

| Topic | Document |
|---|---|
| Computer Science | `computer_science/algorithms_data_and_testing.txt` |
| Mathematics | `mathematics/measurement_models_and_reasoning.txt` |
| General Science | `science/evidence_ecosystems_and_experiments.txt` |
| Physics | `physics/motion_energy_and_circuits.txt` |
| Biology | `biology/cells_traits_and_ecosystems.txt` |
| Chemistry | `chemistry/atoms_reactions_and_conservation.txt` |
| Artificial Intelligence and Machine Learning | `ai_ml/learning_from_data_and_evaluation.txt` |
| Robotics and IoT | `robotics_iot/sensors_feedback_and_connected_devices.txt` |
| Everyday General Knowledge | `general_knowledge/maps_weather_and_daily_decisions.txt` |
| English Language | `english/clear_explanations_reading_and_revision.txt` |

Each document contains connected explanatory prose, examples, comparisons, and cause-and-effect reasoning. Topics include algorithms and testing, mathematical models, scientific evidence, motion and circuits, cells and populations, chemical change, model evaluation, sensor feedback, maps and everyday claims, and clear writing. The corpus manifest records these as project-requested AI-assisted original content; no passages were copied from a textbook or external corpus.

## Corpus statistics

Validation output is saved in `data/corpus/corpus_statistics.json` and `data/corpus/CORPUS_STATISTICS.md`.

| Measure | Result |
|---|---:|
| Documents | 10 |
| Characters | 25,821 |
| Words | 4,089 |
| Unique words | 1,270 |
| Sentences | 275 |
| BPE tokens using existing vocabulary | 18,518 |
| Duplicate documents | 0 |
| Duplicate sentences | 0 |

| Topic | Documents | Characters | Words | Sentences | BPE tokens |
|---|---:|---:|---:|---:|---:|
| Computer Science | 1 | 2,899 | 462 | 30 | 2,097 |
| Mathematics | 1 | 2,546 | 421 | 26 | 1,820 |
| General Science | 1 | 2,642 | 414 | 30 | 1,882 |
| Physics | 1 | 2,479 | 391 | 30 | 1,768 |
| Biology | 1 | 2,590 | 396 | 27 | 1,860 |
| Chemistry | 1 | 2,500 | 397 | 27 | 1,799 |
| Artificial Intelligence and Machine Learning | 1 | 2,625 | 419 | 25 | 1,897 |
| Robotics and IoT | 1 | 2,496 | 397 | 27 | 1,803 |
| Everyday General Knowledge | 1 | 2,583 | 414 | 27 | 1,860 |
| English Language | 1 | 2,461 | 378 | 26 | 1,732 |

The tokenizer’s exact round-trip check succeeded for all documents. The byte-level tokenizer can represent UTF-8 input without a fixed character inventory; the validation still checks exact reconstruction and malformed control/encoding conditions.

## Source and license provenance

All 10 entries are marked `original_project_content`. The texts were drafted with an AI assistant at the user’s request and organized for EduLLM. **No external educational source was used**, so the corpus has zero external content sources, no source URLs, and no third-party content licenses to report. The manifest records each title, topic, file path, author/provenance, license-status note, attribution note, restrictions, SHA-256 checksum, and the terms-reference access date.

The manifest links the [OpenAI Terms of Use](https://openai.com/policies/terms-of-use/), which state that, between the user and OpenAI and to the extent permitted by applicable law, the user owns output. That is not a public-domain or Creative Commons dedication, does not guarantee uniqueness, and does not settle every legal question for every use or jurisdiction. The text may be similar to outputs received by others; verify the content and applicable terms before redistribution. No claim is made that these passages are public domain.

## Quality validation

`data/validate_corpus.py` validates only the new `data/corpus/` tree. It checks UTF-8 decoding, empty documents, unsupported control characters, manifest fields, external-source URL/license/access-date completeness, SHA-256 consistency, normalized duplicate documents, duplicate sentences, basic repetition thresholds, topic/word/character/sentence counts, and exact BPE encode/decode reconstruction. It does not remove or normalize source text.

Results for this corpus:

- UTF-8 and text checks: pass.
- Manifest metadata and checksums: pass.
- Empty documents: none.
- Duplicate documents and sentences: none.
- Documents over the repetition thresholds: none.
- BPE round-trip failures: none.
- External sources: none.

The repetition check is a useful mechanical screen, not a substitute for editorial review. Statistical and technical checks do not verify every educational claim. A subject-matter review is still recommended before using the corpus for instruction or training.

## Tests

New tests in `tests/test_corpus_validation.py` cover valid original provenance, duplicate documents and sentences, empty documents, repetition flags, checksum mismatch, malformed UTF-8, incomplete external-source provenance, and BPE round-trip behavior.

Commands run:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_corpus_validation -v
.\.venv\Scripts\python.exe data/validate_corpus.py --overwrite
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Results: **6 new validator tests passed**; corpus validation passed; **162 total tests passed, 0 failed**.

## Files created or updated in this pass

- `data/corpus/` — the ten topic folders and documents were already present and remain unchanged.
- `data/corpus/manifest.json` — updated provenance and checksums for the existing documents.
- `data/corpus/corpus_statistics.json` and `data/corpus/CORPUS_STATISTICS.md` — validation statistics.
- `data/validate_corpus.py` — read-only validator and report generator. Existing reports are protected unless `--overwrite` is explicitly supplied.
- `tests/test_corpus_validation.py` — validator tests.
- `phases/PHASE15_CORPUS_EXPANSION_REPORT.md` — this report.

## Limitations and next steps

This is a 4,089-word pilot collection with one document per topic, all from a single project-original content stream. It is not large enough to support meaningful GPT pretraining or a statistically useful holdout evaluation. Its balanced topic counts do not imply deep coverage of each subject.

Before preparing BPE training artifacts:

1. Review the passages for factual accuracy and age-appropriate clarity, then revise while preserving provenance and updating checksums.
2. Add multiple independent documents per topic. If external material is later considered, record the exact source, author/organization, license version, required attribution, access date, and restrictions for each document, and exclude items whose terms do not permit the intended use.
3. Deduplicate at document and sentence/near-duplicate level before splitting. Keep each source document wholly in one partition; where several documents come from one source, keep that source grouped to reduce leakage.
4. Build a seeded document-level train/validation/test split only after the corpus has enough independent documents per topic. Check counts and topic coverage in each partition, and reserve sources for evaluation rather than merely reserving overlapping windows.
5. After corpus review and approval, create new versioned BPE vocabulary/dataset artifacts with manifest and tokenizer fingerprints. Do not overwrite the existing vocabulary or `data/encoded_dataset_bpe.json`.

No model training or final training-artifact generation occurred in Phase 15.
