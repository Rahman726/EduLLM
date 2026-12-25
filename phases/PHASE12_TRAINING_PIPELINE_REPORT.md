# EduLLM Phase 12 — BPE Training Pipeline Preparation

## Summary

Prepared a separate BPE data pipeline around the saved 300-token byte-level vocabulary. It encodes the existing educational prose as sentence segments, validates and saves a new dataset artifact, creates shifted next-token windows, splits at whole-sentence boundaries, and provides CPU DataLoaders. The character-level data and training pipeline remain separate.

No project training run was started. The full existing test suite includes isolated training-step/resume unit tests using temporary toy models and temporary files; those did not use this BPE dataset or write project checkpoints. Existing datasets, tokenizers, vocabulary files, architecture, and checkpoints were not modified. The only new data file is `data/encoded_dataset_bpe.json`.

## Files created

- `training/bpe_dataset.py` — BPE sentence parsing, artifact construction/loading, validation, next-token Dataset, sentence-level splitting, config validation, and DataLoader helpers.
- `training/prepare_bpe_dataset.py` — CLI to build the artifact and demonstrate batches without training.
- `config/bpe_training_config.json` — separate block size, batch size, split, and seed.
- `data/encoded_dataset_bpe.json` — the new segmented BPE token artifact.
- `tests/test_bpe_training_dataset.py` — tests for preparation, validation, sequences, splitting, and DataLoader behavior.
- `PHASE12_TRAINING_PIPELINE_REPORT.md` — this report.

The saved vocabulary `tokenizer/experiments/educational_bpe_vocab.json` and BPE implementation were inspected and loaded but not changed.

## Data preparation and statistics

The pipeline reads `data/educational_cleaned.txt` and loads the 300-entry BPE vocabulary from `tokenizer/experiments/educational_bpe_vocab.json`. It recognizes the four topic headings as metadata and encodes the 13 prose sentences independently. Topic headings and structural separators account for 66 source characters that are intentionally not fed as tokens; they are accounted for in the artifact statistics. No prose sentence is truncated or dropped.

| Measure | Result |
|---|---:|
| Source characters including headings | 1,165 |
| Prose sentences encoded | 13 |
| Prose characters encoded | 1,099 |
| BPE vocabulary size | 300 |
| Encoded IDs | 719 |
| Tokens per sentence | 35–88; average 55.31 |
| Exact sentence reconstruction | Yes |

Topic token counts in the encoded artifact are Computer Science 173, Mathematics 158, General Science 208, and English 180.

The artifact records format/version, source and vocabulary paths, vocabulary size, per-sentence topic and IDs, character count, aggregate token statistics, and topic distribution. `load_bpe_dataset()` validates structure, IDs, sentence metadata, and counts. Output creation uses exclusive mode and refuses to overwrite an existing file.

## Next-token Dataset and split

`BpeNextTokenDataset` emits CPU `torch.long` tensors of shape `(block_size,)`. For a segment such as `[10, 20, 30, 40, 50]` and `block_size=3`, the first item is:

- Input: `[10, 20, 30]`
- Target: `[20, 30, 40]`

Windows stay inside their sentence segment. Short segments and invalid IDs raise errors instead of being silently truncated or discarded.

The separate config is `config/bpe_training_config.json`:

- `block_size`: 16
- `batch_size`: 8
- `train_split`: 0.9
- `random_seed`: 42

Since the corpus contains only 13 sentences, the seeded split assigns 12 complete sentences to training and 1 to validation (about 92.3% / 7.7% by sentence count; exact 90/10 is not possible at this granularity). This produces 462 training windows and 49 validation windows. DataLoaders produce 58 training batches and 7 validation batches. No sentence is split across sets and no input/target window can cross a sentence boundary.

The validation set is only one sentence from this tiny corpus. It is safe from direct sentence/window overlap but is not a meaningful estimate of generalization.

## Run data preparation

From the project root:

```powershell
.\.venv\Scripts\python.exe training/prepare_bpe_dataset.py
```

This writes `data/encoded_dataset_bpe.json`, prints dataset statistics and split details, and shows one input/target batch shape. It does not train a model. The script refuses to overwrite an existing output; use a new output path or deliberately move an experiment artifact before preparing a replacement.

## Tests

The full test suite was run with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result: **144 tests passed, 0 failed**. This includes 11 BPE tokenizer tests and 11 BPE training-pipeline tests. Hash checks confirmed existing data, model, tokenizer, config, interface, and checkpoint files did not change during the test run.

## Limitations and compatibility

- The corpus is tiny: only 13 prose sentences. The pipeline can produce valid batches but cannot make the dataset sufficient for meaningful language learning.
- Sentence-level splitting is leakage-safe at the sequence-window level, but one validation sentence is too little for a dependable validation metric. A larger corpus should be split by source documents or paragraphs with enough independent validation examples.
- The BPE vocabulary has 300 token IDs. The existing character checkpoint has 75-row token embeddings and output projection, so it is incompatible with BPE IDs. A matching 300-token model configuration and new weights would be required in a later approved training phase.
- Existing `training/train.py` expects a flat text file of IDs and uses the character pipeline’s contiguous-region split. This prepared JSON artifact carries sentence segments and must be consumed by a BPE-aware runner to preserve the split guarantees.
- This is data-pipeline preparation, not a project Transformer training run or pretrained GPT construction. Existing training-step unit tests run only their temporary test fixtures.

## Future training command — not run

The separate BPE-aware training entry point has not been implemented in this phase. Once a later phase adds `training/train_bpe.py`, the intended command is:

```powershell
.\.venv\Scripts\python.exe training/train_bpe.py `
  --dataset data/encoded_dataset_bpe.json `
  --tokenizer tokenizer/experiments/educational_bpe_vocab.json `
  --config config/bpe_training_config.json `
  --checkpoint-dir checkpoints/bpe
```

This command is documented for the future runner and is not executable yet. It was not run.
