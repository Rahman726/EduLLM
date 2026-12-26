# EduLLM Phase 14 — BPE Pretraining Readiness Audit

## Decision

**No pretraining run was started.** The available corpus is too small and too narrow to support meaningful language pretraining or a credible generalization evaluation. The existing dataset and all checkpoint files were preserved.

## Project inspected

The audit covered the Phase 13 report, separate BPE GPT and trainer, BPE checkpoint code, BPE tokenizer and saved vocabulary, dataset builder and artifact, BPE model/training configurations, and BPE tests. The separate model has 37,164 trainable parameters, uses a 300-token vocabulary, a 32-dimensional embedding, two causal Transformer blocks, four heads, and block size 16. The configured future run is CPU-only.

## Dataset audit

The current encoded artifact is `data/encoded_dataset_bpe.json`, prepared from `data/educational_cleaned.txt`. Topic headings are metadata and are not fed as text. The corpus contains:

| Measure | Result |
|---|---:|
| Documents/source files | 1 |
| Prose sentences | 13 |
| Source characters including headings | 1,165 |
| Prose characters | 1,099 |
| Encoded BPE token IDs | 719 |
| Vocabulary size | 300 |
| Exact duplicate sentences | 0 |
| Train sentences / tokens | 12 / 654 |
| Validation sentences / tokens | 1 / 65 |
| Train windows (`block_size=16`) | 462 |
| Validation windows (`block_size=16`) | 49 |

The topic distribution is relatively even for this tiny sample:

| Topic | Sentences | Characters | Tokens |
|---|---:|---:|---:|
| Computer Science | 4 | 271 | 173 |
| Mathematics | 3 | 245 | 158 |
| General Science | 3 | 301 | 208 |
| English | 3 | 282 | 180 |
| Everyday knowledge | 0 | 0 | 0 |

Sentence lengths range from 53 to 127 characters and 35 to 88 BPE tokens. There are no exact duplicate sentences. The prose is short explanatory material with some repeated topic vocabulary and sentence patterns; it does not cover the breadth, depth, examples, or writing variation needed for a general educational model. No obvious spelling or formatting defect was found in the inspected text. The source is only one small file, and its artifact does not carry source-license metadata.

### Split and leakage

The seeded split is reproducible and assigns whole sentence segments, so no sentence or derived window is shared across training and validation. It assigns 12 sentences to training and only one General Science sentence (segment index 7) to validation. Other sentences from General Science remain in training, so validation is not topic-held-out. The 49 validation windows overlap heavily with each other because they are rolling windows from the same 65-token sentence. They are not 49 independent examples. Validation is therefore insufficient for estimating generalization or selecting a model.

### Suitability

This corpus is suitable only for verifying the mechanics of tokenization, batching, loss calculation, and checkpoint code. It is **not suitable for meaningful pretraining**. A run on it would mostly expose the model repeatedly to a few short sentences and risk memorization; a finite or lower loss would not establish useful language ability.

## Readiness checks

- Loaded vocabulary has 300 tokens; BPE GPT config derives `vocab_size=300` from it.
- Every dataset ID is within `[0, 299]`.
- All 13 stored sentences round-trip through the saved tokenizer exactly.
- The existing legacy dataset has no stored tokenizer fingerprint. To close that verification gap, the training engine now checks exact tokenizer re-encoding for every segment in addition to checking vocabulary size. Newly built artifacts include the tokenizer fingerprint; if present, the engine requires an exact match.
- Actual-corpus CPU smoke check: full training and validation loaders were evaluated using the untrained model; both losses were finite. One training batch also produced a finite loss and finite gradients. No optimizer step was taken and no model parameters were changed. These random-initialization losses are only a numerical check, not quality metrics.
- Phase 13 checkpoint code stores model and optimizer state, step, configs, metrics, and tokenizer fingerprint; it refuses overwrites. Existing tests cover checkpoint restoration and mismatch rejection. No BPE checkpoint currently exists under `checkpoints/bpe`, and `checkpoints/bpe_training_history.json` does not exist.
- Evaluation code iterates over every batch in each supplied loader and aggregates loss by target-token count. The readiness smoke check exercised both complete loaders.
- Model config: CPU, block size 16, embedding 32, 4 heads, 2 causal Transformer blocks, feed-forward expansion 2, dropout 0.1. Training config: batch size 8, 90/10 sentence split, seed 42, AdamW learning rate 0.0003, weight decay 0.01, gradient clipping 1.0, maximum 100 steps, evaluation every 10 steps, checkpoint interval 50.

## Code changes and tests

The legacy artifact was not rewritten. The Phase 13 training path was tightened so a same-size but incompatible tokenizer cannot silently reinterpret saved IDs. New BPE artifacts record a tokenizer fingerprint, and training validates it when present; old artifacts receive exact re-encoding validation for compatibility.

Full suite command:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result: **156 tests passed, 0 failed**. This includes BPE vocabulary/model compatibility, exact artifact-tokenizer checks, finite training-step gradients, complete-loader evaluation, and checkpoint restore/non-overwrite tests. The finite-gradient test uses a temporary model; it was not a corpus training run.

## Files changed

- `training/bpe_dataset.py` — tokenizer fingerprint helper and provenance in newly built artifacts; legacy artifacts remain readable.
- `training/bpe_checkpoint.py` — shares the fingerprint helper with dataset creation.
- `training/bpe_trainer.py` — validates fingerprint when available and verifies exact re-encoding of stored IDs before a run.
- `tests/test_bpe_training_dataset.py` — covers fingerprint metadata on newly built artifacts.
- `tests/test_bpe_gpt_training.py` — covers fingerprint mismatch and invalid saved IDs.
- `phases/PHASE14_PRETRAINING_REPORT.md` — this audit and decision.

No tokenizer vocabulary, dataset, model architecture/configuration, history, or checkpoint was changed. No training command was executed.

## Plan for a larger, legally usable corpus

1. **Set a measurable first collection target.** Build a balanced, deduplicated pilot of at least 100,000–500,000 clean tokens across Computer Science, Mathematics, General Science, English, and everyday knowledge. This is a data-engineering target for a pilot, not a guarantee of useful model quality; model capacity and compute will still limit results.
2. **Prefer material with clear reuse permission.** Commission or write original lessons, obtain written permission from authors/publishers, or select material with an explicit license that permits the intended copying and machine-learning use. Check each work’s license and source terms; do not assume that a page being publicly accessible makes it reusable. Creative Commons licenses impose different conditions, including attribution, share-alike, noncommercial, and no-derivatives restrictions; review the actual license before including or transforming a work ([Creative Commons license overview](https://creativecommons.org/cc-licenses/), [Creative Commons FAQ](https://creativecommons.org/faq/)).
3. **Keep provenance per document.** Add a manifest with source URL or author, title, retrieval date, exact license/version, attribution text, permitted modifications, checksum, topic, and exclusions. Keep license notices alongside the corpus and retain the original source where the license requires it.
4. **Curate without inflating counts.** Normalize formatting, remove boilerplate, deduplicate documents and near-duplicate passages, check spelling and sentence boundaries, and manually sample each topic. Store source counts, character/token counts, and removal decisions separately so reported statistics remain reproducible.
5. **Make evaluation useful.** Create a larger held-out set from distinct documents and preferably distinct sources. Keep it out of tokenizer fitting and training, check exact document/near-duplicate overlap, and report per-topic results. Do not rely on many overlapping windows from one sentence as independent validation evidence.
6. **Rebuild BPE artifacts only as new versioned files.** After approving the corpus and licenses, train a new BPE vocabulary on the permitted training portion only, encode the new corpus to a new artifact path, and verify the vocabulary fingerprint, all token ranges, exact round trips, split metadata, and corpus/license manifest before considering any run.

## Training status and next action

**Training status: not started.** No approval request for a small experiment is made because the corpus is not adequate for meaningful pretraining. The recommended next action is to assemble and license-audit the broader corpus, then create a document-level held-out set and fresh versioned BPE artifacts. Once that readiness audit passes, propose a clearly labeled pilot configuration and request approval before running it.
