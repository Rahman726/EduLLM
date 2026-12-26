# EduLLM Phase 13 — BPE GPT Training Engine

## Summary

Implemented a BPE-specific decoder-only GPT model and CPU training engine. The new code is separate from the existing character-level `EduModel` and `training/train.py`. It reuses the existing causal `TransformerBlock` implementation while deriving model vocabulary dimensions from the loaded BPE tokenizer.

**No project training run was started.** Model tests include isolated single-step updates with temporary models and synthetic batches to verify gradients and optimizer behavior. Existing training/checkpoint tests also use temporary fixtures. No test used the BPE corpus to run the training engine.

## BPE GPT architecture

New model module: `model/bpe_gpt.py`.

- BPE vocabulary size: 300, read from `tokenizer/experiments/educational_bpe_vocab.json` at construction time.
- Token embedding: 300 × 32.
- Learned positional embedding: 16 × 32.
- Two existing pre-LayerNorm causal Transformer blocks.
- Four attention heads; each block uses causal self-attention and a feed-forward network with expansion factor 2 (hidden width 64).
- Final LayerNorm and linear projection to 300 BPE-token logits.
- CPU-only by default and for this engine.

For an input of shape `(batch, sequence)`, output logits have shape `(batch, sequence, 300)`. The model has **37,164 trainable parameters**. Config validation derives `vocab_size` from the loaded tokenizer and checks any configured value, sequence dimensions, architecture settings, and CPU device.

The original `EduModel` and architecture files were not changed. The BPE model imports and uses the existing block component rather than copying or changing it.

## Training engine

New code in `training/bpe_trainer.py` and `training/bpe_checkpoint.py` provides:

- Cross-entropy over next-token logits and targets.
- One-step training with AdamW, gradient clipping, and finite loss/gradient checks.
- Full training and validation DataLoader evaluation in `eval()` and `no_grad()`; validation does not update weights.
- Configurable step limit, learning rate, weight decay, block size, batch size, evaluation interval, checkpoint interval, split, and seed.
- Sentence-segment split reuse from the Phase 12 BPE pipeline, so windows never cross a sentence boundary.
- Separate run history with step, full training/validation loss, step loss, gradient norm, learning rate, elapsed time, split metadata, and parameter count.
- Checkpoints containing model and optimizer state, step, config, metrics, and a fingerprint of the exact BPE tokens and merge ordering.
- Resume validation for tokenizer fingerprint, model config, and compatible training settings.
- Atomic, non-overwriting checkpoint creation under the separate BPE output directory.

`training/train_bpe.py` is the dedicated CLI. Its `--help` was inspected; the training command itself was not executed.

## Separate configuration

Added `config/bpe_model_config.json`. It keeps the small CPU architecture above and does not hard-code a vocabulary size; `BpeGPT` reads that from the loaded tokenizer.

Extended `config/bpe_training_config.json` with the BPE engine settings:

| Setting | Value |
|---|---:|
| Block size | 16 |
| Batch size | 8 |
| Train split | 0.9 by sentence count, subject to whole-sentence rounding |
| Maximum steps | 100 |
| Learning rate | 0.0003 |
| Optimizer | AdamW |
| Weight decay | 0.01 |
| Gradient clip | 1.0 |
| Evaluation interval | 10 steps |
| Checkpoint interval | 50 steps |
| Device | CPU |

The configured 100-step limit is for a future explicit run. It was not started in this phase.

## Tests

Added `tests/test_bpe_gpt_training.py` for tokenizer-derived vocabulary and dimensions, logits shape, parameter count, invalid configuration/token IDs, finite next-token loss, a temporary training step and finite gradients, validation without parameter updates, checkpoint restoration, non-overwrite behavior, tokenizer-fingerprint mismatch, and history append behavior.

The full suite was run with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result: **155 tests passed, 0 failed**. Existing data, tokenizer, model, interface, config, and checkpoint artifacts were hash-checked and unchanged during the run.

## Limitations

- The training corpus still has only 13 prose sentences, with one validation sentence. Its validation metric would not support a strong claim about generalization.
- The new BPE checkpoint format and model are separate from the existing 75-character checkpoint and HTML interface. The existing checkpoint cannot be loaded as BPE model weights.
- Resume restores model and optimizer state and checks step/config/tokenizer compatibility. It does not save exact DataLoader shuffle/RNG state, so a resumed run is not guaranteed to reproduce the same batch order bit-for-bit.
- This is a small from-scratch model with no pretrained weights. Implementing the engine does not establish useful language-generation quality.

## Files created

- `model/bpe_gpt.py`
- `training/bpe_checkpoint.py`
- `training/bpe_trainer.py`
- `training/train_bpe.py`
- `config/bpe_model_config.json`
- `tests/test_bpe_gpt_training.py`
- `phases/PHASE13_TRAINING_ENGINE_REPORT.md`

## Existing BPE files updated

- `config/bpe_training_config.json` — added separate future-run training settings.
- `training/bpe_dataset.py` — added finite numeric validation for engine settings.

## Exact future training command — not executed

```powershell
.\.venv\Scripts\python.exe training/train_bpe.py `
  --dataset data/encoded_dataset_bpe.json `
  --tokenizer tokenizer/experiments/educational_bpe_vocab.json `
  --model-config config/bpe_model_config.json `
  --training-config config/bpe_training_config.json `
  --checkpoint-dir checkpoints/bpe `
  --history-path checkpoints/bpe_training_history.json
```

The BPE checkpoint directory and history path are separate from existing checkpoints and history. Running the command above would start the configured training experiment; it was intentionally not run.
