# EduLLM Phase 8 Report — Model Training

## Implementation summary

Added validated training settings, an AdamW training loop, no-gradient loss evaluation, gradient finite checks and clipping, resumable training checkpoints, and append-only structured run history. Training continues to use the existing character IDs, 16-token blocks, and disjoint Phase 4 training/validation regions. No tokenizer, dataset, or Transformer architecture changes were needed.

## Training configuration

The checked-in CPU configuration used:

| Setting | Value |
| --- | ---: |
| Batch size | 8 |
| Learning rate | 0.0003 |
| Maximum steps | 12 |
| Evaluation interval | Every 4 steps |
| Evaluation batches | Up to 2 per split |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |
| Random seed | 42 |
| Checkpoint interval | Every 6 steps |
| Device | CPU |

The model has two Transformer blocks, 4 attention heads, block size 16, vocabulary size 42, and **20,394 trainable parameters**.

## Actual CPU experiment

- Steps completed: **12**.
- Initial evaluated training loss: **3.972981**.
- Final evaluated training loss: **3.513823**.
- Final evaluated validation loss: **3.562617**.
- Last individual step's loss: `3.625486`.
- Parameters changed: **yes** (`run_training` also checks this and would fail if none changed).
- Losses and gradients: finite checks passed throughout the run.
- Device: CPU, with PyTorch `2.5.1+cpu`; CUDA was unavailable and not used.
- Runtime recorded inside the training loop: about **0.22 seconds** for this tiny run. This is an observation, not a benchmark.

Evaluation reports a mean over up to two training batches and the available validation batches. In this dataset split the validation loader has one batch. Validation uses `model.eval()` and `torch.no_grad()`; tests confirm it leaves model parameters unchanged.

## Checkpoints and history

The run created:

- `checkpoints/edullm_step_000006.pt`
- `checkpoints/edullm_step_000012.pt`
- `checkpoints/training_history.json`

Each training checkpoint contains model state, AdamW state, global step, model and training configs, and metrics. Saving uses a unique step filename and fails if that path already exists. A two-run test confirmed resume restores the model/optimizer and continues from the recorded step; a separate full-model checkpoint test verified save/load output equality.

## Tests

The complete suite passed: **89 tests passed, 0 failed**. New coverage includes config validation, optimizer updates, finite loss/gradients, validation immutability, checkpoint contents, no-overwrite behavior, and resume. Existing Phase 1–7 tests also passed.

## Files created

- `training/config.py`
- `training/checkpoint.py`
- `training/train.py`
- `tests/test_training.py`
- `PHASE8_REPORT.md`

## Files modified

- `config/training_config.json` — added CPU training, evaluation, clipping, and checkpoint settings.
- `README.md` — documented the short experiment, checkpoint behavior, resume command, and test command.

## Known limitations

This was a deliberately short 12-step run on a very small dataset. Its losses are useful as a pipeline check, not as evidence of language quality. Evaluation covers only a small number of batches, and no broader hyperparameter or speed benchmark was performed. EduLLM remains a small educational model, not a capable chatbot.

**No Phase 9 work was started.**
