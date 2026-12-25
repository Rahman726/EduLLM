# EduLLM Phase 5 Report — Neural Network Foundation

## Implementation summary

Phase 5 adds the first small PyTorch model foundation. The model accepts batches of character token IDs and returns vocabulary logits at each sequence position. Token and positional embeddings are learnable. A feed-forward network applies Linear, GELU, Dropout, and Linear layers independently at each position, followed by layer normalization and a final vocabulary projection. Cross-entropy loss consumes the Phase 4 shifted target tensors.

```text
Token IDs -> Token + Position Embeddings -> Feed-Forward
          -> Layer Normalization -> Vocabulary Logits
```

There is no attention, Transformer, or training loop in this phase.

## Configuration and checkpoint support

`config/model_config.json` uses vocabulary size 42, embedding dimension 32, block size 16, hidden dimension 64, dropout 0.1, model type `feed_forward`, and device `cpu`. Validation checks types, dimensions, supported model type and device, dropout range, and tokenizer vocabulary size.

Checkpoint utilities save the state dict together with the validated config. Saving to an existing path raises `FileExistsError` unless `overwrite=True` is explicitly supplied. Loading uses PyTorch's `weights_only=True` safe mode, checks expected architecture fields, and restores strictly.

## Verification results

- Full suite: **58 tests passed, 0 failed** using Python 3.11.9 and PyTorch 2.5.1+cpu.
- Model demo device: CPU.
- Input shape: `(2, 16)`.
- Output logits shape: `(2, 16, 42)`.
- Synthetic target shape: `(2, 16)`.
- Sample cross-entropy loss: `4.012860` (finite; model is untrained).
- Trainable parameter count: **7,498**.
- All logits and loss were finite.
- Checkpoint save/load round trip preserved model outputs; overwrite refusal and incompatible configuration handling passed tests.
- CPU observation: the small synthetic forward pass completed successfully on CPU. No formal latency benchmark was performed.

## Files created

- `config/model_config.json`
- `model/embeddings.py`
- `model/feed_forward.py`
- `model/edu_model.py`
- `model/utils.py`
- `model/checkpoint.py`
- `model/test_model.py`
- `tests/test_embeddings.py`
- `tests/test_feed_forward.py`
- `tests/test_edu_model.py`
- `tests/test_model_utils.py`
- `tests/test_checkpoint.py`
- `PHASE5_REPORT.md`

## File modified

- `README.md` — added the model architecture, loss, checkpoint, demo, and test instructions.

## Known limitations

This is an untrained model foundation, not a useful language model yet. Since there is no attention or other cross-position operation, each output position is computed from that position's token and position vectors independently. The current educational dataset is also very small. A formal performance benchmark was not run.

**No model training was started. Phase 6 was not started.**
