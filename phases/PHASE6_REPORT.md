# EduLLM Phase 6 Report — Self-Attention Mechanism

## Implementation summary

Added scaled dot-product attention, reusable single-head self-attention, batched multi-head attention, dynamic causal masks, residual/dropout/layer-normalization components, and attention configuration validation. `EduModel` now applies causal multi-head attention after token and position embeddings, adds the result through a residual connection and normalization, then continues through its existing feed-forward and vocabulary projection path. It is not a complete or stacked Transformer block.

## Attention architecture

For each input embedding, learned projections produce:

- **Q (query):** the information a position seeks.
- **K (key):** the information positions offer for matching.
- **V (value):** the content combined according to those matches.

The attention operation is:

```text
Attention(Q, K, V) = softmax(Q Kᵀ / √dₖ) V
```

Scaling by the square root of the key dimension controls score magnitude as dimensions grow. The causal mask is a lower-triangular boolean matrix applied before softmax; every future position receives exactly zero probability. Multi-head attention uses four heads in the project config, computes their attention in batched tensor operations, joins their outputs, and projects back to embedding width 32.

The model config uses vocabulary size 42, block size 16, four heads, attention dropout 0.1, causal masking enabled, and projection bias enabled. Existing Phase 5 config objects without attention keys remain valid through defaults.

## Verification

- Full Phase 1–6 suite: **76 tests passed, 0 failed**.
- Attention inspector input and output shapes: `(1, 4, 8)`.
- Attention weights shape: `(1, 2, 4, 4)`.
- Displayed head 0 attention matrix:

  ```text
  1.000 0.000 0.000 0.000
  0.432 0.568 0.000 0.000
  0.300 0.368 0.332 0.000
  0.248 0.279 0.237 0.236
  ```

- Inspector confirmed row sums of one, zero future probabilities, and finite outputs.
- Gradient tests confirmed propagation to inputs and learned attention projections.
- Existing model demo ran on CPU with input `(2, 16)`, logits `(2, 16, 42)`, finite loss `3.982791`, and 11,786 trainable parameters.
- No GPU acceleration was used or claimed. This small CPU test passed; no formal performance benchmark was run.

## Files created

- `model/attention.py`
- `model/transformer_components.py`
- `model/inspect_attention.py`
- `tests/test_attention.py`
- `tests/test_multihead_attention.py`
- `tests/test_transformer_components.py`
- `PHASE6_REPORT.md`

## Files modified

- `model/edu_model.py` — integrated causal multi-head attention and residual normalization.
- `model/utils.py` — added attention settings, defaults, and validation.
- `config/model_config.json` — configured four causal attention heads.
- `README.md` — documented attention concepts, architecture, and verification commands.
- `tests/test_model_utils.py` — covered new config defaults and validation.
- `tests/test_checkpoint.py` — adjusted config assertions for normalized attention defaults.
- `tests/test_attention.py` and `tests/test_edu_model.py` — added output-width and integrated causal leakage checks.

## Known limitations

This phase adds only one attention layer and the existing position-wise feed-forward path. There is no stacked Transformer block, training loop, or learned quality evaluation. The small dataset and model are educational foundations only. The demo uses synthetic input and target IDs.

**No model training was started. Phase 7 was not started.**
