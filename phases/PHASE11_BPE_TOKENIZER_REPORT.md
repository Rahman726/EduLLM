a# EduLLM Phase 11 — BPE Tokenizer Report

## Summary

Added a separate, from-scratch byte-level Byte Pair Encoding tokenizer. It does not replace or modify the existing `CharacterTokenizer`. The BPE tokenizer trains merges from supplied text, encodes unseen Unicode text using a complete 256-byte base vocabulary, decodes exactly, and saves/loads its vocabulary and merge rules as JSON.

The isolated experiment trained only the tokenizer on `data/educational_cleaned.txt`. No Transformer training occurred. Existing datasets, character tokenizer, vocabularies, model files, configuration, HTML interface, and checkpoints were preserved.

## Implementation

New module: `tokenizer/bpe_tokenizer.py`.

### Starting representation

The tokenizer encodes Python text as UTF-8 and begins with 256 tokens, one for each possible byte value. This is a byte representation rather than a Unicode code-point representation. Unicode characters such as `é` or `🌍` are represented by their multiple UTF-8 bytes. Since every byte exists in the base vocabulary, unseen valid Unicode text does not need an unknown-token ID or silent replacement.

Python strings containing unpaired surrogate code points cannot be encoded as valid UTF-8 and receive a clear `ValueError`.

### Training merges

1. Convert the training text to UTF-8 bytes and represent each byte by its base token ID.
2. Count adjacent token-ID pairs over the full byte stream.
3. Select the most frequent pair meeting `min_pair_frequency`.
4. Resolve equal-frequency choices deterministically by the byte content of the left and right tokens.
5. Append a new token containing the concatenated bytes, record `(left_id, right_id, new_id)`, and replace non-overlapping occurrences in the training sequence.
6. Stop at `vocab_size` or when no eligible pair remains.

The implementation deliberately has no pre-tokenizer, so learned pairs can include spaces or cross word boundaries when those pairs are frequent. That is simple and reversible, but differs from GPT tokenizers that combine BPE with a dedicated text pre-tokenization scheme.

### Encoding, decoding, and saved state

- `BPETokenizer.train(text, vocab_size=300, min_pair_frequency=2)` learns a vocabulary; `vocab_size` must be at least 256 and the minimum frequency must be a positive integer.
- `encode(text)` converts to base bytes and applies learned merge rules in their saved order.
- `decode(ids)` concatenates each token’s bytes, then decodes the complete byte stream as UTF-8.
- `tokens`, `merge_rules`, and `token_to_id` expose the learned vocabulary and mapping.
- `save(path)` stores token byte strings as hex, the token-to-ID map, configuration, format version, and merge rules. It refuses to overwrite an existing path unless the caller explicitly passes `overwrite=True`.
- `load(path)` validates the format, byte base, token map, vocabulary count, and every merge’s token references and byte composition.

## Isolated dataset experiment

Added `tokenizer/experiments/run_bpe_experiment.py`. It reads the existing cleaned four-topic dataset and writes only new artifacts under `tokenizer/experiments/`:

- `educational_bpe_vocab.json`
- `educational_bpe_summary.json`

Experiment settings and results:

| Setting or result | Value |
|---|---:|
| Input | `data/educational_cleaned.txt` |
| Input UTF-8 bytes | 1,165 |
| Requested vocabulary size | 300 |
| Minimum pair frequency | 2 |
| Learned merge rules | 44 |
| Learned vocabulary size | 300 |
| Encoded IDs for the experiment corpus | 754 |
| Token-count reduction from base bytes | 35.28% |
| Decode reconstruction | Exact |

Run the tokenizer-only experiment from the project root with:

```powershell
.\.venv\Scripts\python.exe tokenizer/experiments/run_bpe_experiment.py
```

It refuses to overwrite its output files if run again. Remove or rename those experiment outputs manually before intentionally creating another run; no dataset artifact is rewritten.

## Examples

```python
from tokenizer.bpe_tokenizer import BPETokenizer

tokenizer = BPETokenizer.train(
    "banana banana bandana",
    vocab_size=280,
    min_pair_frequency=2,
)

text = "banana! 🌍"
token_ids = tokenizer.encode(text)
reconstructed = tokenizer.decode(token_ids)
assert reconstructed == text

tokenizer.save("my_bpe_vocab.json")
loaded = BPETokenizer.load("my_bpe_vocab.json")
assert loaded.decode(loaded.encode(text)) == text
```

The exact token IDs depend on the training text and settings. Repeated pairs become larger tokens, while unseen bytes remain representable by the initial byte tokens.

## Tests

Added `tests/test_bpe_tokenizer.py` with 11 tests for basic and repeated merges, pair-frequency stopping, mapping consistency, save/load and overwrite safety, malformed saved mappings, unseen input, Unicode, empty input, invalid settings/IDs, and invalid UTF-8 surrogates.

The complete project suite was run with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result: **133 tests passed, 0 failed**. SHA-256 checks during the run confirmed existing data, models, training files, checkpoints, interface, and character-tokenizer/config files remained unchanged.

## Compatibility and limitations

- The existing 75-token Transformer checkpoint is **not compatible** with this BPE vocabulary. Its token embedding and output projection have 75 rows, while the experiment vocabulary has 300 entries and a different token-to-ID meaning. Using BPE with the current model would require a matching model vocabulary configuration and newly trained model weights. This phase did neither.
- This BPE tokenizer is trained only on the small EduLLM dataset. It is not pretrained and does not make EduLLM a genuine pretrained GPT model.
- The byte fallback handles unseen valid UTF-8 without an unknown token, but does not guarantee that the model has learned useful continuations for those bytes.
- The experiment corpus is tiny, so its merge vocabulary is only a demonstration of the algorithm and token-count effect. Its merges are not a general-purpose English vocabulary.
- There are no special tokens, text pre-tokenization, normalization rules, or word-boundary constraints.

## Files created

- `tokenizer/bpe_tokenizer.py`
- `tokenizer/experiments/run_bpe_experiment.py`
- `tokenizer/experiments/educational_bpe_vocab.json`
- `tokenizer/experiments/educational_bpe_summary.json`
- `tests/test_bpe_tokenizer.py`
- `PHASE11_BPE_TOKENIZER_REPORT.md`
