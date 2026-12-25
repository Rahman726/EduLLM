# EduLLM

EduLLM is a small English educational language model project built from scratch with Python and PyTorch. The project is configured for CPU development on Windows and does not begin training during setup.

## Requirements

- Windows 11
- Python 3.11 (64-bit)
- Visual Studio Code with Python, Pylance, and Jupyter extensions

## Setup

Open this folder in VS Code. The workspace selects `.venv` as its Python interpreter. To install the CPU build of PyTorch in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

The project requirements file lists PyTorch; use the command above to choose the CPU wheel explicitly.

## Project layout

- `data/` — educational text data and data preparation assets
- `tokenizer/` — tokenizer implementation and artifacts
- `model/` — model implementation
- `training/` — training utilities (no training is run by setup)
- `checkpoints/` — saved model checkpoints
- `tests/` — project tests
- `config/` — configuration files

## Hardware note

The initial setup targets CPU execution and a 16 GB system. Keep experiments small and monitor memory use.

## Character tokenizer

`tokenizer/basic_tokenizer.py` contains a pure Python character-level tokenizer. Give it the text that should define its vocabulary. It sorts the distinct characters to create stable IDs; spaces and punctuation are characters too. `encode()` returns one ID per character, and `decode()` reconstructs text from IDs.

```python
from tokenizer.basic_tokenizer import CharacterTokenizer

tokenizer = CharacterTokenizer("hello")
token_ids = tokenizer.encode("hello")
print(token_ids)                  # [1, 0, 2, 2, 3]
print(tokenizer.decode(token_ids))  # hello
```

Text passed to `encode()` must use only characters already in the vocabulary. Unknown characters and invalid IDs raise `ValueError`; values of the wrong type raise `TypeError`. Empty text produces an empty vocabulary and can be encoded and decoded as an empty sequence.

Run the tokenizer tests from the project folder with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Educational dataset preparation

`data/educational.txt` contains original short lessons in Computer Science, Mathematics, General Science, and English. Prepare a cleaned copy and print its statistics from the project folder with:

```powershell
.\.venv\Scripts\python.exe data/prepare_dataset.py
```

The script writes `data/educational_cleaned.txt`. It normalizes Windows and Unix line endings, collapses whitespace within each line, removes blank lines, and keeps punctuation. Its statistics report the number of non-empty lines, characters, words, and distinct characters in the cleaned text. The reusable `clean_text()`, `dataset_statistics()`, and `prepare_dataset()` functions are in `data/prepare_dataset.py`.

Run all project tests, including dataset preparation tests, with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Phase 3: dataset encoding

After preparing the cleaned dataset, encode it from the project folder with:

```powershell
.\.venv\Scripts\python.exe data/encode_dataset.py
```

The script reads `data/educational_cleaned.txt`, builds a character vocabulary, encodes the text, and checks that decoding reproduces the input exactly. It saves space-separated token IDs to `data/encoded_dataset.txt` and the vocabulary plus character-to-ID mapping to `data/vocab.json`. It reports a clear error if the input is missing, invalid UTF-8, or empty. This step only prepares data; it does not train a model.

## Phase 4: training data pipeline

Phase 4 turns encoded character IDs into next-token examples. With `block_size = 3`, the input `[10, 20, 30]` has target `[20, 30, 40]`: each target is shifted one character forward, so the target at a position is the next token for the corresponding input context. `block_size` controls the number of token IDs in each input and target tensor.

The settings in `config/training_config.json` define the block size, batch size, 90/10 training and validation proportions, and reproducible random seed. The split assigns disjoint contiguous regions to training and validation, so their input and target windows share no source tokens. Very short data that cannot make separate regions at the configured block size is rejected with a clear error.

Run the CPU DataLoader demonstration from the project folder with:

```powershell
.venv\Scripts\python.exe training/test_dataloader.py
```

It prints training and validation batch shapes and sample tensors, then checks the one-token target shift. It does not create or train a neural network. Run the complete test suite with:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Phase 5: neural network foundation

Phase 5 adds a small CPU-friendly `EduModel`. It uses learnable token embeddings and position embeddings, then applies a feed-forward network independently at each sequence position. Layer normalization stabilizes those vectors, and a final linear layer returns one vocabulary-sized logit vector per input position.

```text
Token IDs (batch, sequence)
        |
Token Embedding + Learned Position Embedding
        |
Feed-Forward (Linear -> GELU -> Dropout -> Linear)
        |
Layer Normalization
        |
Output Linear -> Vocabulary Logits (batch, sequence, vocab)
```

Token embeddings represent character IDs as dense vectors. Position embeddings add a learned vector for each location up to `block_size`. The output logits are unnormalized scores for each vocabulary character. `next_token_loss()` flattens the batch and sequence dimensions and applies cross-entropy against the shifted target IDs from Phase 4.

The small defaults are in `config/model_config.json` and validate that `vocab_size` matches `data/vocab.json`. There are no attention or Transformer blocks in this phase. The checkpoint helpers save a state dict and its configuration; saving refuses to replace an existing file unless `overwrite=True` is passed explicitly.

Run a synthetic CPU forward pass and loss check without training:

```powershell
.venv\Scripts\python.exe model/test_model.py
```

Run the full Phase 1–5 test suite:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Phase 6: causal self-attention

Self-attention lets each sequence position combine information from earlier positions. The model makes three learned projections of each embedding:

- **Query (Q):** what the current position is looking for.
- **Key (K):** what information each position offers for matching.
- **Value (V):** the information combined when a key is relevant.

Scaled dot-product attention is:

```text
Attention(Q, K, V) = softmax(Q Kᵀ / √dₖ) V
```

The query-key dot products measure relevance. Dividing by `√dₖ`, the square root of the key width, keeps scores from growing too large as that width increases, which helps softmax remain numerically stable. A causal mask sets future-position scores to negative infinity before softmax, so their probabilities become zero.

EduLLM's multi-head attention divides the embedding into several smaller views. Each head learns different Q, K, and V projections; their outputs are joined and projected back to the embedding width. A residual connection adds the attention result to its input, while dropout regularizes that update and layer normalization rescales each position's features. Together, causal attention and the residual path let a position use its own representation and earlier context.

```text
Token IDs -> Token + Position Embeddings
          -> Causal Multi-Head Self-Attention
          -> Residual Add + Layer Norm
          -> Feed-Forward Network -> Vocabulary Logits
```

This is an attention foundation, not a complete Transformer block: EduLLM does not yet stack blocks or use a second feed-forward residual sublayer. Configuration values (`num_heads`, `attention_dropout`, `use_causal_mask`, and `attention_bias`) are in `config/model_config.json`. Existing Phase 5 configs remain loadable with safe attention defaults; the current config uses four heads and enables causal masking.

Inspect the causal mask and one small attention matrix with:

```powershell
.venv\Scripts\python.exe model/inspect_attention.py
```

Run the full Phase 1–6 suite and the existing model demo with:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe model/test_model.py
```

## Phase 7: stacked Transformer architecture

Phase 7 completes the model's core block structure. The token and learned position embeddings feed multiple pre-LayerNorm Transformer blocks. Each block normalizes its input before causal multi-head attention, adds the attention update through a residual path, then repeats pre-normalization, feed-forward processing, and residual addition. A final LayerNorm and language-model head produce logits.

```text
Token IDs (batch, sequence)
  -> Token + Position Embeddings
  -> Transformer Block 1
       [Pre-LayerNorm -> Causal Multi-Head Attention -> Residual Add]
       [Pre-LayerNorm -> Feed-Forward -> Residual Add]
  -> ... configurable additional blocks ...
  -> Final LayerNorm -> Language Model Head
  -> Logits (batch, sequence, vocabulary)
```

`config/model_config.json` sets `num_transformer_blocks`, `embedding_dim`, `num_heads`, `feed_forward_expansion_factor`, dropout values, and `max_sequence_length`. The maximum sequence length must match `block_size`, which keeps positional embeddings and the training data pipeline in sync. The default model stays small enough for CPU-only execution. Checkpoint helpers save and restore the full configured architecture.

The existing Phase 6 attention inspection remains available:

```powershell
.venv\Scripts\python.exe model/inspect_attention.py
```

Run the model demonstration and complete test suite with:

```powershell
.venv\Scripts\python.exe model/test_model.py
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

These commands verify forward and test-time architecture behavior without training. The model remains a small educational project and is not a capable chatbot.

## Phase 8: small CPU training run

`config/training_config.json` controls the batch size, learning rate, maximum steps, evaluation cadence, evaluation batches, weight decay, gradient clipping, seed, checkpoint cadence, and CPU device. The training script uses the existing disjoint training/validation split, AdamW, next-character cross-entropy, finite-gradient checks, and gradient clipping. Validation runs in evaluation mode under `torch.no_grad()` and does not update weights.

Run the configured short experiment with:

```powershell
.venv\Scripts\python.exe training/train.py
```

It prints step, training loss, validation loss, learning rate, and elapsed time. Structured run history is appended to `checkpoints/training_history.json`. Checkpoints use distinct step-numbered filenames and include model and optimizer state, step, configuration, and metrics. The script refuses to replace an existing checkpoint.

To resume from a checkpoint, increase the maximum step target beyond the saved step and use a new step target that does not collide with an existing checkpoint filename. For example, after the default run:

```powershell
.venv\Scripts\python.exe training/train.py --resume checkpoints/edullm_step_000012.pt --max-steps 18
```

Run the full test suite with:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The default experiment is intentionally short and CPU-friendly. A finite run or falling loss does not establish useful language ability; EduLLM remains a small educational model and is not a capable chatbot.

## Phase 9: text generation and inference

`model/inference.py` loads the latest compatible, nonzero-step training checkpoint with its saved architecture and the existing `data/vocab.json`. It sets the model to evaluation mode and keeps inference on CPU. If there is no compatible trained checkpoint, inference reports an error instead of creating random weights.

`model/generation.py` encodes a prompt, repeatedly reads the last-position logits, selects one token, and appends it until `max_new_tokens` is reached. If a prompt is longer than the model's context window, the full prompt remains in the returned text while only its newest context-sized suffix is sent to the model at each step.

Three decoding strategies are available:

- **Greedy:** choose the highest-scoring next character.
- **Temperature:** sample from the full vocabulary after dividing logits by the configured temperature.
- **Top-k:** sample only from the configured number of highest-scoring characters, with temperature applied.

The defaults are in `config/generation_config.json`. Run the interactive CPU terminal demo with:

```powershell
.venv\Scripts\python.exe generate.py
```

Enter a prompt and choose `g` for greedy, `t` for temperature sampling, or `k` for top-k sampling. Enter `quit` or `exit` to leave. Prompts must use only characters in the current 42-character vocabulary; unsupported characters produce a clear error. The generated text is experimental and may be malformed or incorrect.

Run the full suite, including generation and checkpoint-loading tests, with:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Extended tokenizer vocabulary

The default `CharacterTokenizer(text)` remains corpus-derived for backward compatibility. To prepare a separate vocabulary with uppercase A–Z, lowercase a–z, digits 0–9, common punctuation (`.,?!:;'"-()`), spaces, and newlines, run:

```powershell
.venv\Scripts\python.exe data/encode_dataset.py --extended-english-vocabulary
```

This writes `data/vocab_extended.json` and `data/encoded_dataset_extended.txt` without replacing the Phase 3 vocabulary or encoded file. The existing corpus-derived IDs remain the first 42 IDs, and the additional characters are appended in a fixed order. The expanded vocabulary has 75 characters.

The Phase 8 checkpoints still have `vocab_size = 42`, so they cannot safely load the 75-character vocabulary: their embedding and output layers have no parameters for the additional IDs. Keep using `data/vocab.json` with those checkpoints. To generate with the expanded vocabulary, a future training run must use a matching model configuration and checkpoint, with training examples that actually contain the added characters. The tokenizer expansion command does not start training.

### Expanded-vocabulary training preflight

`data/encoded_dataset_extended.txt` was generated from the original cleaned corpus. Although its vocabulary has 75 entries, only IDs 0–41 occur in that text. The model would therefore have no training examples for the added character IDs. A separate copy was prepared in `data/educational_training_ready_cleaned.txt` with a short original character-practice passage. It encodes to 1,306 IDs and uses all 75 vocabulary IDs. Its vocabulary is loaded in the exact existing order from `data/vocab_extended.json`, so the prior token IDs remain stable.

The matching files are `data/encoded_dataset_training_ready.txt` and `data/vocab_training_ready.json`. Separate settings are in `config/model_config_extended.json` and `config/training_config_extended.json`. The model keeps the current architecture (32-dimensional embeddings, 4 heads, 2 blocks, context 16) and changes only `vocab_size` to 75. The training proposal uses batch size 8, a 90/10 split, seed 42, 100 update steps, evaluation every 10 steps, and CPU execution. With about 1,306 tokens, this is a short smoke-scale experiment rather than meaningful language-model training.

The training CLI accepts separate paths for inputs and outputs. This command is prepared for a future run and was not run during this preflight. It keeps new checkpoints in their own directory and writes a separate history file:

```powershell
.\.venv\Scripts\python.exe training/train.py `
  --training-config config/training_config_extended.json `
  --model-config config/model_config_extended.json `
  --encoded-dataset data/encoded_dataset_training_ready.txt `
  --vocab-file data/vocab_training_ready.json `
  --checkpoint-dir checkpoints/expanded_vocabulary `
  --history-path checkpoints/training_history_expanded.json
```

Existing checkpoints in `checkpoints/` remain associated with the 42-character model. Checkpoint creation refuses to replace an existing file. The command still needs your approval before use.

## Local HTML testing interface

The browser interface is a small local wrapper around the same `load_trained_model()` and `generate_text()` functions used by `generate.py`. It uses Python's standard-library HTTP server, loads the compatible checkpoint once at startup, and binds only to `127.0.0.1`. Browser requests stay on that local server; no cloud AI service is involved. The terminal CLI remains available.

Launch it from the project folder with:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open the printed local address, enter a prompt, choose Greedy, Temperature, or Top-k, then select **Generate**. The page shows the checkpoint filename, training step, vocabulary size, and CPU device. **Clear input** and **Clear output** reset the corresponding fields. Errors such as empty prompts, unsupported characters, and invalid decoding settings appear in the page. The browser interface uses `checkpoints/expanded_vocabulary/edullm_step_000100.pt` together with `data/vocab_training_ready.json` and `config/model_config_extended.json`; startup validates that the checkpoint, vocabulary, and embedding/output dimensions agree. The terminal CLI remains unchanged and continues using its existing default configuration.

The server is intended for local testing only and refuses non-local bind addresses. It does not train the model or alter model files or checkpoints.

