# EduLLM Root Cause Analysis: Step-110 Generation Failure

## Scope and conclusion

This investigation reproduced the reported behavior using `checkpoints/resume_20261229/edullm_step_000110.pt`. It did not edit the checkpoint, datasets, model, training code, or inference code, and it did not start training.

**Primary conclusion:** the incoherent generations are explained by the material the checkpoint learned, how little context it can use, and an inefficient fragmented training split. The core token mapping, target shift, causal attention, loss, optimizer update, checkpoint loading, and decoding implementations passed targeted checks. No confirmed defect in those mechanics explains the failure.

The checkpoint is a small character-level next-token model trained on 1,306 character IDs from `data/educational_training_ready_cleaned.txt`. It was not trained on the later ten-document corpus or its 18,518 BPE tokens. Its training text is a few short educational passages followed by alphabet, digit, and punctuation drills; it has no question-answer examples. It has a 16-character context, while the tested prompts are 20–29 characters. These conditions do not provide a credible basis for answering questions coherently.

## Reproduction

Loaded the exact requested checkpoint with the production inference loader, the matching `data/vocab_training_ready.json`, and `config/model_config_extended.json`. Repeated Phase 16 prompts and seeds reproduced the saved Phase 16 samples exactly:

| Prompt | Decoder | Reproduced continuation |
|---|---|---|
| `What is an algorithm? ` | greedy | `ee e  e eeeeeeeeeeeee     e eeeeeeeeeeeee     e eeeeeeeeeeee` |
| `Why do plants need sunlight? ` | greedy | `e e  e  eeeeeeeeeeeee e    e eeeeeeeeeeeee     e eeeeeeeeeee` |
| `What is an algorithm? ` | temperature | ` c:anid9K,nDniOdCtrn st ThoBtee aQm(stnew ntrnrs 6Q3eeimaist` |
| `What is an algorithm? ` | top-k | `e e   ents nesenesetse nsre  sse   tenseesstre  ens  st itee` |

At the first next-character position after `What is an algorithm? `, the model gives `e` probability **0.0993**, the highest of all characters. In the training text, `e` occurs **129 / 1,306 = 0.0988** of the time. This close match supports a learned character-frequency explanation for greedy's repeated `e`; the model's next-token distribution is still diffuse (entropy 3.669 nats, or about 39 effective choices out of 75), so sampling exposes many weak and rare transitions.

## Confirmed root causes and limitations

| Finding | Classification | Severity | Evidence and effect |
|---|---|---:|---|
| The step-110 checkpoint was trained on a tiny, mixed-purpose character dataset, not the ten-document BPE corpus. | Dataset limitation / task mismatch | **Critical** | [training history](../checkpoints/resume_20261229/training_history.json) records the 75-character model and training run. [training-ready text](../data/educational_training_ready_cleaned.txt) has 1,306 characters, 198 whitespace-separated words, four short subject passages, and two character-practice lines. The 10-document corpus is separate and is not an input to this checkpoint. |
| Training has no question-answer or instruction-response examples. | Dataset/objective mismatch | **Critical** | Training is next-character cross entropy over expository prose and drills. The prompt is a question, but continuation training never teaches the model to provide an answer or a response structure. The generated strings are continuations, not answers produced by an answer-specific objective. |
| Character drills distort the learned distribution and sequence style. | Dataset limitation | **High** | Alphabet/digit/punctuation sequences explicitly occur in the training text. They add every character to the vocabulary, but teach transitions such as alphabet runs and punctuation lists rather than only natural educational prose. Sampling can select those weak transitions. |
| The data splitter shards the 1,306-character stream into 76 regions of 17–18 characters. | Confirmed data-pipeline design flaw | **High** | [training/dataset.py](../training/dataset.py#L140) chooses `region_count = min(100, len(tokens) // (block_size + 1))`; for 1,306 IDs and block size 16 this is 76. It then assigns randomly shuffled regions to train/validation. The result is **68 train regions / 81 windows** and **8 validation regions / 9 windows**. A single continuous region would offer 1,290 possible 16-character next-token windows; this split retains 90 (about **7.0%**) because each tiny shard loses up to 16 possible starts. It also places adjacent fragments of the same source passage into different partitions, so the validation is not an independent-document test. |
| The context is too short for these prompts and for sustained semantic continuity. | Architecture limitation | **High** | Checkpoint config is 16 characters. The inference loop correctly keeps only the newest context ([model/generation.py](../model/generation.py#L143-L146)); prompt suffixes actually visible to the model are `s an algorithm? `, ` need sunlight? `, `a circuit work? `, and ` is a fraction? `. The question beginnings and much of their framing are cropped. Sixteen characters are also only a few words of history. |
| Training scale is small relative to the model and data fragmentation. | Training/data limitation | **High** | The model has 22,539 trainable parameters, while its training dataset yields only 81 distinct training windows. It completed 110 AdamW update steps at learning rate 0.0003. This is not a code failure, but the run does not establish broad character-transition or question-answer competence. More updates on the same tiny set could memorize it rather than solve the mismatch. |
| Validation evidence is weak and cannot establish overfitting/generalization. | Evaluation limitation | **Medium** | There are only 9 validation windows from 8 tiny fragments. The full-split losses measured here are 3.200478 train and 3.339500 validation (gap 0.139022), but nearby fragments of one source text are not independent examples. This gap does not prove or rule out overfitting. |
| Training-loop checkpoint metrics are partial estimates. | Confirmed metric-scope limitation | **Low** | [training/train.py](../training/train.py#L75-L87) stops after configured `evaluation_batches`; the checkpoint records metrics from two batches, not all 81/9 windows. The Phase 16 full-loader result is the more complete loss measurement. This affects monitoring evidence, not token generation directly. |
| Generation has no EOS/stopping token and always emits the configured character count. | Design limitation | **Low** | [model/generation.py](../model/generation.py#L143-L165) loops to `max_new_tokens` and returns the decoded sequence. The training data and vocabulary define no end-of-answer token. This prevents learned stopping but does not cause the malformed character transitions. |

## Investigated mechanics: no confirmed bug found

| Area | Evidence | Result |
|---|---|---|
| Tokenizer and encoded data | [tokenizer/basic_tokenizer.py](../tokenizer/basic_tokenizer.py#L67-L96), [data/encode_dataset.py](../data/encode_dataset.py#L48-L55). Runtime check decoded all 1,306 IDs back to the source exactly; all 75 vocabulary IDs occur in the data; the training-ready vocabulary exactly matches the extended vocabulary order. | **Pass.** No ID remapping, unknown-token, or round-trip defect found. |
| Input/target alignment | [training/dataset.py](../training/dataset.py#L113-L129) uses `inputs = segment[start:start+block_size]` and `targets = segment[start+1:start+block_size+1]`. | **Pass.** Targets are shifted exactly one character. Existing alignment tests pass. |
| Attention causality | [model/attention.py](../model/attention.py#L10-L12) creates a lower-triangular allowed-position mask; [model/attention.py](../model/attention.py#L199-L219) applies it to multi-head attention. Existing future-token isolation tests pass for attention and Transformer blocks. | **Pass.** No future-token leakage found. |
| Forward pass and loss | [model/edu_model.py](../model/edu_model.py#L50-L70) applies embeddings, two configured Transformer blocks, final normalization, and vocabulary projection. [model/edu_model.py](../model/edu_model.py#L72-L91) computes cross entropy over all target positions. | **Pass.** No padding is used in this dataset, so there are no padded tokens needing to be ignored; target IDs are range-checked. |
| Gradient flow and optimizer | [training/train.py](../training/train.py#L38-L72) performs backward, finite-gradient checks, clipping, and `optimizer.step()`. The saved AdamW state reports step 110 in all 38 parameter slots. Existing training tests verify finite gradients and parameter updates. | **Pass.** No frozen-gradient or missing-update defect found. |
| Checkpoint and model config | [model/inference.py](../model/inference.py#L73-L116) checks checkpoint step, vocabulary size, and all architecture keys, then loads strictly on CPU and sets eval mode. The requested checkpoint is step 110 with vocab size 75, embedding 32, 4 heads, 2 blocks, and context 16; the separate vocabulary/config match exactly. | **Pass.** No stale or mismatched checkpoint/tokenizer/config issue found. |
| Generation context loop | [model/generation.py](../model/generation.py#L143-L165) crops to the most recent context and checks returned logits against the tokenizer size. Existing tests cover context crop and prompt retention. | **Pass** for implementation; context length is an architectural limitation. |
| Decoding | [model/generation.py](../model/generation.py#L67-L85) uses argmax for greedy and temperature-scaled softmax plus seeded multinomial sampling for temperature/top-k. Existing tests verify argmax, deterministic seeded sampling, and top-k restriction. | **Pass.** Sampling cannot make a weak learned distribution coherent; no sampling bug was reproduced. |

## Tests and diagnostics run

- Targeted suites: tokenizer, dataset encoding, training data/split, attention, Transformer block, training, checkpoint, inference, and generation. **69 tests passed, 0 failed.**
- Step-110 reproduction: four prompts / three decoding methods matched the previously saved Phase 16 output for the same prompt/seed pairs.
- Runtime compatibility: Python 3.11.9, PyTorch 2.5.1+cpu, CPU.
- Data integrity: tokenizer decode round trip passed; all data IDs are in `[0, 74]`; ordered vocabulary matched `data/vocab_extended.json`.
- Architecture diagnosis: all tested prompts are longer than the 16-character context; prompt cropping was directly inspected.
- Distribution diagnosis: `e` is top-1 (0.0993) after the algorithm prompt and has training-text frequency 0.0988.
- No training or checkpoint mutation was performed.

## Proposed fixes (not implemented)

1. **Replace the checkpoint's training input with an appropriate, reviewed dataset.** For coherent educational answers, use examples that include questions and well-formed answers, or clearly define the task as plain text continuation. Keep the dataset versioned and preserve provenance. The small training-ready text is a vocabulary smoke corpus, not a suitable intelligence dataset.
2. **Fix the split/data-window design before any new run.** Split at document/source level before window construction; keep each held-out document wholly separate. Avoid creating 76 near-minimum-length segments. Ensure the training partition creates enough context windows and report the exact window counts. The current four-topic practice file cannot provide a robust held-out benchmark by itself.
3. **Choose a context length that preserves complete prompts and enough preceding text.** Validate that representative prompt lengths fit. A longer context increases compute and should be paired with appropriate data/model settings rather than changed in isolation.
4. **Keep the target objective and evaluator aligned.** If the intended behavior is answering questions, establish question-answer evaluation examples with reference criteria. If EOS behavior is wanted, introduce and train an explicit end marker before adding stop-on-EOS decoding.
5. **Only after these changes are reviewed, train into a new checkpoint directory and compare against step 110.** Track full train/validation losses and per-document held-out response scores. Do not treat lower loss alone as proof of useful intelligence.

## Tests required for proposed repairs

- **Dataset/vocabulary:** exact encode/decode round trip per document; no out-of-range IDs; stable tokenizer fingerprint/order; audit all training examples and provenance.
- **Split/windowing:** deterministic split; no document/source crosses partitions; expected window-count assertions; no boundary crossing; validation documents are not adjacent fragments of training documents.
- **Alignment/loss:** retain one-token shift tests; compare loss to a direct PyTorch cross-entropy calculation; assert every target is valid and no unintended padding is scored.
- **Model/context:** verify configured context supports the complete intended prompt; retain causal future-token isolation and output-shape tests; run gradient-flow checks for every block.
- **Checkpoint/optimizer:** load step-110 baseline read-only; reject vocabulary/config mismatch; for any future checkpoint, assert optimizer step and parameter updates.
- **Generation:** preserve deterministic seed tests, greedy argmax, top-k membership, and context handling. If EOS is added, test stop-at-EOS and max-token fallback.
- **Quality acceptance:** use held-out question-answer items and a documented scoring rubric; include human review for factuality, relevance, readability, and repeated/malformed output. Automated repetition metrics alone are insufficient.

## Recommended repair order

1. Decide whether EduLLM is meant to continue educational prose or answer questions; this defines what “coherent” means and what data is needed.
2. Prepare and review task-matched, sufficiently varied data and an independent document-level evaluation set.
3. Correct the split/window construction and verify usable train/validation window counts and leakage boundaries.
4. Set a context/model configuration that fits the task prompts and available data.
5. Re-run data, alignment, mask, loss, gradient, checkpoint, and generation tests; establish the step-110 baseline using the new evaluation set.
6. Only with approval, train a new versioned checkpoint and assess it with full losses plus the held-out quality rubric.
7. Consider stopping-token or sampler changes only if the model's learned output distribution is sound and remaining failures specifically concern termination or sampling.

No fixes have been implemented. This report is the only requested investigation deliverable.
