# EduLLM Model Diagnosis Report

## Summary

The poor generations are best explained by a combination of an extremely small and narrow corpus, a short training run, a 16-character context, and decoding behavior that exposes the model’s weak next-character predictions. The tokenizer round trips correctly, and no defect was found in autoregressive token appending or the three sampling implementations. However, the saved training-loss metric is not a full training-set metric, and the current validation split is too small and too closely interleaved with training text to establish generalization.

No model training was run for this diagnosis. No dataset, tokenizer, generation setting, model architecture, or checkpoint was changed.

## Checkpoint and training history

Inspected checkpoint: `checkpoints/expanded_vocabulary/edullm_step_000100.pt`.

- Training step: 100
- Vocabulary size: 75
- Trainable parameters: 22,539
- CPU model, 32-dimensional token embeddings, 4 heads, 2 Transformer blocks, block/context length 16
- Optimizer settings in the saved run: AdamW, learning rate 0.0003, batch size 8
- Elapsed training time recorded: about 5.31 seconds
- The checkpoint records finite training and validation metrics and updated parameters.

| Step | Logged training loss | Validation loss |
|---:|---:|---:|
| 0 | 4.602216 | 4.466753 |
| 10 | 4.049966 | 4.121447 |
| 20 | 3.816894 | 3.938842 |
| 30 | 3.663763 | 3.822854 |
| 40 | 3.547135 | 3.716978 |
| 50 | 3.454870 | 3.609003 |
| 60 | 3.367874 | 3.531751 |
| 70 | 3.296958 | 3.472109 |
| 80 | 3.229832 | 3.420106 |
| 90 | 3.163352 | 3.372463 |
| 100 | 3.098931 | 3.336359 |

Both logged metrics improve steadily. At step 100, validation loss is 0.237428 above training loss. Exponentiating these character cross-entropies gives approximately 22.17 train and 28.12 validation perplexity. These numbers show learned next-character patterns, but they do not imply coherent English.

### Important training-metric limitation

The configured `evaluation_batches` is 2. The training evaluator therefore uses only 16 examples (two batches of eight) out of 81 training windows. Its evaluation loader has `shuffle=False`, and split regions retain source order. With this dataset and split, the first 16 training windows come from the first eight source regions, roughly the first 144 characters of the file, concentrated in the opening Computer Science text. The same small slice is measured at each evaluation point.

The validation set has only 9 windows, and two batches cover all nine. As a result, the logged training and validation losses are not comparable full-split metrics. The training curve can partly describe adaptation to that opening text rather than the entire training split.

The splitter creates 76 contiguous regions of 17 or 18 characters and randomly assigns 8 regions to validation. All 8 validation regions have an immediately adjacent training region. The exact target windows do not overlap, but adjacent fragments from the same sentence or paragraph can land on opposite sides. This makes validation highly correlated with training text and weak evidence of generalization.

## Dataset and tokenizer

The active text, `data/educational_training_ready.txt`, has 1,306 characters and 198 whitespace-separated tokens. It contains 13 prose sentences and two character-practice lines. The four prose topics are balanced by word count: Computer Science 43 words, Mathematics 40, General Science 47, and English 42. There are 121 unique prose words under case-insensitive lexical counting. Everyday knowledge is absent. No duplicate prose sentences were found.

The two practice lines add alphabet/digit and punctuation strings to cover the expanded vocabulary. They make all 75 vocabulary characters occur in the corpus, but those long artificial sequences differ from ordinary English distribution. The corpus is still far too small and stylistically narrow to support broad language generation. Repeating it for more steps would increase exposure but also increase memorization risk.

`CharacterTokenizer` maps individual characters and rejects characters outside its saved vocabulary. The active vocabulary has 75 unique one-character entries with a consistent mapping. The active text encodes to 1,306 IDs and decodes exactly back to its source. The original and expanded encoded files also round-trip with their paired vocabularies. No tokenizer defect or unsupported character was found for the tested prompts.

## Generation implementation and prompt evaluation

The current `config/generation_config.json` is unchanged:

- Maximum new tokens: 40
- Strategy: top-k
- Temperature: 0.8
- Top-k: 5
- Random seed: 42

The generation loop takes logits from the last position, appends one selected token, and repeats. It uses inference mode, verifies output shape and finite logits, and crops each model input to the newest 16 characters. A prompt longer than 16 characters is accepted, but the model cannot condition on its full text at once; after generation begins, earlier prompt characters fall out of the context window.

Using the active checkpoint and the unchanged configured settings, these prompts produced the following 40-character continuations:

| Prompt | Top-k continuation |
|---|---|
| `What is computer science?` | `  e n  tses ten n estse  t ntetisttiesen` |
| `Mathematics uses numbers` | `  e c   net te ns es nee t ntetisttieten` |
| `Plants use light` | ` eeene es tee ntssettse  tent tisesresen` |
| `Careful readers use context` | `e e ne  nes  entstestset t it tisttiesen` |

For the same first prompt and same settings except the selected strategy, Greedy produced ` eeeeeee e eeee e eeeeeeeeee eee e  e ee`; Temperature produced `t ebh -seemOeetesstlneivoo hQlrnnesel.sf`; Top-k produced the first table entry. This reproduces the repetitive greedy behavior and shows that sampling changes character variety without supplying the missing word-level knowledge.

The implementations are mechanically consistent with their definitions:

- **Greedy** chooses the highest-logit character. If that prediction becomes self-reinforcing, repetition is expected; no repetition penalty or stop token is used.
- **Temperature** samples from the full 75-character distribution after scaling logits. At 0.8 it does not correct a poorly learned distribution; sampling can surface low-quality characters.
- **Top-k** samples among the five highest-scoring characters. It narrows choices but cannot ensure a word or sentence is sensible.

All strategies generate exactly the configured number of characters. There is no learned end-of-text token or sentence-level stopping criterion. No implementation error was identified in prompt encoding, context cropping, decoding, or token selection.

## Diagnosis by issue

| Issue | Evidence | Effect on generated text | Recommended fix |
|---|---|---|---|
| **Corpus is too small and narrow** | 1,306 characters, 13 prose sentences, 121 unique prose words, only four introductory subjects, and no everyday-knowledge examples. | The model mostly learns local character patterns from a few short passages; it has little evidence for broad word sequences or explanations. | Expand with reviewed, original, balanced material across the five planned domains. Include varied definitions, examples, short explanations, and simple question/answer pairs. Do not merely train longer on the current corpus. |
| **Character drills distort language distribution** | The final two lines contain alphabet and digit runs unlike ordinary prose; they were added mainly to exercise all 75 IDs. | The model learns artificial character succession alongside English. | Keep realistic use of the supported characters in educational sentences; exclude drill strings from the language-training corpus or keep coverage examples isolated and evaluated separately. |
| **Multiple artifact copies can be confused** | The cleaned/training-ready text files are exact copies, the original/extended encoded files are identical, and two 75-entry vocabulary JSON files are identical. | A future script that concatenates every artifact could silently repeat the same examples and distort topic proportions. | Keep an explicit manifest naming one canonical source, encoded file, and vocabulary for each dataset version; do not combine artifact variants automatically. |
| **Training is short and the data is repeatedly reused** | 100 updates are about 9 passes over an 81-window training split at batch size 8. The corpus is still only 13 prose sentences. | Training can fit a few local fragments without learning robust continuations. More steps on this same data could make repetition or memorization worse. | Expand and quality-check data first. Then train in measured stages and evaluate on held-out examples that are not adjacent fragments of training text. |
| **Training loss is a partial, ordered slice** | `evaluation_batches=2` measures only 16/81 training windows, repeatedly from the beginning of source order. | The reported train loss can look better while most training examples are not represented; it cannot diagnose whole-set fit or overfit reliably. | For future runs, calculate training loss over all training windows, or use a deterministic, stratified subset spanning all source sections. Record how many examples each metric covers. |
| **Validation split is tiny and interleaved** | Only 9 validation windows; each is 17–18 characters and all 8 validation regions neighbor training regions. | Validation fragments are closely related to nearby training fragments, so the score is a weak generalization check. | Split by whole source paragraphs/examples or topic-balanced documents before creating windows. Keep related examples together and ensure validation has enough independent text. |
| **Context is only 16 characters** | `block_size` and `max_sequence_length` are 16; the tested question prompt is 25 characters. Generation crops to the last 16 characters each step. | The model has limited ability to use the whole prompt or learn long word and sentence structure. | Treat this as an architecture/context limitation for a future separately approved phase. No architecture change was made in this diagnosis. |
| **Decoding exposes weak predictions** | Greedy visibly repeats `e`; top-k yields fragments; temperature yields noisy character mixtures. Current settings are unchanged. | Greedy can lock into the most likely character; sampling adds variation but not correctness. There is no repetition penalty or learned stopping token. | Improve data and training evidence first. Later compare decoding settings on fixed held-out prompts; consider repetition and stopping behavior only as a separately evaluated generation change. |

## Overfitting vs. undertraining vs. implementation

The evidence points primarily to **insufficient useful training data and limited learned language behavior**, rather than a tokenizer or autoregressive implementation bug. The model has only seen 13 prose sentences, and it has a 16-character context. It has made about nine passes over the small training split.

There is not a clean signature of classic train/validation divergence in the saved curves: both reported losses fall throughout the 100 steps, and the final gap is modest. But the training metric covers only 16 examples and the validation set has 9 highly interleaved windows. These metrics are not sufficient to rule out local overfitting. The repetitive greedy result is consistent with a weak model becoming trapped in a locally dominant character pattern; it is not, by itself, proof of whole-dataset overfitting.

## Tests and preservation

Relevant tests run with the project Python 3.11.9 environment:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_generation tests.test_inference tests.test_expanded_training_compatibility -v
```

Result: **16 tests passed, 0 failed**. Read-only checks also confirmed tokenizer mappings and exact round trips. SHA-256 comparisons confirmed the existing data files, tokenizer, checkpoints, and generation settings were unchanged during diagnosis.

## Recommended next decisions

1. Treat this checkpoint as a small experimental baseline, not a model expected to generate reliable English.
2. Expand and review the dataset before another training run; do not use the character-practice lines as a replacement for natural examples.
3. Correct the evaluation plan for a future run: evaluate the complete training split and create a paragraph/document-level validation split.
4. Compare generations on a fixed prompt set after those data and evaluation improvements. Only then decide whether context length or decoding behavior merits a separate change.

No training was performed for this diagnosis, and no project data, tokenizer, settings, architecture, or checkpoint was modified. The only created file is this report.
