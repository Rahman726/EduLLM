# EduLLM Phase 16 — Intelligence Evaluation

Evaluation time (UTC): 2026-12-29T16:01:42.670807+00:00
Checkpoint: `C:\Users\Rehman_Awan\OneDrive\Desktop\EduLLM\checkpoints\resume_20261229\edullm_step_000110.pt` (step 110)
Reproducibility seed: 20261229
Runtime: Python 3.11.9, PyTorch 2.5.1+cpu, CPU.

## Compatibility and architecture

Loaded the requested checkpoint through the inference loader and checked the saved step. Tokenizer vocabulary size is 75; encoded dataset has 1306 IDs, all within range [0, 74]. All evaluation prompts encode successfully.

```json
{
  "vocab_size": 75,
  "embedding_dim": 32,
  "block_size": 16,
  "hidden_dim": 64,
  "dropout": 0.1,
  "model_type": "causal_attention",
  "device": "cpu",
  "num_heads": 4,
  "attention_dropout": 0.1,
  "use_causal_mask": true,
  "attention_bias": true,
  "num_transformer_blocks": 2,
  "feed_forward_expansion_factor": 2,
  "max_sequence_length": 16
}
```

## Loss

- Full training split loss: **3.200478**
- Full validation split loss: **3.339500**
- Validation minus training gap: **0.139022**
- Checkpoint recorded losses (two evaluation batches): training 3.041861; validation 3.317573.

The full-split values evaluate every batch and are the primary values here. The checkpoint metrics use the training loop's configured two-batch estimate, so they are not directly equivalent.

## Generated educational responses

Responses are character-level continuations. The prompt is shown in the table for context.

| Prompt | Decoder | Response | Repeated word rate | Repeated 4-gram rate | Ends sentence |
|---|---|---|---:|---:|:---:|
| What is an algorithm?  | greedy | ee e  e eeeeeeeeeeeee     e eeeeeeeeeeeee     e eeeeeeeeeeee | 0.500 | 0.754 | no |
| What is an algorithm?  | temperature |  c:anid9K,nDniOdCtrn st ThoBtee aQm(stnew ntrnrs 6Q3eeimaist | 0.000 | 0.000 | no |
| What is an algorithm?  | top_k | e e   ents nesenesetse nsre  sse   tenseesstre  ens  st itee | 0.100 | 0.070 | no |
| Why do plants need sunlight?  | greedy | e e  e  eeeeeeeeeeeee e    e eeeeeeeeeeeee     e eeeeeeeeeee | 0.667 | 0.737 | no |
| Why do plants need sunlight?  | temperature | dcrsea e teeaMlatreFH:rSio eOD lh'OK tct h nni  i eeinsKestt | 0.000 | 0.000 | no |
| Why do plants need sunlight?  | top_k | esesten ensett et tt  nn  etssssestrsstte isi ts t st ettse  | 0.000 | 0.035 | no |
| How does a circuit work?  | greedy | ee   e een eeeeeeeeee e  e  e eeeeeeeeeeeee     e eeeeeeeeee | 0.500 | 0.684 | no |
| How does a circuit work?  | temperature | h.QsH y re.roabiec Hln ephtsedqjulnltslaIlo6iQsXoate6rfMaeXa | 0.000 | 0.000 | no |
| How does a circuit work?  | top_k | tteetetetn n nee nnee n e tesetttet  e en n et tseseteet  ee | 0.231 | 0.158 | no |
| What is a fraction?  | greedy | eeeeee e   eeeee eeeeeeeee  e ee  eeeeeeeeeeee ee    ee eeee | 0.300 | 0.719 | no |
| What is a fraction?  | temperature | nlco XseeGm ciiln spnnsrofh ct enStey SCshmsDesnbeXneHeTltr, | 0.000 | 0.000 | no |
| What is a fraction?  | top_k | t  n ent  nsseetn t   tttieee sn nstnttt es ees     s e snee | 0.077 | 0.053 | no |

Across these samples, none ended with sentence punctuation. Greedy decoding frequently fell into repeated `e` patterns; sampling reduced measured character n-gram repetition in several outputs but produced mostly malformed character strings. These examples do not answer the questions coherently.

## Tests

Command: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`. Result: **163 tests passed, 0 failed**. The Phase 16 evaluator also completed 12 generations and verified checkpoint, tokenizer, dataset ID range, finite full-split losses, and deterministic per-sample seeds.

## Interpretation and limitations

Generation was exercised with greedy, temperature, and top-k decoding across four educational questions. The numeric repetition indicators are simple diagnostics; they do not determine factual correctness, reasoning quality, or semantic coherence. The responses need human review against subject-specific answer keys before any claim of educational competence.

The full validation loss is 0.139022 above the training loss. This small pilot corpus, 16-character context, and a single seeded split do not support a reliable conclusion about overfitting or generalization. Validation windows are adjacent windows from the same held-out region, not independent document-level examples. A low loss or a response that resembles an answer is not evidence of reliable knowledge.

This is a small character model with 22,539 parameters trained on 1,306 character IDs from a small character-practice dataset, not the separate 10-document BPE corpus. It has no held-out per-topic answer benchmark. No additional training was performed during Phase 16.

## Recommended next steps

1. Create a fixed, reviewed set of educational questions with reference answers and scoring criteria; evaluate factuality and reasoning by subject.
2. Prepare multiple independent documents per subject and reserve whole documents or sources for evaluation to reduce leakage.
3. When that dataset is ready, make a versioned BPE training artifact compatible with the BPE tokenizer and model, then evaluate it separately from this character checkpoint.
4. Keep this checkpoint as a baseline. Do not extend training based on these results alone; first establish the evaluation set and identify a measurable failure mode.

Evaluation execution time: 40.285 seconds.
