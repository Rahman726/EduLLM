# EduLLM Phase 10 — Dataset Quality Audit

## Scope and method

This read-only audit inspected the files in `data/`, `tokenizer/basic_tokenizer.py`, and the three saved vocabularies and encoded datasets. The primary text audited is `data/educational_training_ready.txt`, the source named for the current expanded-vocabulary training run. Counts below include its final newline unless stated otherwise.

- “Words” in the headline size uses whitespace-separated tokens, matching the project’s dataset statistics convention.
- Lexical-token and unique-word counts use case-insensitive letter sequences (with an optional internal apostrophe) or digit sequences. A continuous alphabet drill counts as one lexical token under this rule.
- Sentence counts and sentence lengths cover educational prose only. Topic headings and the two character-practice lines are not prose sentences. Sentence boundaries are `.`, `?`, or `!` followed by whitespace or end of text.
- Duplicate prose sentences are compared after case-folding and removing punctuation and extra whitespace.

## Findings

### Active training text size

| Measure | Result |
|---|---:|
| Characters, including final newline | 1,306 |
| Non-empty text lines | 10 |
| Whitespace-separated tokens | 198 |
| Prose sentences | 13 |
| Lexical tokens across all text | 187 |
| Unique case-insensitive lexical tokens across all text | 128 |
| Unique prose words, excluding headings and character drills | 121 |
| Duplicate prose sentences in the active file | 0 |

The prose sentence lengths are 7–22 words, with a mean of 13.2 and median of 12. Distribution: 3 sentences have 1–10 words, 6 have 11–15, 3 have 16–20, and 1 has 21 or more.

### Topic distribution

Topic word counts below use prose lexical tokens only, excluding headings and character-practice text. The four existing topics are fairly balanced in this small sample.

| Topic | Sentences | Prose words | Share of prose words |
|---|---:|---:|---:|
| Computer Science | 4 | 43 | 25.0% |
| Mathematics | 3 | 40 | 23.3% |
| General Science | 3 | 47 | 27.3% |
| English | 3 | 42 | 24.4% |
| **Total** | **13** | **172** | **100%** |

Everyday knowledge has no examples. The final two lines add 139 characters and 20 whitespace tokens of character and punctuation practice. They help exercise vocabulary IDs, but their alphabet and digit strings are unlike normal English and can teach unnatural local character sequences.

### Vocabulary and file consistency

- `vocab.json` contains 42 entries. `vocab_extended.json` and `vocab_training_ready.json` each contain 75 entries, with mappings consistent with their ordered vocabulary lists.
- The active training text uses **all 75 of the 75 vocabulary characters**. There are no unsupported characters and no unused vocabulary entries.
- All three encoded datasets decode exactly to their corresponding text with their paired vocabulary. The original and extended encodings each contain 1,165 IDs; the training-ready encoding contains 1,306 IDs.
- `educational_training_ready.txt` and `educational_training_ready_cleaned.txt` are exact text copies. `encoded_dataset.txt` and `encoded_dataset_extended.txt` are also identical encodings because the extended vocabulary does not change IDs for characters absent from the original text. `vocab_extended.json` and `vocab_training_ready.json` are identical vocabulary artifacts.
- The original `educational.txt` and `educational_cleaned.txt` contain the same four-topic prose with formatting cleanup. The training-ready text copies that prose and adds the two practice lines.

These duplicate files do not add duplicate training examples when the configured training run reads only `encoded_dataset_training_ready.txt`. They could cause unintended repetition if a future data builder concatenates every text or encoded artifact indiscriminately.

### Spelling, formatting, and content quality

- No obvious spelling errors were found in the short prose sample.
- Whitespace cleanup is consistent, topic headings are clear, punctuation is preserved, and the active file has no repeated non-empty lines or repeated prose sentences.
- The prose is almost entirely short, declarative textbook explanation. It has little dialogue, question/answer form, worked reasoning, varied voice, or multi-step explanation.
- The scope is narrow: a few introductory facts per academic subject, with no everyday-knowledge examples. There are no citations or provenance notes for factual review.
- The English guidance uses qualifying wording such as “usually,” but a few statements remain simplified. Science and mathematics examples should receive subject review as coverage grows.
- The character-drill lines improve coverage but are distributionally unlike natural text. Keep character coverage in realistic sentences and examples in future language-training material; avoid relying on artificial alphabet runs as a substitute for language examples.

## Is the dataset sufficient for meaningful language learning?

No. At 1,306 characters and 13 prose sentences, it is a smoke-scale corpus. A 75-character, 22,539-parameter model can train on it and show finite losses, but it has too few examples and too little linguistic variety to learn robust educational explanations. The 16-character context also limits how much sentence-level structure it can use. Training longer on this same tiny text is likely to emphasize memorization rather than broad language behavior.

## Recommended dataset expansion plan

Keep the next dataset original, locally authored, reviewed, and versioned. Expand in balanced stages instead of repeatedly copying the current passages.

1. **Computer Science:** add beginner explanations and short examples for data representation, algorithms, variables, conditions, loops, functions, data structures, testing, debugging, and safe computing. Include both definitions and step-by-step reasoning.
2. **Mathematics:** cover arithmetic, fractions, decimals, ratios, negative numbers, geometry, measurement, patterns, and basic probability. Use varied worked examples with checked answers and clear units.
3. **General Science:** balance life, physical, and Earth science. Describe observations, evidence, cause and effect, simple experiments, and limitations of conclusions.
4. **English:** include grammar and punctuation examples, vocabulary in context, sentence revision, short reading passages, and explanations of why a revision improves clarity.
5. **Everyday knowledge:** add low-complexity daily topics such as calendars and time, household measurements, maps and directions, common materials, and ordinary routines. Keep claims factual and avoid turning this section into unsupported advice.

For an initial expansion, target roughly **150–250 reviewed examples per topic** (about 750–1,250 total), mixing one-sentence facts, short paragraphs, examples, and simple question/answer pairs. Keep topic sizes within about 10% of each other. This is a collection target, not a guarantee of model quality; review the resulting word, character, sentence-length, and topic balance before training.

Before encoding or training:

- remove duplicate and near-duplicate examples;
- check spelling, arithmetic, and factual claims;
- normalize line endings and whitespace while preserving paragraph boundaries;
- retain realistic use of all 75 supported characters, including uppercase letters, digits, and punctuation;
- record source/version, counts, vocabulary mapping hash, and dataset hash;
- make a deterministic train/validation split by paragraph or source example so related text cannot leak across the split;
- hold out some examples for qualitative evaluation and inspect generations for memorization and malformed text.

Do not combine all existing `.txt` files automatically: several are copies or alternate encodings of the same content.

## Verification

Relevant tests were run with the project Python 3.11.9 environment:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_tokenizer tests.test_prepare_dataset tests.test_encode_dataset tests.test_training_dataset tests.test_expanded_training_compatibility -v
```

Result: **47 tests passed, 0 failed**. Explicit decode checks also passed for all three encoded datasets. SHA-256 checks before and after verification confirmed existing files under `data/`, `tokenizer/`, and `checkpoints/` were unchanged.

## Scope note

This phase only records an audit and recommendations. No dataset, tokenizer, checkpoint, model architecture, or training configuration was modified, and no training was run.
