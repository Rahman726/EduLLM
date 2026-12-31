# EduLLM Phase 17 — Task 1: Dataset Engineering Audit

**Status:** audit and proposal only. No code, dataset, tokenizer, configuration, or checkpoint was changed. No training was started. The step-110 checkpoint remains untouched. Implementation requires approval after this audit.

## 1. Project and dataset inventory

The project has two distinct training tracks. The newest step-110 checkpoint is the 75-ID character model and uses `data/encoded_dataset_training_ready.txt`. The separate BPE track uses the 300-ID byte-level BPE tokenizer and now has a corpus pilot artifact and its own step-100 checkpoints. These tracks are not interchangeable: model/tokenizer dimensions and checkpoint formats differ.

| Artifact | What it contains | Task 1 assessment |
|---|---|---|
| `data/educational_training_ready_cleaned.txt` and `data/encoded_dataset_training_ready.txt` | 1,306 character IDs / characters, 198 whitespace-separated words, all 75 character IDs; four short subject passages and alphabet/digit/punctuation practice. | The step-110 smoke dataset. Too small and mixed-purpose for educational QA. Do not use as the new QA source. |
| `data/corpus/` | Ten original explanatory documents, one document per topic: Computer Science, Mathematics, General Science, Physics, Biology, Chemistry, AI/ML, Robotics/IoT, Everyday General Knowledge, and English Language. | Best existing content for authoring grounded QA pairs. It contains definitions, examples, comparisons, and cause/effect explanations, but not question-answer records. |
| `data/corpus/manifest.json` | Document path, title, topic, source/provenance notes, license-status text, and SHA-256 checksum for each document. | Reuse as the source-document provenance layer. Preserve its IDs/checksums and link every QA to one manifest document. |
| `data/corpus/corpus_statistics.json` and `CORPUS_STATISTICS.md` | Corpus validation and summary: 10 documents, 25,821 characters, 4,089 words, 1,270 unique words, 275 sentences, and 18,518 BPE tokens. Duplicate-document and duplicate-sentence checks pass. | Useful audit evidence. Mechanical checks do not replace subject-matter review. |
| `data/corpus/encoded_dataset_bpe_pilot_v1.json` | Versioned 300-ID BPE artifact with 275 sentence segments, 18,518 token IDs, a tokenizer fingerprint, and a list of source document paths/checksums. | Valid text-completion artifact, not a QA dataset. Segments do not carry a `document_id`; today they can be mapped by topic because there is one document per topic, but that mapping will become ambiguous when topics gain multiple documents. |
| `data/encoded_dataset_bpe.json` | Older BPE dataset from the small initial source (the historic 719 value is token count, not vocabulary size). | Do not mix with the expanded corpus pilot. |
| `data/vocab_training_ready.json`, `data/vocab_extended.json` | Ordered 75-character vocabularies for the step-110 model. | Must stay paired with the step-110 character checkpoint; unsuitable for broad Unicode text and not compatible with BPE weights. |
| `tokenizer/experiments/educational_bpe_vocab.json` | Byte-level BPE vocabulary with 300 IDs: 256 base byte IDs plus 44 merges. | Better fit for the existing educational prose and future QA text. Supports arbitrary valid UTF-8 through byte fallback. Persist and check its exact fingerprint/order. |
| `config/bpe_model_config.json`, `config/bpe_training_config.json`, `training/bpe_dataset.py`, `training/bpe_trainer.py` | Separate BPE GPT and text next-token data/training path; current block size is 16 and split is by sentence segment. | The existing trainer is a text-completion path. It currently does not encode QA records or apply answer-only loss masks. That must be an explicit implementation decision after approval. |
| `checkpoints/bpe_corpus_pilot_20261226/` and `checkpoints/bpe_training_history_corpus_pilot_20261226.json` | Existing separate BPE pilot checkpoints through step 100 and training history. History reports 248 train sentence segments / 27 validation sentence segments, 12,947 / 1,171 windows, and final losses 4.3705 / 4.4052. | Existing work, preserved. This is not step 110 and its sentence-level split is not document-level. |
| `checkpoints/resume_20261229/edullm_step_000110.pt` | Latest 75-ID character model. | Preserve as baseline. Not compatible with the 300-ID BPE tokenizer. |
| `reports/ROOT_CAUSE_ANALYSIS.md` | Finds the step-110 model was trained on the 1,306-character practice dataset, has a 16-character context, and generates poorly; core tokenizer/shift/mask/loss/checkpoint/decoder mechanics passed targeted tests. | Supports moving dataset/task design ahead of inference tweaks. |

### Read-only compatibility checks

The pilot BPE artifact loaded with the existing BPE tokenizer. Its saved tokenizer fingerprint matched, and all 275 segments re-encoded and decoded exactly. The artifact's vocabulary size is **300**; **18,518** is its token count. The ten source documents currently have zero question marks, so there are no existing question-answer pairs to train on.

## 2. Suitable existing educational content

Use the ten files under `data/corpus/` as source documents for reviewed, grounded QA authoring. They offer suitable concepts and evidence for questions about algorithms/testing, mathematical reasoning, science, circuits and motion, biology, chemistry, model evaluation, robotics, daily information, and clear writing.

Do not simply prepend questions to the old 1,306-character practice data. It is a vocabulary smoke corpus and character practice, not a source for reliable educational answers. Do not treat the BPE pilot's 275 prose/title segments as QA pairs. The BPE pilot can supply a tokenizer-compatible text baseline, but its reported training objective is next-token text completion.

Corpus rights/provenance are documented as project-requested AI-assisted original content, with no external sources identified. The manifest explicitly does not claim public-domain or Creative Commons status and cautions that output may not be unique. Preserve those statements and source checksums; review factual accuracy before using the documents as educational answer sources.

## 3. Proposed QA dataset schema

Keep source QA records as UTF-8 JSONL (one record per line) in a new versioned artifact. Keep the source document manifest as the canonical source record; do not duplicate and drift its provenance fields.

```json
{
  "schema": "EduLLMEducationalQA",
  "schema_version": 1,
  "record_id": "cs-algorithms-0001",
  "document_id": "computer_science/algorithms_data_and_testing.txt",
  "document_sha256": "<sha256 from data/corpus/manifest.json>",
  "topic": "Computer Science",
  "question": "What is an algorithm?",
  "answer": "An algorithm is a finite sequence of steps for solving a class of problems.",
  "question_type": "definition",
  "difficulty": "introductory",
  "evidence": [
    {
      "quote": "An algorithm is a finite sequence of steps for solving a class of problems.",
      "start_char": 0,
      "end_char": 0
    }
  ],
  "answerable_from_source": true,
  "provenance": {
    "question_origin": "originally_authored_for_edullm",
    "answer_origin": "paraphrase_of_source",
    "created_at": "<ISO-8601 UTC>",
    "review_status": "pending",
    "reviewer": null
  }
}
```

The character offsets above are placeholders in this schema illustration; implementation must calculate and validate real offsets against the exact source document. Records should include stable IDs, canonical topic values, question and concise answer text, an answer type, evidence quote/span, answerability, and QA provenance/review fields. Include a document/source grouping key so every derived question from a source stays in one split. Track dataset version, tokenizer fingerprint, and split manifest at the artifact level.

For model input, a clear initial serialization is `Question: {question}\nAnswer: {answer}` using ordinary text delimiters. The current byte BPE can encode those characters without adding unknown tokens. The implementation plan must decide whether to score all serialized tokens or mask question/prefix targets and score answer targets only. For QA behavior, answer-target supervision is preferable, but the current BPE dataset/trainer does not expose a target mask; this is a required design/code change, not something this audit assumes already exists. Do not add special token IDs without a new, versioned tokenizer and compatible model.

## 4. Dataset quality requirements

- Every answer must be directly supported by its cited source span. Do not add unsupported facts, infer beyond the text, or turn uncertain material into a definite answer.
- Review educational facts, arithmetic, terminology, and age-appropriate clarity. Store review status and reviewer; do not mark machine-generated text as reviewed automatically.
- Ask one clear question per record and provide a direct, self-contained answer. Maintain a controlled set of question types such as definition, explanation, comparison, cause/effect, and procedure.
- Balance topics, question types, difficulty, and answer length. Avoid having alphabetically ordered material, headings, or boilerplate dominate training.
- Detect exact and near-duplicate questions/answers across all partitions. Keep alternate phrasings of the same answer in one source group or deduplicate them so validation is not inflated.
- Keep records answerable from their declared evidence. Initially exclude unanswerable/adversarial questions unless the task explicitly defines how those should be answered.
- Validate UTF-8, empty fields, malformed spans, missing source IDs, source checksum mismatches, invalid topic labels, and question/answer lengths. Retain exact raw text and deterministic normalization rules.
- Report counts by document, topic, question type, tokens, answer length, split, and rejected/revised records. Automated checks do not certify truth or teaching quality.

## 5. Vocabulary and tokenization requirements

- Use the saved byte-level BPE tokenizer for new QA text if the BPE path remains the chosen model family. It has 300 IDs (256 bytes + 44 merges) and can represent unseen valid UTF-8, including punctuation and Unicode; it does not need to be refit just to avoid unknown characters.
- Store the exact tokenizer fingerprint in the compiled QA artifact and in any future compatible checkpoint. Validate it before encoding, training, and inference. Every token ID must satisfy `0 <= id < 300`, and decoding each serialized record must reproduce it exactly.
- Do not use the 75-character tokenizer with a 300-ID BPE model or the 300-ID tokenizer with the step-110 character model. Checkpoint, model configuration, vocabulary and dataset must form one explicit compatible set.
- The current BPE context is 16 tokens. That is a likely mismatch for a serialized question plus answer. Measure tokenized prompt and answer lengths before selecting the future context/config; do not silently truncate question prefixes. Preserve record boundaries and define how long answers are chunked if needed.
- Distinguish vocabulary size from dataset token count in all reports. The pilot is vocab size 300 and 18,518 corpus tokens.

## 6. Document-level split strategy

Assign source documents to partitions **before** deriving/serializing QA examples. Group by `document_id` and, where relevant, a broader common-source group. Every question/answer derived from a document follows that document's partition. Never split individual sentences or paraphrases from one source across train and validation.

For a reproducible provisional pilot using the current manifest order and seed 42, shuffle the 10 document indices with `random.Random(42)` and reserve 2 for validation (80/20 document split). This selects `physics/motion_energy_and_circuits.txt` and `robotics_iot/sensors_feedback_and_connected_devices.txt` for validation; the other eight documents are training. Persist the exact selected document IDs and seed in a split manifest so later manifest order changes cannot silently reshuffle partitions.

**Important limitation:** there is only one document per topic. This provisional split leaves Physics and Robotics/IoT out of training and gives validation no representation of the other eight topics. It tests held-out-document/topic transfer, not per-topic QA generalization. A useful same-topic train/validation evaluation needs multiple independent documents per topic. Keep the 8/2 split as a pilot calculation only; expand sources before making broad quality claims.

## 7. Expected window counts

The counts below use the existing corpus BPE artifact, existing sentence segments grouped back to their source document by topic (currently one document per topic), and `block_size = 16`. Existing segment windowing creates `max(0, token_count - 16)` examples per segment and never crosses segment boundaries.

| Partition | Documents | Sentence segments | BPE tokens | Next-token windows, block 16 |
|---|---:|---:|---:|---:|
| Train (seed-42 provisional 8 docs) | 8 | 218 | 14,939 | **11,451** |
| Validation (seed-42 provisional 2 docs) | 2 | 57 | 3,579 | **2,667** |
| Total | 10 | 275 | 18,518 | **14,118** |

The existing pilot history used a sentence-level random split instead: 248 train segments / 27 validation segments and 12,947 / 1,171 windows. Both totals sum to 14,118, but that split places sentences from each source document in both partitions; it is not document-level holdout.

These are **source-text baseline counts**, not the future QA artifact's counts. No QA records exist, so exact QA token/window counts cannot yet be known. With the current segment-per-record convention and block size `B`, after the exact serialized QA text is authored and encoded, count each record as `max(0, encoded_length - B)` windows, then sum by its document partition. If answer-only target masks are implemented, also report the count of unmasked answer targets. Recalculate after final QA review; question templates and answers add tokens, and block size 16 may be too short to retain the question.

## 8. Detailed implementation plan (for approval before execution)

1. **Freeze inputs and IDs.** Record source manifest/version and SHA-256 values. Define stable `document_id` and canonical topic IDs. Do not touch the step-110 checkpoint or current pilot artifacts.
2. **Agree on task contract.** Confirm the desired answer style, audience/grade band, question types, answer length policy, whether the model should say when evidence is insufficient, and whether supervision scores answer tokens only.
3. **Review source material.** Subject-review the ten current documents. Decide whether they are sufficient for a pilot or whether more independent documents per topic are needed before a meaningful same-topic validation split.
4. **Author and review QA records.** Create a new versioned JSONL file with source spans and provenance. Keep all QAs from each document grouped. Review factuality, wording, uniqueness, topic/type balance, and evidence entailment.
5. **Create a source-group split manifest.** Use a fixed seed and persist document IDs to train/validation. Use the current 8/2 split only as a clearly limited pilot; do not create per-sentence random splits. If topic coverage on both sides is required, acquire more documents/topic first.
6. **Compile a separate BPE QA artifact.** Serialize records deterministically, encode with the saved 300-ID tokenizer, store tokenizer fingerprint and document IDs on every compiled record, check exact reconstruction and token range, and calculate final per-split window/answer-target counts. Save to a new versioned path with exclusive creation.
7. **Audit compiled data.** Verify no split leakage, all source hashes, duplicate/near-duplicate records, topic/type distributions, input/answer length and context fit. Produce a reviewable dataset report before changing any model/trainer code.
8. **Only after approval, adapt the training path.** Add support for document-grouped QA records and the agreed target-mask/context policy in separate code/config paths. Add tests before any training. Do not change step 110; any future weights go to a new checkpoint directory.
9. **Obtain a separate training decision.** Present final artifact counts, split coverage, compatibility, tests, model/context config and expected runtime. Wait for explicit approval before launching training.

## 9. Approval boundary

This deliverable is an audit and plan. It does not implement the schema, author QAs, alter splits, edit code/configuration, modify either checkpoint family, or train. The next action is review/approval of the dataset contract and whether the current ten-document corpus is enough for a pilot; implementation should wait for that approval.
