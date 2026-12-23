# Phase 5 human evidence review

This packet asks for an independent judgment of evidence sufficiency. The reviewer sees only the hop question and the three passages that were shown to the sufficiency verifier.

## Materials

- `phase5_human_evidence_review.csv` is the annotation file.
- `phase5_human_evidence_review_key.csv` is the private sampling map. Do not open it before the review is finished.

Each row is one ordinary held-out context. The presentation order is randomized. The same original question may appear twice, once at hop 1 and once at hop 2, because the two hops are separate contexts.

## What to read

Use these columns only:

- `review_id`
- `hop`
- `hop_question`
- `passage_1_title`, `passage_1_text`
- `passage_2_title`, `passage_2_text`
- `passage_3_title`, `passage_3_text`

Judge the hop question against those three passages, in the order given. Do not use outside knowledge to fill a missing fact. Do not look up the original multi-hop question, the gold answer, the model prediction, retrieval scores, or any earlier annotation.

## What to write

Complete four columns for every row:

| Column | What to enter |
| --- | --- |
| `human_answer` | The answer supported by the passages, or leave blank if no answer is established |
| `human_evidence_label` | `sufficient`, `insufficient`, or `ambiguous` |
| `human_confidence` | `high`, `medium`, or `low` |
| `human_justification` | One or two sentences naming the passage evidence for the label |

## Label meanings

- `sufficient`: the passages establish an answer to the hop question.
- `insufficient`: the passages do not establish an answer to the hop question.
- `ambiguous`: the question or the passages leave more than one equally supported reading, so a single evidence judgment is not settled.

Use the label that matches your own reading of the hop question and the passages. Record the confidence that belongs to that judgment.

## After the review

Save the completed file as `phase5_human_evidence_review_completed.csv`. Keep every `review_id` and leave the question and passage columns unchanged. The key file may be opened only after that completed file has been saved.
