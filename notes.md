# Part A notes

## Corpus
- Source: HotpotQA distractor (Hugging Face), train + validation
- Paragraphs before dedup: 973,367
- Paragraphs after dedup (title + text): 509,300
- Text: sentences joined with single spaces

## Index
- Library: bm25s
- Indexed string: title + ". " + text
- Stopwords: "en"
- Stemmer: English (PyStemmer)
- BM25 parameters: library defaults

## Splits
- Held-out: 500 hard train questions (400 bridge, 100 comparison), seed 42
- Dev bridge share: 0.7992 (5918 bridge, 1487 comparison, 7405 total)
- Dev IDs: 7,405
- Dev IDs: 7,405

@"

## Retrieval difficulty check (hard vs medium vs easy)
Setup: 300 questions per level sampled from train, seed 42, BM25 k=5, titles only,
run on the deduplicated pool (507,494 paragraphs).

| Level | recall@5 | all gold found |
|---|---|---|
| easy | 0.738 | 0.530 |
| medium | 0.647 | 0.360 |
| hard | 0.650 | 0.363 |

- All 7,405 Dev questions are labelled hard, so hard train questions match the final evaluation set.
- Easy questions are clearly easier to retrieve for. Medium and hard are the same (sampling error about +/-0.03).

## Corpus
- Pool: 507,494 paragraphs after whitespace-normalised deduplication
  (973,367 collected, 509,300 after exact deduplication, 1,806 near-duplicate copies removed).
- Before the fix, 35/500 development questions (7%) had a duplicate paragraph in their top 10,
  wasting 43 of 5,000 retrieval slots (0.9%). After the fix: 0.

## Question subsets (seed 42, sampled without replacement)
- Development: 500 hard train questions, 398 bridge + 102 comparison
  (stratified on the hard-train type mix). File: data/heldout_ids.json
- Final evaluation: 1,000 Dev questions, 799 bridge + 201 comparison
  (stratified on the Dev type mix). File: data/final_eval_ids.json. Frozen; evaluated once.

  | Run | EM | F1 | recall | all gold found | tokens/q |
|---|---|---|---|---|---|
| B-k (k=5) | 0.376 | 0.485 | 0.646 | 0.388 | 683 |
| B-2k (k=5) | 0.404 | 0.509 | 0.717 | 0.492 | 1,284 |
| E2 (k=5) | 0.452 | 0.576 | 0.833 | 0.716 | 2,203 |
| E3 (k=5) | 0.460 | 0.579 | 0.831 | 0.720 | 2,204 |
| E4 gap_only (k=5) | 0.458 | 0.570 | 0.811 | 0.676 | 2,365 |
| E4 gap_plus_question (k=5) | 0.448 | 0.566 | 0.820 | 0.686 | 2,389 |
| E3 k=3 | 0.452 | 0.562 | 0.769 | 0.630 | 1,516 |
| E3 k=10 | 0.488 | 0.604 | 0.889 | 0.808 | 4,010 |

## Pre-registered hypotheses (final evaluation, 1,000 Dev questions)
Test: paired bootstrap on EM and F1, 95% CI, two-sided, baseline listed first.
- H1: E2, E3 and E4 each beat B-2k (same 2k paragraph budget). Development result: +4.8 to +5.6 EM.
- H2: E4 (type-aware) does not significantly beat E3. Development result: -0.2 EM.
- H3: adding the question to the follow-up query (gap_plus_question) does not help E4.
- Cost is reported as tokens per extra correct answer, not tested.

@"

## Frozen methodology
Code, prompts and config frozen at commit 6744d4e8a0b52ebe35e46969e8f670e9c0bdc0ce (git tag ``frozen-methodology``).
Final runs made from this state with ``--split final``, once per configuration.
Model mistral-small-2603, temperature 0.0, seed 42 (set in config.py).
"@ | Add-Content notes.md
