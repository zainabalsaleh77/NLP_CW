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