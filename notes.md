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
Setup: 300 questions per level sampled from train, seed 42, BM25 k=5, titles only.

| Level | recall@5 | all gold found |
|---|---|---|
| easy | 0.737 | 0.527 |
| medium | 0.647 | 0.360 |
| hard | 0.648 | 0.360 |

- All 7,405 Dev questions are labelled hard, so hard train questions match the final evaluation set.
- Easy questions are clearly easier to retrieve for. Medium and hard are the same (sampling error about +/-0.03).
"@ | Add-Content notes.md