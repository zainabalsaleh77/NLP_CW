import json
from datasets import load_dataset
from pathlib import Path
from datasets import load_dataset

### FILE PATHS
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CORPUS_POOL_PATH = OUTPUT_DIR / "corpus_pool.jsonl"
CORPUS_STATS_PATH = OUTPUT_DIR / "corpus_pool_stats.json"


### LOAD DATASET
ds = load_dataset("hotpotqa/hotpot_qa", "distractor")

# counts how many paragraphs are associated with one question
from collections import Counter
lengths = Counter(len(ex["context"]["title"]) for ex in ds["train"])
print(lengths)



### CREATE A PARAGRAPH
# create a paragraph using the first example as a test
ex = ds["train"][0]
titles = ex["context"]["title"]
sentences = ex["context"]["sentences"]
text = " ".join(s.strip() for s in sentences[0])
print(f'titles: {titles[0]}')
print(f'paragraph text:\n {text}')
print("\n\n")



### COLLECT ALL PARAGRAPHS
# Collect every paragraph from both splits & accumulate (title, text) pairs
all_paragraphs = []
for split in ["train", "validation"]:
    for ex in ds[split]:
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            text = " ".join(s.strip() for s in sents)
            all_paragraphs.append((title, text))

# Total paragraphs collected, roughly 10 per question across ~98k questions, so close to a million
print("\n\n")
print(f'Total Paragraphs Collected: {len(all_paragraphs)}')



### REMOVE DUPLICATE PARAGRAPHS
unique = list(dict.fromkeys(all_paragraphs))
print(f'Total Paragraphs after deduplication: {len(unique)}')



### SAVE TO JSON
with open(CORPUS_POOL_PATH, "w", encoding="utf-8") as f:
    for pid, (title, text) in enumerate(unique):
        f.write(json.dumps({"id": pid, "title": title, "text": text}) + "\n")
print(f"Saved pool to: {CORPUS_POOL_PATH}")



### CALCULATE & SAVE CORPUS STATS
stats = {
    "paragraphs_before_dedup": len(all_paragraphs),
    "paragraphs_after_dedup": len(unique),
}
with open(CORPUS_STATS_PATH, "w") as f:
    json.dump(stats, f, indent=2)
print(f"Saved stats to: {CORPUS_STATS_PATH}")