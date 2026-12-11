
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from config import CORPUS_POOL_PATH, CORPUS_STATS_PATH


import json
from datasets import load_dataset
from collections import Counter



### LOAD DATASET
ds = load_dataset("hotpotqa/hotpot_qa", "distractor")

# Counts how many paragraphs are associated with one question
lengths = Counter(len(ex["context"]["title"]) for ex in ds["train"])
print(lengths)



### CREATE AND NORMALISE A PARAGRAPH
def create_paragraph(sentences):
    # Combine individual sentences into one paragraph
    text = " ".join(s.strip() for s in sentences)

    # Remove whitespace, including non-breaking spaces
    text = " ".join(text.split())
    return text



### CREATE A PARAGRAPH EXAMPLE
ex = ds["train"][0]
titles = ex["context"]["title"]
sentences = ex["context"]["sentences"]

text = create_paragraph(sentences[0])

print(f'titles: {titles[0]}')
print(f'paragraph text:\n {text}')
print("\n\n")



### COLLECT ALL PARAGRAPHS
# Collect every paragraph from both splits & accumulate (title, text) pairs
all_paragraphs = []

for split in ["train", "validation"]:
    for ex in ds[split]:
        for title, sents in zip(
            ex["context"]["title"],
            ex["context"]["sentences"]
        ):
            text = create_paragraph(sents)
            all_paragraphs.append((title, text))

# Total paragraphs collected
print("\n\n")
print(f'Total Paragraphs Collected: {len(all_paragraphs)}')



### REMOVE DUPLICATE PARAGRAPHS
# Deduplicate using title and whitespace-normalised text
unique = list(dict.fromkeys(all_paragraphs))

print(f'Total Paragraphs after deduplication: {len(unique)}')



### SAVE TO JSON
with open(CORPUS_POOL_PATH, "w", encoding="utf-8") as f:
    for pid, (title, text) in enumerate(unique):
        f.write(json.dumps({
            "id": pid,
            "title": title,
            "text": text
        }) + "\n")

print(f"Saved pool to: {CORPUS_POOL_PATH}")



### CALCULATE & SAVE CORPUS STATS
stats = {
    "paragraphs_before_dedup": len(all_paragraphs),
    "paragraphs_after_dedup": len(unique),
}

with open(CORPUS_STATS_PATH, "w") as f:
    json.dump(stats, f, indent=2)

print(f"Saved stats to: {CORPUS_STATS_PATH}")
