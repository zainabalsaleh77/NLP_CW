#===== setup and joining one paragraph =====
import json
from datasets import load_dataset

ds = load_dataset("hotpotqa/hotpot_qa", "distractor")

from collections import Counter
lengths = Counter(len(ex["context"]["title"]) for ex in ds["train"])
print(lengths)

ex = ds["train"][0]
titles = ex["context"]["title"]
sentences = ex["context"]["sentences"]
text = " ".join(s.strip() for s in sentences[0])
print(titles[0])
print(text)

#===== collect every paragraph from both splits=======
all_paragraphs = []
for split in ["train", "validation"]:
    for ex in ds[split]:
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            text = " ".join(s.strip() for s in sents)
            all_paragraphs.append((title, text))

print(len(all_paragraphs))

#===== remove duplicates =======
unique = list(dict.fromkeys(all_paragraphs))
print(len(unique))

#====== save to jsonl ======
with open("pool.jsonl", "w", encoding="utf-8") as f:
    for title, text in unique:
        f.write(json.dumps({"title": title, "text": text}) + "\n")

stats = {
    "paragraphs_before_dedup": len(all_paragraphs),
    "paragraphs_after_dedup": len(unique),
}
with open("pool_stats.json", "w") as f:
    json.dump(stats, f, indent=2)