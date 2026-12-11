import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import Counter, defaultdict
from datasets import load_dataset
from scripts.retrieval import retrieve

ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
dev = ds["train"]
print(Counter(dev["level"]))

N_PER_LEVEL = 300
K = 5
rng = random.Random(42)

by_level = defaultdict(list)
for ex in dev:
    by_level[ex["level"]].append(ex)

for level in ["easy", "medium", "hard"]:
    sample = rng.sample(by_level[level], min(N_PER_LEVEL, len(by_level[level])))
    recall, all_found = 0, 0
    for ex in sample:
        gold = set(ex["supporting_facts"]["title"])
        got =  {d["title"] for d in retrieve(ex["question"], K)}
        recall += len(gold & got) / len(gold)
        all_found += gold <= got
    n = len(sample)
    print(level, "n =", n, "recall@5 =", round(recall / n, 3), "all-found =", round(all_found / n, 3))