from datasets import load_dataset
from retrieval import retrieve

ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
sample = ds["train"].select(range(10))

both_top5 = 0
both_top10 = 0
for ex in sample:
    gold = set(ex["supporting_facts"]["title"])
    top10 = [title for title, text in retrieve(ex["question"], 10)]
    top5 = set(top10[:5])
    found5 = len(gold & top5)
    found10 = len(gold & set(top10))
    both_top5 += (found5 == len(gold))
    both_top10 += (found10 == len(gold))
    print(ex["type"], "| gold found in top5:", found5, "/", len(gold), "| top10:", found10, "/", len(gold))

print("both gold in top5:", both_top5, "/ 10")
print("both gold in top10:", both_top10, "/ 10")