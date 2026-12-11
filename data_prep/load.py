from datasets import load_dataset

ds = load_dataset("hotpotqa/hotpot_qa", "distractor")

print(ds)
print(ds["train"][0])

