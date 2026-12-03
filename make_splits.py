import json
import random
from collections import Counter
from datasets import load_dataset

ds = load_dataset("hotpotqa/hotpot_qa", "distractor")

dev_ids = list(ds["validation"]["id"])
print(len(dev_ids))          
print(len(set(dev_ids)))     

with open("dev_ids.json", "w") as f:
    json.dump(dev_ids, f)

type_counts = Counter(ds["validation"]["type"])
print(type_counts)

dev_bridge_share = type_counts["bridge"] / 7405
print(dev_bridge_share)

hard = ds["train"].filter(lambda ex: ex["level"] == "hard")
print(len(hard))

#=====split the hard questions into two ID lists=======
bridge_ids = []
comp_ids = []
for ex in hard:
    if ex["type"] == "bridge":
        bridge_ids.append(ex["id"])
    else:
        comp_ids.append(ex["id"])
print(len(bridge_ids), len(comp_ids))

#=====work out how many of each to pick======
n_bridge = round(500 * dev_bridge_share)
n_comp = 500 - n_bridge
print(n_bridge, n_comp)

#=====randomly sample the IDs======
SEED = 42
rng = random.Random(SEED)
picked_bridge = rng.sample(bridge_ids, n_bridge)
picked_comp = rng.sample(comp_ids, n_comp)
heldout_ids = sorted(picked_bridge + picked_comp)
print(len(heldout_ids))

#===== Save the heldout IDs to a JSON file =====
out = {
    "seed": SEED,
    "n": len(heldout_ids),
    "dev_bridge_share": dev_bridge_share,
    "n_bridge": n_bridge,
    "n_comparison": n_comp,
    "ids": heldout_ids,
}
with open("heldout_ids.json", "w") as f:
    json.dump(out, f, indent=2)

#===== Check the heldout IDs =====
print(len(set(heldout_ids)) == 500)                 
print(len(set(heldout_ids) & set(dev_ids)) == 0)    
hard_by_id = {ex["id"]: ex for ex in hard}
print(all(hard_by_id[i]["level"] == "hard" for i in heldout_ids))
bridge_count = sum(hard_by_id[i]["type"] == "bridge" for i in heldout_ids)
print(bridge_count)    

EVAL_N = 1000

dev_bridge_ids = [ex["id"] for ex in ds["validation"] if ex["type"] == "bridge"]
dev_comp_ids   = [ex["id"] for ex in ds["validation"] if ex["type"] != "bridge"]

n_eval_bridge = round(EVAL_N * dev_bridge_share)   # 799
n_eval_comp   = EVAL_N - n_eval_bridge             # 201

rng_eval = random.Random(SEED)
eval_ids = sorted(
    rng_eval.sample(dev_bridge_ids, n_eval_bridge)
    + rng_eval.sample(dev_comp_ids, n_eval_comp)
)

with open("final_eval_ids.json", "w") as f:
    json.dump({
        "seed": SEED, "n": len(eval_ids),
        "n_bridge": n_eval_bridge, "n_comparison": n_eval_comp,
        "note": "Stratified random sample of Dev, matching Dev bridge/comparison share. Frozen before final run.",
        "ids": eval_ids,
    }, f)

assert len(eval_ids) == 1000
assert set(eval_ids) <= set(dev_ids)
assert not (set(eval_ids) & set(heldout_ids))
print("final_eval_ids.json OK:", n_eval_bridge, "bridge,", n_eval_comp, "comparison")