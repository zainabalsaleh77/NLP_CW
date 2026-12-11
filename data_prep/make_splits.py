"""Build the two question subsets used in all experiments.

  heldout_ids.json    500 HARD questions from TRAIN (development: debugging, prompts, ablations)
  final_eval_ids.json 1,000 questions from DEV (final evaluation, run once after freezing)
  dev_ids.json        all 7,405 original Dev question IDs

Both subsets are stratified by question type (bridge / comparison), sampled
without replacement with seed 42. Paths come from config.py.
"""
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
import random
from collections import Counter

from datasets import load_dataset

from config import DEV_IDS_PATH, HELDOUT_IDS_PATH, FINAL_EVAL_IDS_PATH

SEED = 42
HELDOUT_N = 500
EVAL_N = 1000


def stratified_sample(bridge_ids, comp_ids, n, seed):
    """n IDs, split between bridge/comparison in proportion to the given pools."""
    share = len(bridge_ids) / (len(bridge_ids) + len(comp_ids))
    n_bridge = round(n * share)
    n_comp = n - n_bridge
    rng = random.Random(seed)
    ids = rng.sample(bridge_ids, n_bridge) + rng.sample(comp_ids, n_comp)  # without replacement
    return sorted(ids), share, n_bridge, n_comp


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
train, dev = ds["train"], ds["validation"]

train_ids, train_types, train_levels = list(train["id"]), list(train["type"]), list(train["level"])
dev_ids, dev_types = list(dev["id"]), list(dev["type"])

# ---- source-split checks
assert len(dev_ids) == 7405 and len(set(dev_ids)) == len(dev_ids)
assert len(set(train_ids)) == len(train_ids)
assert not (set(train_ids) & set(dev_ids)), "train and dev share IDs"

# ---- all Dev IDs
write_json(DEV_IDS_PATH, dev_ids)

# ---- development subset: hard TRAIN questions, stratified on the HARD-TRAIN type mix
hard_bridge = [i for i, t, l in zip(train_ids, train_types, train_levels) if l == "hard" and t == "bridge"]
hard_comp = [i for i, t, l in zip(train_ids, train_types, train_levels) if l == "hard" and t != "bridge"]
heldout_ids, h_share, h_nb, h_nc = stratified_sample(hard_bridge, hard_comp, HELDOUT_N, SEED)

write_json(HELDOUT_IDS_PATH, {
    "seed": SEED, "n": len(heldout_ids),
    "source_split": "train", "level": "hard",
    "hard_train_bridge_share": h_share,
    "n_bridge": h_nb, "n_comparison": h_nc,
    "method": "stratified by question type using the hard-train bridge/comparison "
              "distribution, random.Random(42).sample without replacement, IDs sorted",
    "ids": heldout_ids,
})

# ---- final evaluation subset: DEV, stratified on the Dev type mix
dev_bridge = [i for i, t in zip(dev_ids, dev_types) if t == "bridge"]
dev_comp = [i for i, t in zip(dev_ids, dev_types) if t != "bridge"]
eval_ids, d_share, d_nb, d_nc = stratified_sample(dev_bridge, dev_comp, EVAL_N, SEED)

write_json(FINAL_EVAL_IDS_PATH, {
    "seed": SEED, "n": len(eval_ids),
    "source_split": "validation",
    "dev_bridge_share": d_share,
    "n_bridge": d_nb, "n_comparison": d_nc,
    "method": "stratified by question type using the Dev bridge/comparison "
              "distribution, random.Random(42).sample without replacement, IDs sorted. "
              "Evaluated only after the methodology is frozen.",
    "ids": eval_ids,
})

# ---- validation checks
assert len(heldout_ids) == HELDOUT_N and len(set(heldout_ids)) == HELDOUT_N
assert len(eval_ids) == EVAL_N and len(set(eval_ids)) == EVAL_N
assert set(heldout_ids) <= set(train_ids), "development IDs must come from train"
assert set(eval_ids) <= set(dev_ids), "final IDs must come from Dev"
assert not (set(heldout_ids) & set(eval_ids)), "development and final sets overlap"
assert set(heldout_ids) <= set(hard_bridge) | set(hard_comp), "development IDs must be hard"
type_of = dict(zip(train_ids, train_types)) | dict(zip(dev_ids, dev_types))
assert Counter(type_of[i] for i in heldout_ids) == Counter({"bridge": h_nb, "comparison": h_nc})
assert Counter(type_of[i] for i in eval_ids) == Counter({"bridge": d_nb, "comparison": d_nc})

print(f"Dev IDs saved: {len(dev_ids)}")
print(f"Development (train, hard): {len(heldout_ids)} = {h_nb} bridge + {h_nc} comparison "
      f"(hard-train bridge share {h_share:.4f})")
print(f"Final eval (Dev): {len(eval_ids)} = {d_nb} bridge + {d_nc} comparison "
      f"(Dev bridge share {d_share:.4f})")
print("ALL CHECKS PASSED")
