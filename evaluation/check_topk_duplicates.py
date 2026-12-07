import json, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import HELDOUT_IDS_PATH
from datasets import load_dataset
from scripts.retrieval import retrieve

def norm(s):
    return re.sub(r"\s+", " ", s).strip()

ids = json.load(open(HELDOUT_IDS_PATH))["ids"]
ds = load_dataset("hotpotqa/hotpot_qa", "distractor")["train"]
text = dict(zip(ds["id"], ds["question"]))

hit, wasted = 0, 0
for q in ids:
    docs = retrieve(text[q], 10)          # 10 = what 2k methods read
    keys = [(d["title"], norm(d["text"])) for d in docs]
    extra = len(keys) - len(set(keys))
    hit += extra > 0
    wasted += extra
print(f"{hit}/{len(ids)} questions have a duplicate in the top 10 "
      f"({hit/len(ids):.1%}); {wasted} wasted slots out of {10*len(ids)}")