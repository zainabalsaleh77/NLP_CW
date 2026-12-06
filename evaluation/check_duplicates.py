import json, re, sys, os
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CORPUS_POOL_PATH

def norm(s):
    return re.sub(r"\s+", " ", s).strip()   # \s also matches the non-breaking space

seen, total = Counter(), 0
with open(CORPUS_POOL_PATH, encoding="utf-8") as f:
    for line in f:
        p = json.loads(line)
        total += 1
        seen[(p["title"], norm(p["text"]))] += 1
extra = total - len(seen)
print(f"{total} paragraphs, {len(seen)} after whitespace normalisation, "
      f"{extra} extra copies ({extra / total:.1%})")