import json
import os
import atexit
import bm25s
import Stemmer
import os
BASE = os.path.dirname(os.path.abspath(__file__))

# --- load the search index and the paragraph pool ---
stemmer = Stemmer.Stemmer("english")
retriever = bm25s.BM25.load(os.path.join(BASE, "bm25_index"))

titles = []
texts = []
with open(os.path.join(BASE, "pool.jsonl"), encoding="utf-8") as f:
    for line in f:
        p = json.loads(line)
        titles.append(p["title"])
        texts.append(p["text"])

# --- the cache of past searches ---
CACHE_FILE = os.path.join(BASE, "retrieval_cache.json")
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, encoding="utf-8") as f:
        cache = json.load(f)
else:
    cache = {}

def save_cache():
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f)

atexit.register(save_cache)

# --- the search function ---
def retrieve(query, k):
    key = f"{k}|{query}"
    if key not in cache:
        q_tokens = bm25s.tokenize(query, stopwords="en", stemmer=stemmer, show_progress=False)
        results, scores = retriever.retrieve(q_tokens, k=k, show_progress=False)
        cache[key] = [int(i) for i in results[0]]
    return [(titles[i], texts[i]) for i in cache[key]]

# --- quick test ---
if __name__ == "__main__":
    for title, text in retrieve("Fran Drescher birth date", 5):
        print(title, "|", text[:100])