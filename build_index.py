import json
import bm25s
import Stemmer
import os
import atexit

CACHE_FILE = "retrieval_cache.json"
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, encoding="utf-8") as f:
        cache = json.load(f)
else:
    cache = {}

def save_cache():
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f)

atexit.register(save_cache)

titles = []
corpus = []
with open("pool.jsonl", encoding="utf-8") as f:
    for line in f:
        p = json.loads(line)
        titles.append(p["title"])
        corpus.append(p["title"] + ". " + p["text"])

print(len(corpus))   # should be 509300
print(corpus[0][:200])

stemmer = Stemmer.Stemmer("english")
corpus_tokens = bm25s.tokenize(corpus, stopwords="en", stemmer=stemmer)

retriever = bm25s.BM25()
retriever.index(corpus_tokens)
retriever.save("bm25_index")