
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from config import CORPUS_POOL_PATH, BM25_INDEX_PATH


import json
import time
from functools import lru_cache
import bm25s
import Stemmer


### LOAD RETRIEVAL RESOURCES
@lru_cache(maxsize=1)
def load_resources():
    start_time = time.perf_counter()

    # Load the saved BM25 index
    retriever = bm25s.BM25.load(
        str(BM25_INDEX_PATH),
        mmap=True
    )

    # Initialise the same stemmer used during indexing
    stemmer = Stemmer.Stemmer("english")

    # Load the original paragraph corpus
    corpus = []
    with open(CORPUS_POOL_PATH, encoding="utf-8") as f:
        for position, line in enumerate(f):
            p = json.loads(line)

            # Verify paragraph IDs match their index positions
            if p["id"] != position:
                raise ValueError(
                    f"Paragraph ID {p['id']} does not match "
                    f"corpus position {position}."
                )

            corpus.append(p)

    if not corpus:
        raise ValueError("The paragraph corpus is empty.")

    elapsed_time = time.perf_counter() - start_time

    print(f"Total paragraphs loaded: {len(corpus)}")
    print(f"Resources loaded in {elapsed_time:.2f} seconds")

    return retriever, stemmer, corpus



### SEARCH BM25 INDEX
@lru_cache(maxsize=10000)
def search_candidates(query, candidate_k):
    retriever, stemmer, _ = load_resources()

    # Apply the same preprocessing used during indexing
    query_tokens = bm25s.tokenize(
        query,
        stopwords="en",
        stemmer=stemmer,
        return_ids=False,
        show_progress=False
    )

    # Prevent searching with a query containing no searchable terms
    if not query_tokens or not query_tokens[0]:
        raise ValueError("Query contains no searchable tokens.")

    # Retrieve ranked document IDs and relevance scores
    results, scores = retriever.retrieve(
        query_tokens,
        k=candidate_k,
        sorted=True,
        show_progress=False
    )

    # Convert NumPy values into standard Python values
    candidates = []
    for doc_id, score in zip(results[0], scores[0]):
        candidates.append((int(doc_id), float(score)))
    candidates = tuple(candidates)

    return candidates



### RETRIEVE TOP-K DOCUMENTS
def retrieve(query, k=5, exclude_ids=None):
    # Validate input
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    query = query.strip()

    # Create exclusions list
    excluded = set() if exclude_ids is None else set(exclude_ids)
    _, _, corpus = load_resources()

    # Check that excluded IDs exist within the corpus
    for doc_id in excluded:
        if not isinstance(doc_id, int) or not 0 <= doc_id < len(corpus):
            raise ValueError(f"Invalid excluded document ID: {doc_id}")

    # Ensure enough unique documents are available
    available = len(corpus) - len(excluded)
    if k > available:
        raise ValueError(f"Requested {k} documents, but only {available} are available.")

    # RETRIEVE CANDIDATES -- START THE SEARCH
    candidate_k = min(k + len(excluded), len(corpus))
    candidates = search_candidates(query, candidate_k)


    ### FILTER AND CONSTRUCT RETRIEVAL RESULTS
    documents = []
    for doc_id, score in candidates:

        # Skip previously retrieved paragraphs
        if doc_id in excluded:
            continue

        # Map index position back to the original paragraph in corpus
        p = corpus[doc_id]
        documents.append({
            "id": p["id"],
            "title": p["title"],
            "text": p["text"],
            "score": score
        })

        # Stop once the requested retrieval budget is reached
        if len(documents) == k:
            break

    if len(documents) != k:
        raise RuntimeError(
            f"Expected {k} documents, but retrieved {len(documents)}."
        )

    return documents



### QUICK RETRIEVAL TEST
# def test_retrieval():
#     query = "Fran Drescher birth date"
#     print(f"\nQuery: {query}")
#     start_time = time.perf_counter()
#     documents = retrieve(query, k=5)
#     elapsed_time = time.perf_counter() - start_time

#     for rank, doc in enumerate(documents, start=1):
#         print(f"\nRank: {rank}")
#         print(f"ID: {doc['id']}")
#         print(f"Title: {doc['title']}")
#         print(f"BM25 score: {doc['score']:.4f}")
#         print(f"Text: {doc['text'][:150]}...")

#     print(f"\nDocuments retrieved: {len(documents)}")
#     print(f"Total retrieval time: {elapsed_time:.4f} seconds")

# ### TEST DOCUMENT EXCLUSION

#     print("\nTesting document exclusion...")

#     docs1 = retrieve(query, k=5)

#     ids1 = {doc["id"] for doc in docs1}

#     docs2 = retrieve(
#         query,
#         k=5,
#         exclude_ids=ids1
#     )

#     ids2 = {doc["id"] for doc in docs2}

#     print(f"First retrieval IDs: {ids1}")
#     print(f"Second retrieval IDs: {ids2}")
#     print(f"Overlapping IDs: {ids1 & ids2}")
#     print(f"Total unique IDs: {len(ids1 | ids2)}")

#     ### TEST CACHING

#     print("\nTesting retrieval cache...")

#     search_candidates.cache_clear()

#     start = time.perf_counter()
#     retrieve(query, k=5)
#     print(f"Uncached: {time.perf_counter() - start:.6f}s")

#     start = time.perf_counter()
#     retrieve(query, k=5)
#     print(f"Cached: {time.perf_counter() - start:.6f}s")

#     print(search_candidates.cache_info())



# if __name__ == "__main__":
#     test_retrieval()
