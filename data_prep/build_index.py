from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from config import CORPUS_POOL_PATH, BM25_INDEX_PATH


import json
import time
import bm25s
import Stemmer


def build_index():

    start_time = time.perf_counter()

    ### LOAD PARAGRAPH CORPUS
    corpus = []

    with open(CORPUS_POOL_PATH, encoding="utf-8") as f:
        for position, line in enumerate(f):
            p = json.loads(line)

            # Ensure paragraph IDs match their index positions
            if p["id"] != position:
                raise ValueError(f"Paragraph ID {p['id']} does not match corpus position {position}.")

            corpus.append(p["title"] + ". " + p["text"])
    print(f"Total paragraphs loaded: {len(corpus)}")

    # example doc loaded in corpus
    print("\nExample document:")
    print(corpus[0][:200])


    ### TOKENISE CORPUS
    stemmer = Stemmer.Stemmer("english")

    corpus_tokens = bm25s.tokenize(
        corpus,
        stopwords="en",
        stemmer=stemmer
    )


    ### BUILD INDEX
    # initialise bm25
    retriever = bm25s.BM25(
        method="lucene",
        k1=1.5,
        b=0.75
    )

    retriever.index(corpus_tokens)
    # 1. Constructs the vocabulary.
    # 2. Determines term frequencies.
    # 3. Determines document frequencies.
    # 4. Calculates IDF weights.
    # 5. Calculates document lengths and average document length.
    # 6. Precomputes term-level BM25 scoring information.
    # 7. Stores it in an efficient sparse representation.


    ### SAVE INDEX
    retriever.save(BM25_INDEX_PATH)


    ### COMPLETION STATISTICS FOR INDEXING
    elapsed_time = time.perf_counter() - start_time

    print("\nIndex built successfully!")
    print(f"Total documents indexed: {len(corpus)}")
    print(f"Total execution time: {elapsed_time:.2f} seconds")


if __name__ == "__main__":
    build_index()
