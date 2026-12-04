
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


import json
import random
import argparse
import time

from datasets import load_dataset
from scripts.retrieval import retrieve, search_candidates



### RETRIEVAL TESTS
def test_functionality():
    print("\n### FUNCTIONAL RETRIEVAL TESTS")
    
    query = "Fran Drescher birth date"
    documents = retrieve(query, k=5)

    # TEST 1: correct number of documents
    assert len(documents) == 5
    print("PASS: Correct retrieval budget")


    # TEST 2: correct document fields
    for doc in documents:
        assert {"id", "title", "text", "score"} <= set(doc.keys())
    print("PASS: Correct document structure")


    # TEST 3: unique document IDs
    ids = [doc["id"] for doc in documents]
    assert len(ids) == len(set(ids))
    print("PASS: Unique document IDs")


    # TEST 4: descending relevance scores
    scores = [doc["score"] for doc in documents]
    assert scores == sorted(scores, reverse=True)
    print("PASS: Correct ranking order")


    # TEST 5: document exclusion
    new_documents = retrieve(
        query,
        k=5,
        exclude_ids=ids
    )
    old_ids = set(ids)
    new_ids = {doc["id"] for doc in new_documents}

    assert len(new_documents) == 5
    assert len(new_ids) == 5
    assert not old_ids.intersection(new_ids)
    assert len(old_ids.union(new_ids)) == 10
    print("PASS: Document exclusion")


    # TEST 6: different retrieval budgets
    for k in [3, 5, 10]:
        docs = retrieve(query, k=k)
        assert len(docs) == k
        assert len({doc["id"] for doc in docs}) == k
    print("PASS: Configurable retrieval budget")


    # TEST 7: JSON serialisation
    json.dumps(documents)
    print("PASS: JSON serialisation")


    # TEST 8: invalid inputs
    invalid_inputs = [
        ("", 5),
        ("   ", 5),
        (query, 0),
        (query, -1),
        (query, 2.5)
    ]

    for invalid_query, invalid_k in invalid_inputs:
        try:
            retrieve(invalid_query, k=invalid_k)
        except ValueError:
            continue
        raise AssertionError(
            "Expected ValueError for invalid input."
        )
    print("PASS: Invalid input handling")


    # TEST 9: caching
    search_candidates.cache_clear()

    first = retrieve(query, k=5)
    second = retrieve(query, k=5)
    assert first == second

    cache_stats = search_candidates.cache_info()
    assert cache_stats.hits == 1
    assert cache_stats.misses == 1

    print("PASS: Retrieval caching")
    print("\nAll 9 functional tests passed!")



### LOAD DEVELOPMENT QUESTIONS

def load_debug_questions(heldout_ids_path):
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")

    # Load the existing held-out training IDs
    with open(heldout_ids_path, encoding="utf-8") as f:
        split_data = json.load(f)

    development_ids = set(split_data["ids"])
    bridge_questions = []
    comparison_questions = []

    # Select questions only from the development subset
    for ex in ds["train"]:
        if ex["id"] not in development_ids:
            continue
        if ex["type"] == "bridge":
            bridge_questions.append(ex)
        elif ex["type"] == "comparison":
            comparison_questions.append(ex)

    # Reproducible balanced debug sample
    rng = random.Random(42)
    sample = (
        rng.sample(bridge_questions, 5)
        + rng.sample(comparison_questions, 5)
    )
    return sample



### CALCULATE RETRIEVAL METRICS
def calculate_metrics(gold_titles, documents):
    gold = set(gold_titles)

    retrieved = {
        doc["title"] for doc in documents
    }

    if not gold:
        raise ValueError("Question has no gold supporting titles.")

    # Identify retrieved gold document titles
    found = gold.intersection(retrieved)

    # Proportion of required supporting titles retrieved
    recall = len(found) / len(gold)

    # Whether all required supporting titles were retrieved
    all_support = int(gold.issubset(retrieved))

    return {
        "gold_found": len(found),
        "gold_total": len(gold),
        "recall": recall,
        "all_support": all_support,
        "missing_titles": sorted(gold - retrieved)
    }



### RETRIEVAL QUALITY DIAGNOSTIC
def test_retrieval_quality(sample):
    print("\n### RETRIEVAL QUALITY DIAGNOSTIC")

    results = []
    search_candidates.cache_clear()

    for i, ex in enumerate(sample, start=1):
        question = ex["question"]
        question_type = ex["type"]
        gold_titles = ex["supporting_facts"]["title"]

        print(f"\nQuestion {i}: {question}")
        print(f"Type: {question_type}")
        print(f"Gold titles: {gold_titles}")

        for k in [5, 10]:
            start = time.perf_counter()
            documents = retrieve(question, k=k)
            elapsed = time.perf_counter() - start
            metrics = calculate_metrics(
                gold_titles,
                documents
            )

            results.append({
                "question_id": ex["id"],
                "question_type": question_type,
                "k": k,
                "runtime": elapsed,
                **metrics
            })

            print(
                f"Top-{k}: "
                f"{metrics['gold_found']}/"
                f"{metrics['gold_total']} gold titles found"
            )

            print(f"Missing titles: {metrics['missing_titles']}")

    return results



### SUMMARISE RETRIEVAL METRICS
def print_summary(results):
    print("\n### RETRIEVAL SUMMARY")
    for group in ["overall", "bridge", "comparison"]:
        print(f"\nQuestion type: {group}")
        for k in [5, 10]:
            selected = [
                r for r in results
                if r["k"] == k
                and (
                    group == "overall"
                    or r["question_type"] == group
                )
            ]

            n = len(selected)

            if n == 0:
                continue

            mean_recall = (
                sum(r["recall"] for r in selected) / n
            )

            all_support_rate = (
                sum(r["all_support"] for r in selected) / n
            )

            mean_runtime = (
                sum(r["runtime"] for r in selected) / n
            )

            print(f"\nk = {k} | Questions = {n}")
            print(f"Supporting-document recall: {mean_recall:.2%}")
            print(f"All-support retrieval rate: {all_support_rate:.2%}")
            print(f"Mean retrieval time: {mean_runtime:.4f}s")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--heldout",
        required=True,
        type=Path,
        help="Path to heldout_ids.json"
    )

    args = parser.parse_args()
    test_functionality()

    sample = load_debug_questions(args.heldout)
    results = test_retrieval_quality(sample)
    print_summary(results)
