
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from config import (
    DEFAULT_K,
    STANDARD_METHODS,
    ITERATIVE_METHODS
)
from scripts.pipeline import (
    run_pipeline,
    construct_queries,
    retrieve_new_documents
)
from scripts.retrieval import (
    load_resources,
    search_candidates
)
from scripts.llm import get_client

import json
from unittest.mock import patch



### TEST QUESTIONS
QUESTIONS = [
    {
        "type": "bridge",
        "question": (
            "A Ham in a Role is a Looney Tunes short "
            "that draws heavily from a tragedy about "
            "two young star-crossed what?"
        ),
        "gold_titles": [
            "A Ham in a Role",
            "Romeo and Juliet"
        ]
    },
    {
        "type": "comparison",
        "question": (
            "Which of these filmmakers is younger? "
            "Géza von Cziffra or John Sayles?"
        ),
        "gold_titles": [
            "Géza von Cziffra",
            "John Sayles"
        ]
    }
]



### TEST QUERY CONSTRUCTION
def test_query_construction():
    question = "Which filmmaker is younger?"
    queries = ["John Sayles birth year"]

    # Test gap-only strategy
    assert construct_queries(
        question,
        queries,
        "gap_only"
    ) == ["John Sayles birth year"]

    # Test gap-plus-question strategy
    assert construct_queries(
        question,
        queries,
        "gap_plus_question"
    ) == [
        "John Sayles birth year Which filmmaker is younger?"
    ]

    # Ensure fallback question is not duplicated
    assert construct_queries(
        question,
        [question],
        "gap_plus_question"
    ) == [question]

    print("PASS: Query construction strategies")



### MOCK RETRIEVAL FUNCTION
def fake_retrieve(query, k, exclude_ids=None):
    excluded = set(exclude_ids or [])

    available = [
        {"id": i}
        for i in range(100)
        if i not in excluded
    ]

    return available[:k]



### TEST MULTIPLE FOLLOW-UP QUERIES
def test_multiple_queries():
    initial_documents = [
        {"id": i} for i in range(5)
    ]

    queries = [
        "Actor A birth date",
        "Actor B birth date"
    ]

    with patch(
        "scripts.pipeline.retrieve",
        side_effect=fake_retrieve
    ) as mock_retrieval:

        documents, used_queries, retrieval_calls = (
            retrieve_new_documents(
                question="Which actor is older?",
                queries=queries,
                round_1_documents=initial_documents,
                k=5
            )
        )

        # Verify two retrieval calls
        assert mock_retrieval.call_count == 2

        # Verify allocation of three and two documents
        assert mock_retrieval.call_args_list[0].kwargs["k"] == 3
        assert mock_retrieval.call_args_list[1].kwargs["k"] == 2

    # Verify second-round evidence budget
    assert len(documents) == 5

    # Verify unique documents across both rounds
    combined = initial_documents + documents
    combined_ids = {doc["id"] for doc in combined}

    assert len(combined_ids) == 10

    assert used_queries == queries
    assert retrieval_calls == 2

    print("PASS: Multiple queries and document exclusion")



### TEST CONFIGURABLE RETRIEVAL BUDGET
def test_retrieval_budgets():
    queries = ["First query", "Second query"]

    with patch(
        "scripts.pipeline.retrieve",
        side_effect=fake_retrieve
    ):

        for k in [1, 3, 5, 10]:

            initial_documents = [
                {"id": i} for i in range(k)
            ]

            documents, used_queries, retrieval_calls = (
                retrieve_new_documents(
                    question="Example question",
                    queries=queries,
                    round_1_documents=initial_documents,
                    k=k
                )
            )

            assert len(documents) == k

            combined = initial_documents + documents

            assert len(combined) == 2 * k

            assert len({
                doc["id"] for doc in combined
            }) == 2 * k

            assert len(used_queries) == min(2, k)
            assert retrieval_calls == min(2, k)

    print("PASS: Configurable retrieval budgets")



### TEST RETRIEVAL FALLBACK
def test_retrieval_fallback():
    question = "When was the author born?"

    initial_documents = [
        {"id": i} for i in range(5)
    ]

    # Simulate a failed retrieval followed by success
    responses = [
        ValueError("Query contains no searchable tokens."),
        [{"id": i} for i in range(5, 10)]
    ]

    with patch(
        "scripts.pipeline.retrieve",
        side_effect=responses
    ) as mock_retrieval:

        documents, used_queries, retrieval_calls = (
            retrieve_new_documents(
                question=question,
                queries=["..."],
                round_1_documents=initial_documents,
                k=5
            )
        )

        assert mock_retrieval.call_count == 2

        # Verify the second attempt used the original question
        assert (
            mock_retrieval.call_args_list[1].kwargs["query"]
            == question
        )

    assert len(documents) == 5
    assert used_queries == [question]
    assert retrieval_calls == 2

    combined = initial_documents + documents

    assert len({
        doc["id"] for doc in combined
    }) == 10

    print("PASS: Retrieval fallback handling")



### TEST INVALID PIPELINE INPUTS
def test_invalid_inputs():
    invalid_cases = [
        ("", "B-k", 5, "gap_only"),
        ("Test question", "B-k", 0, "gap_only"),
        ("Test question", "B-k", True, "gap_only"),
        ("Test question", "E5", 5, "gap_only"),
        ("Test question", "E4", 5, "invalid_strategy")
    ]

    for question, method, k, strategy in invalid_cases:

        try:
            run_pipeline(
                question=question,
                method=method,
                k=k,
                query_strategy=strategy
            )

        except ValueError:
            continue

        raise AssertionError("Expected ValueError.")

    print("PASS: Invalid pipeline inputs rejected")



### VERIFY PIPELINE RESULT
def verify_result(result, method, k):
    assert result["method"] == method
    assert result["k"] == k


    ### CHECK EVIDENCE BUDGET
    round_1 = result["round_1_documents"]
    round_2 = result["round_2_documents"]

    combined = round_1 + round_2

    expected_total = k if method == "B-k" else 2 * k

    assert len(combined) == expected_total

    # Check unique paragraph IDs
    combined_ids = {
        doc["id"] for doc in combined
    }

    assert len(combined_ids) == expected_total


    ### CHECK STANDARD RAG
    if method in STANDARD_METHODS:

        assert len(round_1) == expected_total
        assert round_2 == []

        assert result["gap_information"] is None
        assert result["predicted_question_type"] is None
        assert result["follow_up_queries"] == []

        assert result["retrieval_rounds"] == 1
        assert result["retrieval_calls"] == 1
        assert result["api_calls"] == 1


    ### CHECK ITERATIVE RAG
    else:

        assert len(round_1) == k
        assert len(round_2) == k

        assert result["raw_gap_output"]
        assert result["follow_up_queries"]

        assert result["retrieval_rounds"] == 2
        assert result["api_calls"] == 2

        # Includes possible failed retrieval attempts
        assert result["retrieval_calls"] >= (
            1 + len(result["follow_up_queries"])
        )

        assert result["query_strategy"] == "gap_only"

        # Check gap parsing
        if result["gap_fallback_used"]:
            assert result["gap_fallback_reason"] is not None
        else:
            assert result["gap_information"] is not None

        # E2 and E3 do not classify questions
        if method in ("E2", "E3"):
            assert result["predicted_question_type"] is None
            assert len(result["follow_up_queries"]) == 1

        # E4 predicts question type
        elif not result["gap_fallback_used"]:
            assert result["predicted_question_type"] in (
                "bridge", "comparison"
            )

            if result["predicted_question_type"] == "bridge":
                assert len(result["follow_up_queries"]) == 1
            else:
                assert 1 <= len(result["follow_up_queries"]) <= 2


    ### CHECK ANSWER
    assert isinstance(result["answer"], str)
    assert result["answer"].strip()


    ### CHECK TOKEN USAGE
    assert result["input_tokens"] > 0
    assert result["output_tokens"] > 0

    assert result["total_tokens"] == (
        result["input_tokens"] + result["output_tokens"]
    )


    ### CHECK RUNTIME
    assert result["retrieval_time_seconds"] >= 0
    assert result["llm_time_seconds"] > 0

    assert result["runtime_seconds"] >= (
        result["llm_time_seconds"]
        + result["retrieval_time_seconds"]
    )


    ### CHECK JSON SERIALISATION
    json.dumps(result)

    print("PASS: All pipeline assertions")



### PRINT RETRIEVED DOCUMENTS
def print_documents(documents, gold_titles):
    for i, doc in enumerate(documents, start=1):

        marker = "[GOLD]" if doc["title"] in gold_titles else ""

        print(f"{i}. {doc['title']} {marker}")



### PRINT PIPELINE RESULT
def print_result(result, gold_titles):
    print(f"\n--- {result['method']} ---")

    print(f"Answer: {result['answer']}")
    print(f"Model: {result['model']}")
    print(f"Answer finish reason: {result['answer_finish_reason']}")

    round_1 = result["round_1_documents"]
    round_2 = result["round_2_documents"]

    gold = set(gold_titles)


    ### ROUND 1 DOCUMENTS
    print("\nRound 1 documents:")
    print_documents(round_1, gold)

    round_1_titles = {
        doc["title"] for doc in round_1
    }

    print(
        f"\nRound 1 gold titles: "
        f"{len(gold & round_1_titles)}/{len(gold)}"
    )


    ### GAP INFORMATION AND ROUND 2 DOCUMENTS
    if result["method"] in ITERATIVE_METHODS:

        print(
            f"\nPredicted type: "
            f"{result['predicted_question_type']}"
        )

        print("\nGap information:")

        print(json.dumps(
            result["gap_information"],
            indent=2,
            ensure_ascii=False
        ))

        print(
            f"\nFollow-up queries: "
            f"{result['follow_up_queries']}"
        )

        print(
            f"Gap fallback used: "
            f"{result['gap_fallback_used']}"
        )

        if result["gap_fallback_used"]:
            print(
                f"Fallback reason: "
                f"{result['gap_fallback_reason']}"
            )

        print("\nRound 2 documents:")
        print_documents(round_2, gold)


    ### COMBINED DOCUMENT COVERAGE
    combined_titles = {
        doc["title"]
        for doc in round_1 + round_2
    }

    found = gold & combined_titles

    print(f"\nFinal gold titles: {len(found)}/{len(gold)}")
    print(f"Missing titles: {sorted(gold - combined_titles)}")


    ### COMPUTATIONAL STATISTICS
    print(f"\nRetrieval rounds: {result['retrieval_rounds']}")
    print(f"Retrieval calls: {result['retrieval_calls']}")
    print(f"LLM calls: {result['api_calls']}")

    print(f"Input tokens: {result['input_tokens']}")
    print(f"Output tokens: {result['output_tokens']}")
    print(f"Total tokens: {result['total_tokens']}")

    print(
        f"Retrieval time: "
        f"{result['retrieval_time_seconds']:.4f}s"
    )

    print(
        f"LLM time: "
        f"{result['llm_time_seconds']:.4f}s"
    )

    print(
        f"Total runtime: "
        f"{result['runtime_seconds']:.4f}s"
    )



### TEST ALL FIVE METHODS
def test_all_methods():
    print("\n### LIVE PIPELINE TESTS")

    methods = STANDARD_METHODS + ITERATIVE_METHODS

    for example in QUESTIONS:

        question = example["question"]

        print("\n" + "=" * 60)
        print(f"Question: {question}")
        print(f"Gold type: {example['type']}")
        print(f"Gold titles: {example['gold_titles']}")

        initial_ids = None

        for method in methods:

            # Clear retrieval cache between methods
            search_candidates.cache_clear()

            result = run_pipeline(
                question=question,
                method=method,
                k=DEFAULT_K,
                query_strategy="gap_only"
            )

            print_result(
                result,
                example["gold_titles"]
            )

            verify_result(
                result,
                method,
                DEFAULT_K
            )


            ### CHECK IDENTICAL INITIAL EVIDENCE
            current_ids = [
                doc["id"]
                for doc in result["round_1_documents"]
            ]

            if method == "B-k":
                initial_ids = current_ids

            elif method in ITERATIVE_METHODS:
                assert current_ids == initial_ids

                print("PASS: Initial evidence matches B-k")

    print("\nAll five experimental methods passed!")



if __name__ == "__main__":

    print("\n### PIPELINE FUNCTIONAL TESTS")

    test_query_construction()
    test_multiple_queries()
    test_retrieval_budgets()
    test_retrieval_fallback()
    test_invalid_inputs()

    print("\nAll functional pipeline tests passed!")


    ### PRELOAD RESOURCES
    load_resources()
    get_client()


    ### LIVE INTEGRATION TESTS
    test_all_methods()
