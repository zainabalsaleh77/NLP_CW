from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.gap import (
    followup_queries,
    parse_free_text_gap,
    parse_structured_gap,
    parse_type_aware_gap,
    identify_gap
)

from scripts.retrieval import retrieve, load_resources
from config import DEFAULT_K, ITERATIVE_METHODS
import json
from unittest.mock import patch



### TEST QUERY NORMALISATION

def test_query_normalisation():

    assert followup_queries(" John  Sayles ") == [
        "John Sayles"
    ]

    assert followup_queries(
        ["Actor A birth date", "Actor B birth date"],
        max_queries=2
    ) == [
        "Actor A birth date",
        "Actor B birth date"
    ]

    assert followup_queries(
        ["same query", "same query"],
        max_queries=2
    ) == ["same query"]

    print("PASS: Query normalisation")



### TEST E2 PARSER

def test_e2_parser():

    raw_output = (
        "The filmmaker's birth date is missing.\n\n"
        "QUERY: John Sayles birth date"
    )

    result = parse_free_text_gap(raw_output)

    assert result["gap_information"] == (
        "The filmmaker's birth date is missing."
    )

    assert result["queries"] == [
        "John Sayles birth date"
    ]

    assert result["predicted_type"] is None

    print("PASS: E2 free-text parser")



### TEST E3 PARSER

def test_e3_parser():

    gap = {
        "known_information": "John Sayles is a filmmaker.",
        "missing_information": "Date of birth",
        "target_entity": "John Sayles",
        "retrieval_query": "John Sayles birth date"
    }

    # Include Markdown code fences to test cleanup
    raw_output = (
        "```json\n"
        + json.dumps(gap)
        + "\n```"
    )

    result = parse_structured_gap(raw_output)

    assert result["gap_information"] == gap

    assert result["queries"] == [
        "John Sayles birth date"
    ]

    assert result["predicted_type"] is None

    print("PASS: E3 structured parser")



### TEST E4 BRIDGE PARSER

def test_e4_bridge_parser():

    gap = {
        "question_type": "bridge",
        "starting_entity": "Peter Marc Jacobson",
        "intermediate_entity": "Fran Drescher",
        "missing_attribute": "Birth year",
        "retrieval_query": "Fran Drescher birth year"
    }

    result = parse_type_aware_gap(json.dumps(gap))

    assert result["predicted_type"] == "bridge"

    assert result["queries"] == [
        "Fran Drescher birth year"
    ]

    assert result["gap_information"] == gap

    print("PASS: E4 bridge parser")



### TEST E4 COMPARISON PARSER

def test_e4_comparison_parser():

    gap = {
        "question_type": "comparison",
        "entity_a": "Actor A",
        "entity_b": "Actor B",
        "comparison_attribute": "Birth date",
        "known_value_a": None,
        "known_value_b": None,
        "comparison_operation": "Older",
        "retrieval_query": [
            "Actor A birth date",
            "Actor B birth date"
        ]
    }

    result = parse_type_aware_gap(json.dumps(gap))

    assert result["predicted_type"] == "comparison"

    assert len(result["queries"]) == 2

    assert result["gap_information"] == gap

    print("PASS: E4 comparison parser")



### TEST INVALID OUTPUT HANDLING

def test_invalid_outputs():

    invalid_cases = [
        # Missing E2 query marker
        (parse_free_text_gap, "No query provided"),

        # Missing E2 description
        (parse_free_text_gap, "QUERY: test query"),

        # Malformed JSON
        (parse_structured_gap, '{"retrieval_query":'),

        # Incomplete E3 schema
        (parse_structured_gap, '{"retrieval_query": "test"}'),

        # Unsupported E4 classification
        (
            parse_type_aware_gap,
            '{"question_type": "factual"}'
        ),

        # Unsupported top-level JSON structure
        (parse_structured_gap, '["test"]')
    ]

    for parser, raw_output in invalid_cases:

        try:
            parser(raw_output)

        except ValueError:
            continue

        raise AssertionError(
            f"Expected parser failure for: {raw_output}"
        )

    print("PASS: Invalid outputs rejected")



### TEST FALLBACK WITHOUT API CALLS

def test_fallback():

    question = "When was the author's first book published?"

    documents = [
        {
            "title": "Example Author",
            "text": "The author published several novels."
        }
    ]

    # Simulate malformed JSON returned by Mistral
    fake_response = {
        "text": '{"retrieval_query":',
        "input_tokens": 100,
        "output_tokens": 10,
        "total_tokens": 110,
        "api_calls": 1,
        "runtime_seconds": 0.5,
        "finish_reason": "stop",
        "model": "mock-model"
    }

    # Temporarily replace the real API function
    with patch(
        "scripts.gap.call_llm",
        return_value=fake_response
    ) as mock_llm:

        result = identify_gap(
            question,
            documents,
            method="E3"
        )

        # Verify exactly one logical LLM invocation
        mock_llm.assert_called_once()

    assert result["fallback_used"] is True
    assert result["fallback_reason"] is not None
    assert result["queries"] == [question]
    assert result["raw_output"] == fake_response["text"]
    assert result["gap_information"] is None

    # Ensure failed parsing does not discard token usage
    assert result["total_tokens"] == 110
    assert result["api_calls"] == 1

    print("PASS: Fallback handling and usage preservation")



### LIVE GAP IDENTIFICATION TESTS

def test_live_gap_identification():

    print("\n### LIVE GAP IDENTIFICATION TESTS")

    questions = [
        {
            "type": "bridge",
            "question": (
                "A Ham in a Role is a Looney Tunes short "
                "that draws heavily from a tragedy about "
                "two young star-crossed what?"
            )
        },
        {
            "type": "comparison",
            "question": (
                "Which of these filmmakers is younger? "
                "Géza von Cziffra or John Sayles?"
            )
        }
    ]

    load_resources()

    for example in questions:

        question = example["question"]

        print("\n" + "=" * 60)
        print(f"Question: {question}")
        print(f"Gold type: {example['type']}")

        # Retrieve the same initial evidence for all methods
        documents = retrieve(
            question,
            k=DEFAULT_K
        )

        print("\nInitial evidence:")

        for i, doc in enumerate(documents, start=1):
            print(f"{i}. {doc['title']}")


        for method in ITERATIVE_METHODS:

            result = identify_gap(
                question,
                documents,
                method
            )

            print(f"\n--- {method} ---")

            print("\nRaw output:")
            print(result["raw_output"])

            print(f"\nQueries: {result['queries']}")

            print(
                f"Predicted type: "
                f"{result['predicted_type']}"
            )

            print(
                f"Fallback used: "
                f"{result['fallback_used']}"
            )

            print(
                f"Fallback reason: "
                f"{result['fallback_reason']}"
            )

            print(
                f"Input tokens: "
                f"{result['input_tokens']}"
            )

            print(
                f"Output tokens: "
                f"{result['output_tokens']}"
            )

            print(
                f"Runtime: "
                f"{result['runtime_seconds']:.4f}s"
            )

            print(
                f"Finish reason: "
                f"{result['finish_reason']}"
            )


            ### VERIFY RESULT STRUCTURE

            assert result["queries"]
            assert result["api_calls"] == 1

            assert all(
                isinstance(query, str) and query.strip()
                for query in result["queries"]
            )

            if method in ("E2", "E3"):
                assert result["predicted_type"] is None
                assert len(result["queries"]) == 1
            elif result["predicted_type"] == "bridge":
                assert len(result["queries"]) == 1
            else:
                assert len(result["queries"]) <= 2
            json.dumps(result)
            print("PASS: Gap result assertions")

    print("\nAll live gap result assertions passed!")



if __name__ == "__main__":
    print("\n### GAP FUNCTIONAL TESTS")
    test_query_normalisation()
    test_e2_parser()
    test_e3_parser()
    test_e4_bridge_parser()
    test_e4_comparison_parser()
    test_invalid_outputs()
    test_fallback()

    print("\nAll 7 functional gap tests passed!")
    test_live_gap_identification()
