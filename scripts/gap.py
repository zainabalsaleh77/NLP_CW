
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import GAP_MAX_TOKENS, ITERATIVE_METHODS
from scripts.llm import call_llm
from scripts.prompts import (
    GAP_SYSTEM_PROMPT,
    build_gap_prompt
)

import json
import re



### REQUIRED STRUCTURED GAP FIELDS
E3_FIELDS = {
    "known_information",
    "missing_information",
    "target_entity",
    "retrieval_query"
}

E4_BRIDGE_FIELDS = {
    "question_type",
    "starting_entity",
    "intermediate_entity",
    "missing_attribute",
    "retrieval_query"
}

E4_COMPARISON_FIELDS = {
    "question_type",
    "entity_a",
    "entity_b",
    "comparison_attribute",
    "known_value_a",
    "known_value_b",
    "comparison_operation",
    "retrieval_query"
}



### FOLLOW-UP QUERIES
def followup_queries(value, max_queries=1):

    # Convert a single query into a list
    if isinstance(value, str):
        queries = [value]
    elif isinstance(value, list):
        queries = value
    else:
        raise ValueError(
            "Retrieval query must be a string or list of strings."
        )


    # Validate the number of generated queries
    if not queries or len(queries) > max_queries:
        raise ValueError(
            f"Expected between 1 and {max_queries} queries."
        )


    # Validate and clean each query
    cleaned_queries = []
    for query in queries:
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Each retrieval query must be a non-empty string."
            )

        # Remove unnecessary whitespace
        query = " ".join(query.split())

        # Avoid duplicate follow-up queries
        if query not in cleaned_queries:
            cleaned_queries.append(query)

    return cleaned_queries



### PARSE FREE-TEXT GAP OUTPUT (E2)
def parse_free_text_gap(raw_output):
    # Find the final QUERY line
    pattern = r"^[ \t]*QUERY:[ \t]*(.+?)[ \t]*$"
    matches = list(
        re.finditer(
            pattern,
            raw_output,
            flags=re.IGNORECASE | re.MULTILINE
        )
    )

    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one QUERY line in E2 output."
        )

    match = matches[0]

    # Extract everything before the query marker
    gap_information = raw_output[:match.start()].strip()
    if not gap_information:
        raise ValueError("Missing free-text gap description.")

    # The QUERY line must be the final part of the response
    if raw_output[match.end():].strip():
        raise ValueError("QUERY must be the final line.")

    # Extract and normalise the follow-up query
    queries = followup_queries(
        match.group(1),
        max_queries=1
    )

    return {
        "gap_information": gap_information,
        "queries": queries,
        "predicted_type": None
    }



### PARSE JSON OUTPUT
def parse_json_output(raw_output):
    cleaned = raw_output.strip()

    # Remove surrounding Markdown code fences if present
    cleaned = re.sub(
        r"^```(?:json)?[ \t]*\r?\n",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    cleaned = re.sub(
        r"\r?\n```$",
        "",
        cleaned
    )

    # Convert JSON text into a Python object
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object.")

    return parsed



### VALIDATE STRUCTURED GAP FIELDS
def validate_fields(parsed, required_fields):
    missing_fields = required_fields - set(parsed.keys())
    if missing_fields:
        raise ValueError(
            f"Missing required fields: {sorted(missing_fields)}"
        )



### PARSE GENERIC STRUCTURED GAP (E3)
def parse_structured_gap(raw_output):
    parsed = parse_json_output(raw_output)

    # Check the generic schema
    validate_fields(parsed, E3_FIELDS)

    # E3 produces one follow-up query
    queries = followup_queries(
        parsed["retrieval_query"],
        max_queries=1
    )

    # E3 does not perform question-type classification
    return {
        "gap_information": parsed,
        "queries": queries,
        "predicted_type": None
    }



### PARSE TYPE-AWARE STRUCTURED GAP (E4)
def parse_type_aware_gap(raw_output):
    parsed = parse_json_output(raw_output)

    # Extract predicted question type
    predicted_type = parsed.get("question_type")
    if not isinstance(predicted_type, str):
        raise ValueError("Missing or invalid question type.")

    predicted_type = predicted_type.strip().lower()


    ### BRIDGE QUESTION
    if predicted_type == "bridge":
        validate_fields(parsed, E4_BRIDGE_FIELDS)
        queries = followup_queries(
            parsed["retrieval_query"],
            max_queries=1
        )

    ### COMPARISON QUESTION
    elif predicted_type == "comparison":
        validate_fields(parsed, E4_COMPARISON_FIELDS)
        queries = followup_queries(
            parsed["retrieval_query"],
            max_queries=2
        )


    else:
        raise ValueError(
            f"Unsupported predicted question type: {predicted_type}"
        )

    return {
        "gap_information": parsed,
        "queries": queries,
        "predicted_type": predicted_type
    }



### GAP IDENTIFICATION
def identify_gap(question, documents, method):
    if method not in ITERATIVE_METHODS:
        raise ValueError(f"Invalid gap method: {method}")

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")


    ### BUILD GAP PROMPT
    prompt = build_gap_prompt(
        question,
        documents,
        method
    )


    ### GENERATE GAP REPRESENTATION
    response = call_llm(
        prompt=prompt,
        system_prompt=GAP_SYSTEM_PROMPT,
        max_tokens=GAP_MAX_TOKENS
    )

    raw_output = response["text"]
    fallback_used = False
    fallback_reason = None


    ### PARSE OUTPUT
    try:
        if response["finish_reason"] == "length":
            raise ValueError(
                "Gap output reached the generation token limit."
            )

        if method == "E2":
            parsed = parse_free_text_gap(raw_output)
        elif method == "E3":
            parsed = parse_structured_gap(raw_output)
        else:
            parsed = parse_type_aware_gap(raw_output)


    ### HANDLE PARSING OR VALIDATION FAILURE
    except ValueError as error:
        fallback_used = True
        fallback_reason = str(error)
        parsed = {
            "gap_information": None,
            "queries": [question.strip()],
            "predicted_type": None
        }

        if method == "E4":
            try:
                partial = parse_json_output(raw_output)
                predicted_type = partial.get("question_type")
                if isinstance(predicted_type, str):
                    predicted_type = predicted_type.strip().lower()
                    if predicted_type in ("bridge", "comparison"):
                        parsed["predicted_type"] = predicted_type
            except ValueError:
                pass


    ### RETURN GAP RESULTS AND METADATA
    return {
        "method": method,

        # Gap representation and follow-up queries
        "raw_output": raw_output,
        "gap_information": parsed["gap_information"],
        "queries": parsed["queries"],
        "predicted_type": parsed["predicted_type"],
        
        # Parsing reliability
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        
        # LLM computational statistics
        "input_tokens": response["input_tokens"],
        "output_tokens": response["output_tokens"],
        "total_tokens": response["total_tokens"],
        "api_calls": response["api_calls"],
        "runtime_seconds": response["runtime_seconds"],
        "finish_reason": response["finish_reason"],
        "model": response["model"]
    }
