
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from config import (
    DEFAULT_K,
    STANDARD_METHODS,
    ITERATIVE_METHODS,
    QUERY_STRATEGIES,
    DEFAULT_QUERY_STRATEGY,
    ANSWER_MAX_TOKENS
)
from scripts.retrieval import retrieve
from scripts.llm import call_llm
from scripts.gap import identify_gap
from scripts.prompts import (
    ANSWER_SYSTEM_PROMPT,
    build_answer_prompt
)

import time



### CREATE PIPELINE RESULT
def initialise_result(question, method, k, query_strategy):
    return {
        "question": question,
        "method": method,
        "k": k,

        # Final answer
        "answer": None,

        # Retrieved evidence
        "round_1_documents": [],
        "round_2_documents": [],

        # Gap identification
        "predicted_question_type": None,
        "gap_information": None,
        "raw_gap_output": None,
        "follow_up_queries": [],
        "query_strategy": query_strategy,
        "gap_fallback_used": False,
        "gap_fallback_reason": None,

        # Counts
        "retrieval_rounds": 0,
        "retrieval_calls": 0,
        "api_calls": 0,

        # Token usage
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,

        # Runtime statistics
        "retrieval_time_seconds": 0.0,
        "llm_time_seconds": 0.0,
        "runtime_seconds": 0.0,

        # Model and completion information
        "model": None,
        "answer_finish_reason": None,
        "gap_finish_reason": None
    }



### FINAL ANSWER GENERATION
def generate_answer(question, documents):
    # Build prompt
    prompt = build_answer_prompt(
        question,
        documents
    )

    # Generate answer
    response = call_llm(
        prompt=prompt,
        system_prompt=ANSWER_SYSTEM_PROMPT,
        max_tokens=ANSWER_MAX_TOKENS
    )

    return response



### LLM STATS
def record_llm_statistics(result, response):
    result["api_calls"] += response["api_calls"]
    result["input_tokens"] += response["input_tokens"]
    result["output_tokens"] += response["output_tokens"]
    result["total_tokens"] += response["total_tokens"]
    result["llm_time_seconds"] += response["runtime_seconds"]



### RECORD FINAL ANSWER
def record_answer(result, answer_result):
    result["answer"] = answer_result["text"]
    result["model"] = answer_result["model"]
    result["answer_finish_reason"] = answer_result["finish_reason"]
    record_llm_statistics(result, answer_result)



### STANDARD RAG PIPELINE
def standard_rag(question, method, k=DEFAULT_K):
    if method not in STANDARD_METHODS:
        raise ValueError(f"Invalid standard RAG method: {method}")
    start_time = time.perf_counter()

    # Create the result dictionary
    result = initialise_result(
        question=question,
        method=method,
        k=k,
        query_strategy=None
    )

    ### SET RETRIEVAL BUDGET
    if method == "B-k":
        retrieval_k = k
    else:
        retrieval_k = 2 * k

    ### RETRIEVE DOCUMENTS
    retrieval_start = time.perf_counter()
    documents = retrieve(
        query=question,
        k=retrieval_k
    )

    result["retrieval_time_seconds"] = (
        time.perf_counter() - retrieval_start
    )
    result["round_1_documents"] = documents
    result["retrieval_rounds"] = 1
    result["retrieval_calls"] = 1


    ### GENERATE FINAL ANSWER
    answer_result = generate_answer(
        question,
        documents
    )

    record_answer(result, answer_result)


    ### RECORD OVERALL RUNTIME
    result["runtime_seconds"] = (
        time.perf_counter() - start_time
    )

    return result



### CONSTRUCT FOLLOW-UP QUERIES
def construct_queries(question, queries, query_strategy):
    if query_strategy not in QUERY_STRATEGIES:
        raise ValueError(f"Invalid query strategy: {query_strategy}")

    constructed_queries = []

    question = " ".join(question.split())

    for query in queries:
        query = " ".join(query.split())

        # Use the generated query directly
        if query_strategy == "gap_only":
            search_query = query
        # Combine the generated query and original question
        else:
            # Avoid repeating the question when fallback is used
            if query.casefold() == question.casefold():
                search_query = question
            else:
                search_query = f"{query} {question}"

        # Avoid duplicate queries
        if search_query not in constructed_queries:
            constructed_queries.append(search_query)

    return constructed_queries



### SECOND-ROUND RETRIEVAL
def retrieve_new_documents(question, queries, round_1_documents, k):
    if not queries:
        raise ValueError("At least one follow-up query is required.")

    ### ALLOCATE RETRIEVAL BUDGET
    # Ensure each query has at least one available document slot
    queries = queries[:k]
    base_budget, remainder = divmod(k, len(queries))

    allocations = [
        base_budget + int(i < remainder)
        for i in range(len(queries))
    ]


    ### INITIALISE RETRIEVAL STATE
    excluded_ids = {
        doc["id"] for doc in round_1_documents
    }

    new_documents = []
    used_queries = []
    retrieval_calls = 0


    ### RETRIEVE DOCUMENTS FOR EACH QUERY
    for query, budget in zip(queries, allocations):
        actual_query = query
        retrieval_calls += 1
        try:
            documents = retrieve(
                query=actual_query,
                k=budget,
                exclude_ids=excluded_ids
            )
        except ValueError as error:
            # Fall back if the query has no searchable tokens
            if str(error) != "Query contains no searchable tokens.":
                raise

            actual_query = question.strip()
            if actual_query == query:           # Do not retry an identical failed query
                raise

            retrieval_calls += 1

            documents = retrieve(
                query=actual_query,
                k=budget,
                exclude_ids=excluded_ids
            )

        used_queries.append(actual_query)

        # Add newly retrieved documents
        new_documents.extend(documents)

        # Exclude these documents from subsequent searches
        excluded_ids.update(
            doc["id"] for doc in documents
        )


    ### VERIFY RETRIEVAL BUDGET
    if len(new_documents) != k:
        raise RuntimeError(
            f"Expected {k} second-round documents, "
            f"received {len(new_documents)}."
        )

    return new_documents, used_queries, retrieval_calls



### ITERATIVE RAG PIPELINE
def iterative_rag(
    question,
    method,
    k=DEFAULT_K,
    query_strategy=DEFAULT_QUERY_STRATEGY
):
    if method not in ITERATIVE_METHODS:
        raise ValueError(f"Invalid iterative RAG method: {method}")

    if query_strategy not in QUERY_STRATEGIES:
        raise ValueError(f"Invalid query strategy: {query_strategy}")

    start_time = time.perf_counter()

    # Create the result dictionary
    result = initialise_result(
        question=question,
        method=method,
        k=k,
        query_strategy=query_strategy
    )


    ### ROUND 1: INITIAL RETRIEVAL
    retrieval_start = time.perf_counter()

    round_1_documents = retrieve(
        query=question,
        k=k
    )

    result["retrieval_time_seconds"] += (
        time.perf_counter() - retrieval_start
    )

    result["round_1_documents"] = round_1_documents
    result["retrieval_rounds"] = 1
    result["retrieval_calls"] = 1


    ### IDENTIFY INFORMATION GAP
    gap_result = identify_gap(
        question=question,
        documents=round_1_documents,
        method=method
    )

    result["gap_information"] = gap_result["gap_information"]
    result["raw_gap_output"] = gap_result["raw_output"]
    result["predicted_question_type"] = gap_result["predicted_type"]

    result["gap_fallback_used"] = gap_result["fallback_used"]
    result["gap_fallback_reason"] = gap_result["fallback_reason"]
    result["gap_finish_reason"] = gap_result["finish_reason"]

    record_llm_statistics(result, gap_result)


    ### CONSTRUCT FOLLOW-UP QUERIES
    queries = construct_queries(
        question=question,
        queries=gap_result["queries"],
        query_strategy=query_strategy
    )


    ### ROUND 2: FOLLOW-UP RETRIEVAL
    retrieval_start = time.perf_counter()

    round_2_documents, used_queries, retrieval_calls = (
        retrieve_new_documents(
            question=question,
            queries=queries,
            round_1_documents=round_1_documents,
            k=k
        )
    )

    result["retrieval_time_seconds"] += (
        time.perf_counter() - retrieval_start
    )

    result["round_2_documents"] = round_2_documents
    result["follow_up_queries"] = used_queries

    result["retrieval_rounds"] += 1
    result["retrieval_calls"] += retrieval_calls


    ### MERGE RETRIEVED DOCUMENTS
    combined_documents = (
        round_1_documents + round_2_documents
    )

    # Verify the total evidence budget
    if len(combined_documents) != 2 * k:
        raise RuntimeError(
            f"Expected {2 * k} combined documents, "
            f"received {len(combined_documents)}."
        )

    # Verify that all retrieved documents are unique
    combined_ids = {
        doc["id"] for doc in combined_documents
    }

    if len(combined_ids) != len(combined_documents):
        raise RuntimeError(
            "Duplicate documents detected in combined evidence."
        )


    ### GENERATE FINAL ANSWER
    answer_result = generate_answer(
        question,
        combined_documents
    )

    record_answer(result, answer_result)


    ### RECORD OVERALL RUNTIME
    result["runtime_seconds"] = (
        time.perf_counter() - start_time
    )

    return result



### PIPELINE
def run_pipeline(
    question,
    method,
    k=DEFAULT_K,
    query_strategy=DEFAULT_QUERY_STRATEGY
):
    # Validate question
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    # Validate retrieval budget
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    question = question.strip()

    # Standard RAG methods
    if method in STANDARD_METHODS:
        return standard_rag(
            question=question,
            method=method,
            k=k
        )

    # Iterative RAG methods
    elif method in ITERATIVE_METHODS:
        return iterative_rag(
            question=question,
            method=method,
            k=k,
            query_strategy=query_strategy
        )

    else:
        raise ValueError(f"Unknown pipeline method: {method}")
