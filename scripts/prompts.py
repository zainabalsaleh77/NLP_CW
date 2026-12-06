
### FINAL ANSWER GENERATION INSTRUCTIONS
ANSWER_SYSTEM_PROMPT = """
You are a factual question-answering system.

Answer the question using only the provided evidence.
Combine information across documents when necessary.

Return only a short factual answer, without explanations,
citations or answer prefixes.

For yes/no questions, return only yes or no.

If the evidence is insufficient to answer the question,
return unknown. Do not guess.
""".strip()



### GAP IDENTIFICATION INSTRUCTIONS
GAP_SYSTEM_PROMPT = """
You are an information retrieval assistant for a
multi-hop question-answering system.

Examine the question and the retrieved evidence.

Identify what information is already available and what
additional information is required to answer the question.

Generate a concise, targeted search query suitable for
a lexical search engine such as BM25.

Base your assessment on the supplied evidence.
Do not invent unsupported facts.

If the evidence is already sufficient, generate a query
to retrieve additional evidence verifying the answer.

Do not provide a final answer to the original question.
""".strip()



### E2: FREE-TEXT GAP IDENTIFICATION
FREE_TEXT_GAP_INSTRUCTIONS = """
Describe the missing information in ordinary natural language.

Explain what is known, what remains missing and what
information should be retrieved next.

After your description, provide one follow-up search query
on a separate final line using this format:

QUERY: <search query>

Do not use JSON or other predefined fields for the description.
""".strip()



### E3: GENERAL STRUCTURED GAP IDENTIFICATION
STRUCTURED_GAP_INSTRUCTIONS = """
Represent the information gap using the following fields:

- known_information: Information supported by the evidence.
- missing_information: Information still required.
- target_entity: The entity that should be investigated.
- retrieval_query: One targeted follow-up search query.

Return only a valid JSON object with the following structure:

{
    "known_information": "",
    "missing_information": "",
    "target_entity": "",
    "retrieval_query": ""
}

Use null for information that cannot be determined.
The retrieval_query must be a non-empty string.

Do not include Markdown code or additional commentary.
""".strip()



### E4: QUESTION-TYPE-AWARE GAP IDENTIFICATION
TYPE_AWARE_GAP_INSTRUCTIONS = """
First classify the question as either bridge or comparison.

A bridge question requires connecting information through
an intermediate entity or relationship.

A comparison question requires comparing information about
two entities, including their attributes or relationships.

Use the corresponding schema below.

BRIDGE QUESTION SCHEMA:

{
    "question_type": "bridge",
    "starting_entity": "",
    "intermediate_entity": "",
    "missing_attribute": "",
    "retrieval_query": ""
}

For bridge questions, identify the starting entity,
the intermediate entity and the information still required.

If the intermediate entity is unknown, use null and
generate a query that helps discover it.

Generate one targeted follow-up query.

COMPARISON QUESTION SCHEMA:

{
    "question_type": "comparison",
    "entity_a": "",
    "entity_b": "",
    "comparison_attribute": "",
    "known_value_a": null,
    "known_value_b": null,
    "comparison_operation": "",
    "retrieval_query": ""
}

For comparison questions, identify both entities, the
attribute being compared, the available values and the
required comparison operation.

Use null for unknown or unsupported values.

If information about only one entity is missing,
generate one query targeting that entity.

If information about both entities is missing,
you may provide two separate queries as a JSON list
in the retrieval_query field.

Return only one valid JSON object using the appropriate schema.

The retrieval_query field must contain a non-empty string
or, for comparison questions, a list of up to two
non-empty query strings.

Do not include Markdown code or additional commentary.
""".strip()



### FORMAT RETRIEVED DOCUMENTS
def format_documents(documents):
    formatted = []

    for i, doc in enumerate(documents, start=1):
        formatted.append(
            f"Document {i}\n"
            f"Title: {doc['title']}\n"
            f"Text: {doc['text']}"
        )

    return "\n\n".join(formatted)



### BUILD FINAL ANSWER PROMPT
def build_answer_prompt(question, documents):
    evidence = format_documents(documents)

    prompt = (
        f"Question:\n{question}\n\n"
        f"Evidence:\n{evidence}\n\n"
        "Return only the short factual answer."
    )

    return prompt



### BUILD GAP IDENTIFICATION PROMPT
def build_gap_prompt(question, documents, method):
    evidence = format_documents(documents)

    # Select the instructions for the experimental method
    if method == "E2":
        instructions = FREE_TEXT_GAP_INSTRUCTIONS
    elif method == "E3":
        instructions = STRUCTURED_GAP_INSTRUCTIONS
    elif method == "E4":
        instructions = TYPE_AWARE_GAP_INSTRUCTIONS
    else:
        raise ValueError(f"Unknown gap identification method: {method}")

    # Use the same question and evidence format for all methods
    prompt = (
        f"Question:\n{question}\n\n"
        f"Evidence:\n{evidence}\n\n"
        f"Task:\n{instructions}"
    )

    return prompt
