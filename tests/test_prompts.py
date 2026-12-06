
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prompts import (
    format_documents,
    build_answer_prompt,
    build_gap_prompt
)



### TEST DATA
QUESTION = "In which year was Peter Marc Jacobson's former wife born?"
DOCUMENTS = [
    {
        "id": 123,
        "title": "Peter Marc Jacobson",
        "text": "Peter Marc Jacobson was married to Fran Drescher.",
        "score": 12.3
    }
]



### TEST DOCUMENT FORMATTING
def test_document_formatting():
    evidence = format_documents(DOCUMENTS)
    assert "Document 1" in evidence
    assert DOCUMENTS[0]["title"] in evidence
    assert DOCUMENTS[0]["text"] in evidence
    assert "12.3" not in evidence
    print("PASS: Document formatting")



### TEST FINAL ANSWER PROMPT
def test_answer_prompt():
    prompt = build_answer_prompt(QUESTION, DOCUMENTS)
    assert QUESTION in prompt
    assert format_documents(DOCUMENTS) in prompt
    print("PASS: Final answer prompt")
    print("\n### EXAMPLE ANSWER PROMPT")
    print(prompt)



### TEST GAP PROMPTS
def test_gap_prompts():
    prompts = {}
    for method in ["E2", "E3", "E4"]:
        prompt = build_gap_prompt(
            QUESTION,
            DOCUMENTS,
            method
        )
        # Check shared input
        assert QUESTION in prompt
        assert format_documents(DOCUMENTS) in prompt
        prompts[method] = prompt
        print(f"PASS: {method} gap prompt")


    # Check method-specific instructions
    assert "QUERY:" in prompts["E2"]
    assert '"known_information"' in prompts["E3"]
    assert '"missing_information"' in prompts["E3"]
    assert '"intermediate_entity"' in prompts["E4"]
    assert '"comparison_attribute"' in prompts["E4"]
    assert '"question_type"' in prompts["E4"]

    # Ensure all three prompts are different
    assert len(set(prompts.values())) == 3
    print("PASS: Method-specific prompt instructions")



### TEST INVALID METHOD
def test_invalid_method():
    try:
        build_gap_prompt(
            QUESTION,
            DOCUMENTS,
            method="E5"
        )
    except ValueError:
        print("PASS: Invalid method rejected")
        return
    raise AssertionError("Expected ValueError for invalid method.")



if __name__ == "__main__":
    print("\n### PROMPT TESTS")
    
    test_document_formatting()
    test_answer_prompt()
    test_gap_prompts()
    test_invalid_method()

    print("\nAll prompt tests passed!")
