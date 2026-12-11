from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.llm import get_client, call_llm



### TEST AVAILABLE MODELS
def test_available_models():
    client = get_client()
    response = client.models.list()

    print("\n### AVAILABLE MODELS")
    for model in response.data:
        print(model.id)



### TEST BASIC GENERATION
def test_generation():
    print("\n### GENERATION TEST")
    result = call_llm(
        prompt="What is 2 + 2? Return only the answer."
    )
    print(result)
    assert result["text"]
    assert result["input_tokens"] > 0
    assert result["output_tokens"] > 0
    assert result["total_tokens"] == (
        result["input_tokens"] + result["output_tokens"]
    )
    assert result["api_calls"] == 1
    print("PASS: Basic LLM generation")



### TEST INVALID INPUT
def test_invalid_input():
    print("\n### INVALID INPUT TEST")
    try:
        call_llm("")
    except ValueError:
        print("PASS: Empty prompt rejected")
        return
    raise AssertionError("Expected ValueError for empty prompt.")



if __name__ == "__main__":
    test_available_models()
    test_generation()
    test_invalid_input()