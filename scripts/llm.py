
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    ENV_PATH,
    MODEL_NAME,
    TEMPERATURE,
    LLM_RANDOM_SEED,
    ANSWER_MAX_TOKENS,
    API_TIMEOUT_MS
)


import os
import time
from functools import lru_cache
from dotenv import load_dotenv
from mistralai.client import Mistral



### INITIALISE MISTRAL CLIENT
@lru_cache(maxsize=1)
def get_client():
    # Load environment variables from .env
    load_dotenv(ENV_PATH)

    api_key = os.getenv("MISTRAL_API_KEY")

    if not api_key:
        raise ValueError(
            "MISTRAL_API_KEY was not found. "
            "Check your .env file."
        )

    # Initialise and reuse the API client
    client = Mistral(api_key=api_key)

    return client



### CALL LANGUAGE MODEL
def call_llm(
    prompt,
    system_prompt=None,
    model=MODEL_NAME,
    temperature=TEMPERATURE,
    max_tokens=ANSWER_MAX_TOKENS,
    random_seed=LLM_RANDOM_SEED
):
    # Validate prompt
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    # Validate generation budget
    if not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer.")


    ### CONSTRUCT MESSAGES
    messages = []

    if system_prompt:
        messages.append({
            "role": "system",
            "content": system_prompt
        })

    messages.append({
        "role": "user",
        "content": prompt
    })


    ### SEND API REQUEST
    client = get_client()
    start_time = time.perf_counter()
    response = client.chat.complete(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        random_seed=random_seed,
        timeout_ms=API_TIMEOUT_MS
    )

    elapsed_time = time.perf_counter() - start_time


    ### EXTRACT RESPONSE
    if not response.choices:
        raise RuntimeError("Mistral returned no response choices.")

    choice = response.choices[0]
    response_text = choice.message.content

    if not isinstance(response_text, str):
        raise RuntimeError("Expected a text response from Mistral.")

    response_text = response_text.strip()

    if not response_text:
        raise RuntimeError("Mistral returned an empty response.")


    ### EXTRACT TOKEN USAGE
    usage = response.usage

    if usage is None:
        raise RuntimeError("Mistral returned no token usage information.")

    input_tokens = usage.prompt_tokens
    output_tokens = usage.completion_tokens
    total_tokens = usage.total_tokens


    ### RETURN RESULTS
    return {
        "text": response_text,
        "model": response.model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "api_calls": 1,
        "runtime_seconds": elapsed_time,
        "finish_reason": str(
            getattr(choice.finish_reason, "value", choice.finish_reason)
        )
    }



### QUICK API TEST
def test_llm():
    prompt = (
        "What is the capital of France? "
        "Return only the answer."
    )

    result = call_llm(prompt)

    print("\n### MISTRAL API TEST")
    print(f"Prompt: {prompt}")
    print(f"Response: {result['text']}")
    print(f"Model: {result['model']}")

    print("\n### TOKEN USAGE")
    print(f"Input tokens: {result['input_tokens']}")
    print(f"Output tokens: {result['output_tokens']}")
    print(f"Total tokens: {result['total_tokens']}")
    print(f"API calls: {result['api_calls']}")

    print("\n### COMPLETION STATISTICS")
    print(f"Finish reason: {result['finish_reason']}")
    print(f"Runtime: {result['runtime_seconds']:.4f}s")



if __name__ == "__main__":
    test_llm()
