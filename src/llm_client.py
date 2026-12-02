import os
import time
import warnings
import requests
import mock_llm
BASE_DELAY = 0.05
recovered_rate_limits = 0

LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Call the offline mock LLM by default or the live API
    when LLM_MODE is set to live.
    Retry HTTP 429 errors up to three times.
    """

    global recovered_rate_limits

    mode = os.getenv("LLM_MODE", "mock").lower()

    headers = {
        "Content-Type": "application/json"
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    if mode == "mock":
        headers["Authorization"] = "Bearer dummy-key"
        post_request = mock_llm.post
        url = mock_llm.URL

    elif mode == "live":
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is missing."
            )

        headers["Authorization"] = f"Bearer {api_key}"
        post_request = requests.post
        url = LIVE_URL

    else:
        raise ValueError(
            "LLM_MODE must be either 'mock' or 'live'."
        )

    for attempt in range(4):

        response = post_request(
            url,
            headers=headers,
            json=payload,
            timeout=60
        )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "LLM response may be incomplete because "
                    "the maximum token limit was reached."
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if attempt < 3:
                delay = BASE_DELAY * (2 ** attempt)
                time.sleep(delay)
                recovered_rate_limits += 1
                continue

            raise RuntimeError(
                "LLM rate limit retries exhausted."
            )

        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"LLM request failed: {response.status_code}"
            )

        raise RuntimeError(
            f"Unexpected LLM error: {response.status_code}"
        )

    raise RuntimeError("LLM request failed after retries.")