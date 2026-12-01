
import time
import warnings
import mock_llm

BASE_DELAY = 0.05
recovered_rate_limits = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send messages to the offline mock LLM.
    Retry rate-limit errors up to 3 times.
    """

    global recovered_rate_limits

    headers = {
        "Authorization": "Bearer dummy-key",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(4):

        response = mock_llm.post(
            mock_llm.URL,
            headers=headers,
            json=payload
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
