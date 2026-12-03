
"""Client for calling the offline mock LLM or a live API."""

import os
import time
import warnings

import mock_llm

BASE_DELAY = 0.05

MODEL = "openai/gpt-4o-mini"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send messages to the LLM, retry rate limits, and return response text."""

    headers = {
        "Authorization": "Bearer offline-test-token",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    # Use the offline mock by default.
    if os.getenv("LLM_MODE", "mock").lower() == "live":
        import requests

        url = os.getenv(
            "OPENROUTER_URL",
            "https://openrouter.ai/api/v1/chat/completions"
        )

        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY environment variable is missing."
            )

        headers["Authorization"] = f"Bearer {api_key}"

        post_function = requests.post
    else:
        url = mock_llm.URL
        post_function = mock_llm.post

    # Maximum of 3 retries when the server returns 429.
    for n in range(4):
        if n > 0:
            time.sleep(BASE_DELAY * (2 ** (n - 1)))

        response = post_function(
            url,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:
            result = response.json()

            finish_reason = result["choices"][0]["finish_reason"]
            answer = result["choices"][0]["message"]["content"]

            if finish_reason == "length":
                warnings.warn(
                    "The response may be incomplete because max_tokens was reached."
                )

            return answer

        if response.status_code == 429:
            if n < 3:
                continue

            raise RuntimeError(
                "LLM request failed: rate limit continued after 3 retries."
            )

        raise RuntimeError(
            f"LLM request failed with status code {response.status_code}."
        )

    raise RuntimeError("LLM request failed.")