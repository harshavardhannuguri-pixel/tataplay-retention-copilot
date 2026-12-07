
import os
import time
import warnings
import requests
import mock_llm

# API configuration
BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"

LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send chat messages to the offline mock or configured live API.

    Retries HTTP 429 responses up to three times using exponential
    backoff. Returns generated text when the response status is 200.
    Raises a clear error for unsuccessful responses.
    """

    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    # Build authentication headers
    if live_mode:
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY environment variable is missing."
            )

        url = os.getenv("OPENROUTER_URL", LIVE_URL)
        authorization = f"Bearer {api_key}"

    else:
        url = mock_llm.URL
        authorization = "Bearer offline-mock-key"

    headers = {
        "Authorization": authorization,
        "Content-Type": "application/json"
    }

    # Build request payload
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    # Initial request plus a maximum of three retries
    for retry_number in range(4):

        if live_mode:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=30
            )
        else:
            response = mock_llm.post(
                url,
                headers=headers,
                json=payload
            )

        status = response.status_code

        # Successful response
        if status == 200:
            data = response.json()
            choice = data["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "The model response was truncated because "
                    "the maximum token limit was reached."
                )

            return choice["message"]["content"]

        # Retry only rate-limit errors
        if status == 429:
            if retry_number == 3:
                raise RuntimeError(
                    "LLM request failed: rate limit continued "
                    "after three retries."
                )

            wait_time = BASE_DELAY * (2 ** retry_number)

            print(
                f"Rate limited. Retry {retry_number + 1}/3 "
                f"after {wait_time:.2f} seconds."
            )

            time.sleep(wait_time)
            continue

        # Do not retry client errors
        if status in (400, 401, 404):
            error_body = response.json()

            message = error_body.get(
                "error", {}
            ).get("message", "Unknown API error")

            raise RuntimeError(
                f"LLM request failed with HTTP {status}: {message}"
            )

        # Handle other unexpected responses
        raise RuntimeError(
            f"LLM request failed with unexpected HTTP status {status}."
        )

    raise RuntimeError("LLM request failed unexpectedly.")
