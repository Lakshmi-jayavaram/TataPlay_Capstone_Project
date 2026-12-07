import logging
import os
import time
from typing import Any

import requests

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    
import mock_llm

logger = logging.getLogger(__name__)

BASE_DELAY = 0.05
MAX_RETRIES = 3
DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def _get_api_key(live_mode: bool) -> str:
    """Resolve the API key from environment variables without ever hardcoding secrets."""
    if not live_mode:
        return os.getenv("MOCK_LLM_API_KEY", "mock-local-dev-key")

    for env_var in ("OPENROUTER_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"):
        key = os.getenv(env_var, "").strip()
        if key:
            return key

    raise RuntimeError(
        "LLM_MODE=live is set, but no API key was found in "
        "OPENROUTER_API_KEY, LLM_API_KEY, or OPENAI_API_KEY."
    )


def _build_headers(api_key: str, include_auth: bool = True) -> dict[str, str]:
    """Build request headers including Content-Type and optional Authorization Bearer token."""
    headers = {"Content-Type": "application/json"}
    if include_auth:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _build_payload(
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Build the chat completion JSON payload."""
    return {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def _extract_response_fields(response: Any) -> tuple[str, str | None]:
    """Extract assistant message content and finish_reason from a chat completions response."""
    data = response.json()
    choices = data.get("choices", [])
    if not choices:
        raise ValueError(f"Unexpected response structure (missing choices): {data}")

    choice = choices[0]
    message = choice.get("message", {})
    content = message.get("content", "")
    finish_reason = choice.get("finish_reason")
    return content, finish_reason


def call_llm(
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 300,
) -> str:
    """Send chat messages to the configured LLM endpoint with 429 exponential backoff retries.

    Uses `mock_llm.post` by default. When `LLM_MODE=live` is set in the environment,
    uses `requests.post` against the configured live endpoint using an environment API key.
    Retries only on HTTP 429 (up to 3 retries with delays 0.05s, 0.10s, 0.20s), and raises
    immediately without retrying on 400, 401, 404, or other non-retryable error codes.
    """
    live_mode = os.getenv("LLM_MODE", "mock").strip().lower() == "live"
    api_key = _get_api_key(live_mode=live_mode)
    headers = _build_headers(api_key=api_key, include_auth=True)
    payload = _build_payload(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        model=DEFAULT_MODEL,
    )

    url = os.getenv("LLM_API_URL", DEFAULT_LIVE_URL).strip() if live_mode else mock_llm.URL
    post_fn = requests.post if live_mode else mock_llm.post

    for attempt in range(MAX_RETRIES + 1):
        response = (
            post_fn(url, headers=headers, json=payload, timeout=30)
            if live_mode
            else post_fn(url, headers=headers, json=payload)
        )
        status = response.status_code

        if status == 200:
            content, finish_reason = _extract_response_fields(response)
            if finish_reason == "length":
                logger.warning(
                    "LLM response truncated because finish_reason='length' "
                    "(max_tokens=%d).",
                    max_tokens,
                )
            return content

        if status == 429:
            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)
                logger.info(
                    "Received HTTP 429 rate limit; retrying in %.2fs (attempt %d/%d).",
                    delay,
                    attempt + 1,
                    MAX_RETRIES,
                )
                time.sleep(delay)
                continue
            raise RuntimeError(
                f"Rate limit (HTTP 429) persisted after {MAX_RETRIES} retries."
            )

        if status in (400, 401, 404):
            raise RuntimeError(
                f"Non-retryable client/endpoint error (HTTP {status}) from {url}: "
                f"{response.text}"
            )

        raise RuntimeError(
            f"Unexpected HTTP status {status} from {url}: {response.text}"
        )

    raise RuntimeError("Exhausted retry loop unexpectedly.")