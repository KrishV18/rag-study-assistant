import os
import random
import time

from google import genai
from google.genai import errors, types

MODEL_NAME = "gemini-3.5-flash-lite"  # Fast multimodal model for PDF/diagram extraction (alternative: "gemini-3.8-flash")
MAX_RETRIES = 5
INITIAL_BACKOFF_SECONDS = 2.0
TIMEOUT_MS = 120_000
RETRYABLE_CODES = (429, 500, 502, 503, 504)
RETRYABLE_STATUSES = ("RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED", "UNAVAILABLE")

_client = None


def _get_client() -> genai.Client:
    """Create the Gemini client once and reuse it."""
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=TIMEOUT_MS,
                # Disable SDK's hidden 5x retries so the outer backoff loop controls attempts cleanly.
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    return _client


def _generate_with_retry(
    contents,
    config: types.GenerateContentConfig,
    client: genai.Client | None = None,
    model: str | None = None,
) -> str:
    """Call Gemini generate_content with shared retry/backoff for rate-limit and transient errors."""
    active_client = client if client is not None else _get_client()
    active_model = model if model is not None else MODEL_NAME

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = active_client.models.generate_content(
                model=active_model,
                contents=contents,
                config=config,
            )
            return (response.text or "").strip()
        except errors.APIError as exc:
            is_retryable = (
                exc.code in RETRYABLE_CODES or exc.status in RETRYABLE_STATUSES
            )
            if not is_retryable or attempt == MAX_RETRIES:
                raise

            # Exponential backoff with jitter; honor Retry-After if the server sends it.
            delay = INITIAL_BACKOFF_SECONDS * (2**attempt) + random.uniform(0.0, 1.0)
            headers = getattr(getattr(exc, "response", None), "headers", None)
            if headers is not None:
                retry_after = headers.get("Retry-After")
                if retry_after is not None:
                    try:
                        delay = max(delay, float(retry_after))
                    except ValueError:
                        pass
            time.sleep(delay)

    return ""


def describe_image(png_bytes: bytes, prompt: str) -> str:
    """Send a PNG image and prompt to Gemini, retrying on rate-limit and transient errors.

    Args:
        png_bytes: Raw PNG image bytes.
        prompt: Instruction telling the model what to extract or describe.

    Returns:
        The model's text response, stripped of whitespace. May be an empty
        string if the response was blocked or empty; callers should not
        cache empty results.
    """
    image_part = types.Part.from_bytes(data=png_bytes, mime_type="image/png")
    config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
    )
    return _generate_with_retry([prompt, image_part], config)
