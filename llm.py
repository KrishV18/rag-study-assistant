from google.genai import types

from vlm import MODEL_NAME, _generate_with_retry, _get_client


def generate_text(
    prompt: str,
    system: str | None = None,
    temperature: float = 0,
) -> str:
    """Generate text from Gemini using the shared client, model, and retry/backoff logic.

    Args:
        prompt: User prompt text.
        system: Optional system instruction.
        temperature: Sampling temperature (default: 0).

    Returns:
        The model's text response stripped of whitespace.
    """
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system,
    )
    return _generate_with_retry(
        prompt,
        config,
        client=_get_client(),
        model=MODEL_NAME,
    )
