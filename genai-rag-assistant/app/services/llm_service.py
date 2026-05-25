import logging
import time
from dataclasses import dataclass
from typing import Literal

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from app.utils.config import LLM_API_KEY, LLM_MODEL, LLM_PROVIDER

logger = logging.getLogger(__name__)

LLMStatus = Literal["ok", "rate_limited", "auth_error", "timeout", "unavailable"]


@dataclass(frozen=True)
class LLMResult:
    status: LLMStatus
    text: str = ""
    error: str = ""


client = None
if LLM_PROVIDER == "openai":
    if LLM_API_KEY:
        client = OpenAI(api_key=LLM_API_KEY, max_retries=0)
elif LLM_PROVIDER == "gemini":
    import google.generativeai as genai

    genai.configure(api_key=LLM_API_KEY)
else:
    raise ValueError(f"Unsupported LLM provider: {LLM_PROVIDER}")


def generate(prompt: str, temperature: float = 0.2, max_retries: int = 1) -> LLMResult:
    attempts = max_retries + 1

    for attempt in range(attempts):
        try:
            if LLM_PROVIDER == "openai":
                return _generate_openai(prompt, temperature)
            if LLM_PROVIDER == "gemini":
                return _generate_gemini(prompt, temperature)
        except AuthenticationError as exc:
            logger.warning("LLM authentication failed: %s", exc)
            return LLMResult(status="auth_error", error="Invalid or missing LLM API key.")
        except RateLimitError as exc:
            logger.warning("LLM rate limited: %s", exc)
            return LLMResult(status="rate_limited", error="LLM provider rate limit exceeded.")
        except (APITimeoutError, APIConnectionError, InternalServerError) as exc:
            if attempt < attempts - 1:
                time.sleep(2**attempt)
                continue

            status: LLMStatus = "timeout" if isinstance(exc, APITimeoutError) else "unavailable"
            logger.warning("LLM transient failure after retry: %s", exc)
            return LLMResult(status=status, error=str(exc))
        except Exception as exc:
            logger.exception("Unexpected LLM error")
            return LLMResult(status="unavailable", error=str(exc))

    return LLMResult(status="unavailable", error="Could not get a response after retries.")


def _generate_openai(prompt: str, temperature: float) -> LLMResult:
    if client is None:
        return LLMResult(status="auth_error", error="LLM_API_KEY is not configured.")

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=300,
        timeout=15,
    )
    content = (response.choices[0].message.content or "").strip()
    if not content:
        return LLMResult(status="unavailable", error="LLM returned an empty response.")
    return LLMResult(status="ok", text=content)


def _generate_gemini(prompt: str, temperature: float) -> LLMResult:
    model = genai.GenerativeModel("gemini-pro")
    response = model.generate_content(prompt, generation_config={"temperature": temperature})
    content = (response.text or "").strip()
    if not content:
        return LLMResult(status="unavailable", error="LLM returned an empty response.")
    return LLMResult(status="ok", text=content)
