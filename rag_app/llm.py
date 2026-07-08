"""LLM client abstraction over Groq (open-weight models).
 
`LLMClient` is an interface; `GroqClient` is the concrete impl. Keeping this a
seam means the generation backend (Groq -> vLLM, TGI, another gateway) can be
swapped without touching the RAG pipeline.
"""
from __future__ import annotations
 
import time
from abc import ABC, abstractmethod
 
from .config import CONFIG
 
 
class LLMClient(ABC):
    @abstractmethod
    def chat(self, messages: list[dict], temperature: float = 0.1) -> str: ...
 
 
class GroqClient(LLMClient):
    def __init__(self, api_key: str | None = None, model: str | None = None):
        from groq import Groq
 
        key = api_key or CONFIG.groq_api_key
        if not key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        self._client = Groq(api_key=key)
        self.model = model or CONFIG.groq_model
 
    def chat(self, messages: list[dict], temperature: float = 0.1, max_retries: int = 6) -> str:
        """Call the model, retrying with backoff on rate limits (free-tier TPM).
 
        The free tier caps tokens/minute; firing many requests quickly triggers
        429s. We wait for the token bucket to refill (exponential backoff) rather
        than fail. Honors the server's suggested retry delay when provided.
        """
        from groq import RateLimitError
 
        delay = 5.0
        for attempt in range(max_retries):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                )
                return resp.choices[0].message.content
            except RateLimitError as e:
                if attempt == max_retries - 1:
                    raise
                wait = _suggested_wait(e) or delay
                print(f"  [rate limited] waiting {wait:.0f}s (attempt {attempt + 1}/{max_retries})...")
                time.sleep(wait)
                delay = min(delay * 2, 60.0)
 
 
def _suggested_wait(err) -> float | None:
    """Extract a retry-after hint from a Groq RateLimitError, if present."""
    try:
        retry_after = err.response.headers.get("retry-after")
        if retry_after:
            # Groq often suggests sub-second waits that are too short for TPM
            # refill; enforce a sensible floor.
            return max(float(retry_after), 5.0)
    except Exception:
        pass
    return None