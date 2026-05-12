"""
APEX LLM Wrapper — unified Gemini 2.5 Flash interface with caching + rate limiting.

All LLM calls go through call_llm(). Handles:
- Cache lookup / store
- Rate limiting (free tier: ~10 RPM)
- JSON mode for structured output
- Graceful error handling with retries
"""

import json
import os
import time
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

from google import genai
from google.genai import types
from groq import Groq

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_FAST, MODEL_QUALITY, RATE_LIMIT_DELAY, TEMPERATURE
from utils.cache import Cache


# ── Singleton clients ──────────────────────────────────────────
_client = None
_groq_client = None
_last_call_time = 0.0


def _get_client() -> genai.Client:
    """Lazy-init Gemini client with API key from environment."""
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "Set GEMINI_API_KEY or GOOGLE_API_KEY in your .env file."
            )
        _client = genai.Client(api_key=api_key)
    return _client


def _get_groq_client() -> Groq:
    """Lazy-init Groq client."""
    global _groq_client
    if _groq_client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("Set GROQ_API_KEY in your .env file.")
        _groq_client = Groq(api_key=api_key)
    return _groq_client

@retry(wait=wait_exponential(multiplier=2, min=5, max=65), stop=stop_after_attempt(8), reraise=True)
def call_llm(
    prompt: str,
    system: str = "",
    model: str | None = None,
    cache: Cache | None = None,
    max_tokens: int = 512,
    temperature: float | None = None,
    json_mode: bool = True,
) -> str:
    """
    Call Gemini with caching and rate limiting.

    Args:
        prompt: User message content
        system: System instruction
        model: Model name (defaults to MODEL_FAST)
        cache: Disk cache instance
        max_tokens: Max output tokens
        temperature: Sampling temperature (defaults to config.TEMPERATURE)
        json_mode: If True, set response_mime_type to application/json

    Returns:
        Raw response text from the model
    """
    global _last_call_time

    if model is None:
        model = MODEL_FAST
    if temperature is None:
        temperature = TEMPERATURE

    # ── Cache check ────────────────────────────────────────────
    cache_key = None
    if cache is not None:
        cache_key = Cache.make_key(model, system, prompt)
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

    # ── Universal Routing ──────────────────────────────────────
    if model.startswith("llama"):
        return call_groq(
            prompt=prompt,
            system=system,
            model=model,
            cache=cache,
            max_tokens=max_tokens,
            temperature=temperature,
            json_mode=json_mode
        )

    # ── Rate limiting (Gemini only) ─────────────────────────────
    elapsed = time.time() - _last_call_time
    if elapsed < RATE_LIMIT_DELAY:
        time.sleep(RATE_LIMIT_DELAY - elapsed)

    # ── Build config ───────────────────────────────────────────
    config_kwargs = {
        "temperature": temperature,
        "max_output_tokens": max_tokens,
    }
    if system:
        config_kwargs["system_instruction"] = system
    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"

    gen_config = types.GenerateContentConfig(**config_kwargs)

    # ── API call with retry ────────────────────────────────────
    client = _get_client()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=gen_config,
    )
    _last_call_time = time.time()

    result = response.text or ""

    # Store in cache
    if cache is not None and cache_key is not None:
        cache.set(cache_key, result)

    return result

@retry(wait=wait_exponential(multiplier=2, min=2, max=60), stop=stop_after_attempt(6), reraise=True)
def call_groq(
    prompt: str,
    system: str = "",
    model: str = "llama3-8b-8192",
    cache: Cache | None = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    json_mode: bool = True,
) -> str:
    """Call Groq API (Llama 3) for extremely fast MoA routing."""
    cache_key = None
    if cache is not None:
        cache_key = Cache.make_key("groq_" + model, system, prompt)
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

    client = _get_groq_client()
    
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    response = client.chat.completions.create(**kwargs)
    result = response.choices[0].message.content or ""

    if cache is not None and cache_key is not None:
        cache.set(cache_key, result)

    return result


def parse_json_response(text: str) -> dict:
    """Parse JSON from LLM response, handling edge cases."""
    if not text:
        return {"_fallback": True, "error": "empty response"}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to extract JSON from markdown code blocks
        import re
        match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        # Try to find JSON object in the text
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return {"_fallback": True, "error": "invalid JSON", "raw": text[:500]}
