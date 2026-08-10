"""Model adapters for Gemini, Groq, and llama.cpp judges."""

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


@dataclass
class RawResponse:
    model_id: str
    raw_text: str
    latency_ms: float
    tokens_used: Optional[int] = None
    error: Optional[str] = None


class RateLimiter:
    """Sliding-window rate limiter for API calls."""

    def __init__(self, requests_per_minute: int = 30):
        self.rpm = requests_per_minute
        self._timestamps: list[float] = []

    def wait_if_needed(self) -> None:
        now = time.time()
        self._timestamps = [t for t in self._timestamps if now - t < 60.0]
        if len(self._timestamps) >= self.rpm:
            sleep_time = 60.0 - (now - self._timestamps[0]) + 0.1
            if sleep_time > 0:
                logger.debug("Rate limit reached, sleeping %.2fs", sleep_time)
                time.sleep(sleep_time)
        self._timestamps.append(time.time())


class JudgeAdapter(ABC):
    @abstractmethod
    def call(self, prompt: str) -> RawResponse: ...

    @property
    @abstractmethod
    def model_id(self) -> str: ...


class GeminiAdapter(JudgeAdapter):
    """Gemini Flash via Google AI Studio REST API."""

    def __init__(self, api_key: str, model_id: str = "gemini-2.0-flash",
                 temperature: float = 0.0, max_tokens: int = 256):
        self._model_id = model_id
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = httpx.Client(timeout=60.0)
        self._rate_limiter = RateLimiter(requests_per_minute=30)

    @property
    def model_id(self) -> str:
        return self._model_id

    def call(self, prompt: str) -> RawResponse:
        self._rate_limiter.wait_if_needed()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self._model_id}:generateContent?key={self._api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self._temperature,
                "maxOutputTokens": self._max_tokens,
            },
        }

        start = time.time()
        for attempt in range(3):
            try:
                resp = self._client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                latency = (time.time() - start) * 1000
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                tokens = data.get("usageMetadata", {}).get("totalTokenCount")
                return RawResponse(self._model_id, text, latency, tokens)
            except Exception as e:
                if attempt == 2:
                    latency = (time.time() - start) * 1000
                    return RawResponse(self._model_id, "", latency, error=str(e))
                time.sleep(2.0 ** attempt)


class GroqAdapter(JudgeAdapter):
    """Llama 3.3 70B via Groq REST API."""

    def __init__(self, api_key: str, model_id: str = "llama-3.3-70b-versatile",
                 temperature: float = 0.0, max_tokens: int = 256):
        self._model_id = model_id
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = httpx.Client(timeout=60.0)
        self._rate_limiter = RateLimiter(requests_per_minute=30)

    @property
    def model_id(self) -> str:
        return self._model_id

    def call(self, prompt: str) -> RawResponse:
        self._rate_limiter.wait_if_needed()
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }

        start = time.time()
        for attempt in range(3):
            try:
                resp = self._client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                latency = (time.time() - start) * 1000
                text = data["choices"][0]["message"]["content"]
                tokens = data.get("usage", {}).get("total_tokens")
                return RawResponse(self._model_id, text, latency, tokens)
            except Exception as e:
                if attempt == 2:
                    latency = (time.time() - start) * 1000
                    return RawResponse(self._model_id, "", latency, error=str(e))
                time.sleep(2.0 ** attempt)


class LlamaCppAdapter(JudgeAdapter):
    """Local GGUF model via llama-server."""

    def __init__(self, model_id: str, server_url: str = "http://localhost:8080",
                 temperature: float = 0.0, max_tokens: int = 256):
        self._model_id = model_id
        self._server_url = server_url.rstrip("/")
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = httpx.Client(timeout=300.0)

    @property
    def model_id(self) -> str:
        return self._model_id

    def call(self, prompt: str) -> RawResponse:
        url = f"{self._server_url}/v1/chat/completions"
        payload = {
            "model": self._model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }

        start = time.time()
        try:
            resp = self._client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            latency = (time.time() - start) * 1000
            text = data["choices"][0]["message"]["content"]
            tokens = data.get("usage", {}).get("total_tokens")
            return RawResponse(self._model_id, text, latency, tokens)
        except Exception as e:
            latency = (time.time() - start) * 1000
            return RawResponse(self._model_id, "", latency, error=str(e))


def create_adapter(model_name: str, config: dict) -> JudgeAdapter:
    """Factory: create adapter from model config."""
    provider = config.get("provider", "gemini")
    model_id = config.get("model_id", model_name)

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "")
        return GeminiAdapter(api_key, model_id)
    elif provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "")
        return GroqAdapter(api_key, model_id)
    elif provider == "llama_cpp":
        server_url = config.get("server_url", "http://localhost:8080")
        return LlamaCppAdapter(model_id, server_url)
    else:
        raise ValueError(f"Unknown provider: {provider}")
