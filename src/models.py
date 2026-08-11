"""Model adapters for AI judges."""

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
    """Per-model rate limiter enforcing RPM, RPD, TPM, and daily quotas."""

    def __init__(self, rpm: Optional[int] = None, rpd: Optional[int] = None,
                 tpm: Optional[int] = None, daily_neurons: Optional[int] = None):
        self.rpm = rpm
        self.rpd = rpd
        self.tpm = tpm
        self.daily_neurons = daily_neurons

        self._req_timestamps: list[float] = []
        self._token_log: list[tuple[float, int]] = []
        self._daily_count = 0
        self._day_start = time.time()

    def wait_if_needed(self, estimated_tokens: int = 600) -> None:
        now = time.time()

        if now - self._day_start >= 86400.0:
            self._daily_count = 0
            self._day_start = now

        if self.rpd and self._daily_count >= self.rpd:
            raise RuntimeError(f"Daily request limit reached ({self._daily_count}/{self.rpd} RPD). Please resume after reset.")

        if self.rpm:
            self._req_timestamps = [t for t in self._req_timestamps if now - t < 60.0]
            if len(self._req_timestamps) >= self.rpm:
                sleep_time = 60.0 - (now - self._req_timestamps[0]) + 0.1
                if sleep_time > 0:
                    logger.debug("RPM limit (%d) reached, sleeping %.2fs", self.rpm, sleep_time)
                    time.sleep(sleep_time)
                now = time.time()

        if self.tpm:
            self._token_log = [(t, tok) for t, tok in self._token_log if now - t < 60.0]
            used_tpm = sum(tok for _, tok in self._token_log)
            if used_tpm + estimated_tokens > self.tpm:
                sleep_time = 60.0 - (now - self._token_log[0][0]) + 0.1
                if sleep_time > 0:
                    logger.debug("TPM limit (%d) reached, sleeping %.2fs", self.tpm, sleep_time)
                    time.sleep(sleep_time)
                now = time.time()

        self._req_timestamps.append(now)
        self._token_log.append((now, estimated_tokens))
        self._daily_count += 1


class JudgeAdapter(ABC):
    @abstractmethod
    def call(self, prompt: str) -> RawResponse: ...

    @property
    @abstractmethod
    def model_id(self) -> str: ...


class GeminiAdapter(JudgeAdapter):
    """Google AI Studio REST API Adapter."""

    def __init__(self, api_key: str, model_id: str, limiter: RateLimiter,
                 temperature: float = 0.0, max_tokens: int = 256):
        self._model_id = model_id
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = httpx.Client(timeout=60.0)
        self._rate_limiter = limiter

    @property
    def model_id(self) -> str:
        return self._model_id

    def call(self, prompt: str) -> RawResponse:
        est_tokens = max(len(prompt) // 4, 100)
        self._rate_limiter.wait_if_needed(est_tokens)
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
    """Groq REST API Adapter."""

    def __init__(self, api_key: str, model_id: str, limiter: RateLimiter,
                 temperature: float = 0.0, max_tokens: int = 256):
        self._model_id = model_id
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = httpx.Client(timeout=60.0)
        self._rate_limiter = limiter

    @property
    def model_id(self) -> str:
        return self._model_id

    def call(self, prompt: str) -> RawResponse:
        est_tokens = max(len(prompt) // 4, 100)
        self._rate_limiter.wait_if_needed(est_tokens)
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


class CloudflareAdapter(JudgeAdapter):
    """Cloudflare Workers AI REST API Adapter."""

    def __init__(self, api_token: str, account_id: str, model_id: str,
                 limiter: RateLimiter, temperature: float = 0.0, max_tokens: int = 256):
        self._model_id = model_id
        self._api_token = api_token
        self._account_id = account_id
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = httpx.Client(timeout=60.0)
        self._rate_limiter = limiter

    @property
    def model_id(self) -> str:
        return self._model_id

    def call(self, prompt: str) -> RawResponse:
        est_tokens = max(len(prompt) // 4, 100)
        self._rate_limiter.wait_if_needed(est_tokens)
        url = f"https://api.cloudflare.com/client/v4/accounts/{self._account_id}/ai/run/{self._model_id}"
        headers = {
            "Authorization": f"Bearer {self._api_token}",
            "Content-Type": "application/json",
        }
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
        }

        start = time.time()
        for attempt in range(3):
            try:
                resp = self._client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                latency = (time.time() - start) * 1000
                text = data["result"]["response"]
                return RawResponse(self._model_id, text, latency, None)
            except Exception as e:
                if attempt == 2:
                    latency = (time.time() - start) * 1000
                    return RawResponse(self._model_id, "", latency, error=str(e))
                time.sleep(2.0 ** attempt)


def create_adapter(model_name: str, config: dict) -> JudgeAdapter:
    """Factory: create adapter with per-model rate limiter."""
    provider = config.get("provider", "gemini")
    model_id = config.get("model_id", model_name)
    rate_limit = config.get("rate_limit", {})

    limiter = RateLimiter(
        rpm=rate_limit.get("rpm"),
        rpd=rate_limit.get("rpd"),
        tpm=rate_limit.get("tpm"),
        daily_neurons=rate_limit.get("daily_neurons"),
    )

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "")
        return GeminiAdapter(api_key, model_id, limiter=limiter)
    elif provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "")
        return GroqAdapter(api_key, model_id, limiter=limiter)
    elif provider == "cloudflare":
        api_token = os.getenv("CLOUDFLARE_API_TOKEN", "")
        account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
        return CloudflareAdapter(api_token, account_id, model_id, limiter=limiter)
    else:
        raise ValueError(f"Unknown provider: {provider}")
