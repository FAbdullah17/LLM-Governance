"""Synchronous provider adapters, retry accounting, and persistent daily quotas."""
from __future__ import annotations
import logging
import json
import math
import os
import re
import time
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import httpx
from src.utils import ROOT, load_environment, save_json, text_hash

logger = logging.getLogger(__name__)


@dataclass
class RawResponse:
    model_id: str
    raw_text: str
    latency_ms: float
    tokens_used: int | None = None
    error: str | None = None
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class QuotaExceeded(RuntimeError):
    """Stop and resume after quota reset; do not record a fabricated decision."""

    def __init__(self, message, retry_after_seconds=None, scope="daily"):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds
        self.scope = scope


def duration_seconds(value):
    """Parse Retry-After seconds/HTTP dates and Groq reset durations, without eval."""
    if value is None:
        return None
    try:
        parsed = float(value)
        return max(0., parsed) if math.isfinite(parsed) else None
    except (ValueError, TypeError):
        pass
    value = str(value).strip()
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h|d)", value)
    if parts and "".join(n + u for n, u in parts) == value:
        return sum(float(n) * {"ms": .001, "s": 1, "m": 60, "h": 3600, "d": 86400}[u] for n, u in parts)
    try:
        return max(0., parsedate_to_datetime(value).timestamp() - time.time())
    except (ValueError, TypeError, OverflowError):
        return None


class RateLimiter:
    """Persistent local reservations plus separately timestamped provider balances.

    One process per actual model. Local usage excludes unrelated account traffic;
    monetary credits and account-wide neuron balances are not inferred.
    """
    def __init__(self, rpm=None, rpd=None, tpm=None, tpd=None, itpm=None, otpm=None,
                 daily_neurons=None, state_path=None, reset_timezone=None, tpm_basis="total"):
        for value in (rpm, rpd, tpm, tpd, itpm, otpm, daily_neurons):
            if value is not None and (not isinstance(value, int) or value <= 0):
                raise ValueError("Rate limits must be positive integers")
        if tpm_basis not in {"total", "input"}:
            raise ValueError("TPM basis must be total or input")
        if reset_timezone:
            ZoneInfo(reset_timezone)
        self.rpm, self.rpd, self.tpm, self.tpd = rpm, rpd, tpm, tpd
        self.itpm, self.otpm = itpm, otpm
        self.reset_timezone, self.tpm_basis = reset_timezone, tpm_basis
        self.daily_neurons = daily_neurons
        self.state_path = Path(state_path) if state_path else None
        self._req_timestamps = []
        self._token_log = []
        self._input_log, self._output_log = [], []
        self._daily_count = 0
        self._daily_tokens, self._daily_neurons = 0, 0.
        self._provider = {}
        self._reservation = None
        self._day_start = time.time()
        if self.state_path and self.state_path.exists():
            data = json.loads(self.state_path.read_text())
            self._req_timestamps = data["requests"]
            self._token_log = data["tokens"]
            self._daily_count = data["daily_count"]
            self._day_start = data["day_start"]
            self._input_log, self._output_log = data.get("input_tokens", []), data.get("output_tokens", [])
            # Legacy files contain no all-day token/neuron totals. Never invent a
            # fresh balance after an upgrade or erase previously spent requests.
            self._daily_tokens = data.get("daily_tokens", None if self._daily_count else 0)
            self._daily_neurons = data.get("daily_neurons", None if self._daily_count else 0.)
            self._provider = data.get("provider", {})
            if reset_timezone and data.get('limits', {}).get('reset_timezone') != reset_timezone:
                start = datetime.fromtimestamp(time.time(), ZoneInfo(reset_timezone)).replace(hour=0,minute=0,second=0,microsecond=0).timestamp()
                last_activity = max([self._day_start,*self._req_timestamps,*[t for t,_ in self._token_log]])
                if self._day_start < start <= last_activity:
                    # A legacy rolling-day file can contain usage after calendar
                    # midnight. Switching reset rules must not erase that usage.
                    self._day_start = start

    def _next_reset(self):
        if self.reset_timezone:
            now = datetime.fromtimestamp(time.time(), ZoneInfo(self.reset_timezone))
            return (now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)).timestamp()
        return self._day_start + 86400

    def _refresh(self):
        now = time.time()
        reset = now - self._day_start >= 86400
        if self.reset_timezone:
            start = datetime.fromtimestamp(now, ZoneInfo(self.reset_timezone)).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
            reset = self._day_start < start
        if reset:
            self._daily_count, self._daily_tokens, self._daily_neurons = 0, 0, 0.
            self._day_start = start if self.reset_timezone else now
        self._req_timestamps = [t for t in self._req_timestamps if now - t < 60]
        for name in ("_token_log", "_input_log", "_output_log"):
            setattr(self, name, [(t, n) for t, n in getattr(self, name) if now - t < 60])

    @property
    def limits(self):
        return {k: getattr(self, k) for k in ("rpm", "rpd", "tpm", "tpd", "itpm", "otpm", "daily_neurons", "reset_timezone", "tpm_basis")}

    def _save(self):
        if self.state_path:
            save_json({"requests": self._req_timestamps, "tokens": self._token_log,
                       "schema_version": 2, "input_tokens": self._input_log, "output_tokens": self._output_log,
                       "daily_count": self._daily_count, "daily_tokens": self._daily_tokens,
                       "daily_neurons": self._daily_neurons, "day_start": self._day_start,
                       "provider": self._provider, "limits": self.limits}, self.state_path)

    def daily_block(self, total, neurons=0):
        self._refresh()
        if self.rpd and self._daily_count >= self.rpd:
            return "Configured daily request quota reached"
        if self.tpd and (self._daily_tokens is None or self._daily_tokens + total > self.tpd):
            return "Daily token budget unknown for legacy state" if self._daily_tokens is None else "Configured daily token budget reached"
        if self.daily_neurons and (self._daily_neurons is None or self._daily_neurons + neurons > self.daily_neurons):
            return "Daily neuron budget unknown for legacy state" if self._daily_neurons is None else "Configured daily neuron budget reached"
        return None

    def wait_if_needed(self, estimated_tokens=600, *, input_tokens=None, output_tokens=0, neurons=0.):
        if estimated_tokens <= 0 or output_tokens < 0 or neurons < 0:
            raise ValueError("Token reservation must be positive")
        inputs = estimated_tokens - output_tokens if input_tokens is None else input_tokens
        if inputs < 0:
            raise ValueError("Input token reservation must be nonnegative")
        basis = inputs if self.tpm_basis == "input" else estimated_tokens
        for label, amount, cap in (("TPM", basis, self.tpm), ("ITPM", inputs, self.itpm), ("OTPM", output_tokens, self.otpm),
                                   ("TPD", estimated_tokens, self.tpd), ("neurons/day", neurons, self.daily_neurons)):
            if cap and amount > cap:
                raise QuotaExceeded(f"One request exceeds configured {label}; review the fixed output budget", scope="configuration")
        while True:
            self._refresh()
            now = time.time()
            blocked = self.daily_block(estimated_tokens, neurons)
            if blocked:
                raise QuotaExceeded(blocked + "; checkpoint saved", max(1., self._next_reset()-now), "daily")
            waits = []
            if self.rpm and len(self._req_timestamps) >= self.rpm:
                waits.append(60 - (now - self._req_timestamps[0]) + .01)
            for cap, amount, entries in ((self.tpm, basis, self._token_log), (self.itpm, inputs, self._input_log), (self.otpm, output_tokens, self._output_log)):
                if cap and sum(n for _, n in entries) + amount > cap:
                    waits.append(60 - (now - entries[0][0]) + .01)
            for key, amount in (("tokens", basis), ("requests", 1)):
                observed = self._provider.get(key, {})
                if observed.get("reset_at", 0) > now and observed.get("remaining", amount) < amount:
                    waits.append(observed["reset_at"]-now+.01)
            if not waits:
                break
            wait = max(waits)
            if wait > 300:
                raise QuotaExceeded("Provider quota cooldown", wait, "provider")
            logger.info("Quota pacing: waiting %.1fs", min(wait, 60))
            time.sleep(min(wait, 60))
        self._req_timestamps.append(now)
        self._token_log.append((now, basis))
        self._input_log.append((now, inputs))
        self._output_log.append((now, output_tokens))
        self._daily_count += 1
        if self._daily_tokens is not None:
            self._daily_tokens += estimated_tokens
        if self._daily_neurons is not None:
            self._daily_neurons += neurons
        self._reservation = (estimated_tokens, inputs, output_tokens, neurons, basis)
        for key, amount in (("tokens", basis), ("requests", 1)):
            if self._provider.get(key, {}).get('reset_at', 0) > now:
                self._provider[key]['remaining'] = max(0, self._provider[key]['remaining']-amount)
        self._save()

    def reconcile_tokens(self, actual, reserved, *, input_tokens=None, output_tokens=None, neurons=None):
        if actual is None or not self._reservation:
            return
        if type(actual) is not int or actual < 0:
            raise ValueError("Provider token usage must be a nonnegative integer")
        total, inputs, outputs, estimated_neurons, basis = self._reservation
        actual_inputs = inputs if input_tokens is None else input_tokens
        actual_outputs = outputs if output_tokens is None else output_tokens
        actual_basis = actual_inputs if self.tpm_basis == 'input' else actual
        if self._token_log:
            self._token_log[-1] = (time.time(), actual_basis)
            self._input_log[-1] = (time.time(), actual_inputs)
            self._output_log[-1] = (time.time(), actual_outputs)
        if self._daily_tokens is not None:
            self._daily_tokens += actual-total
        if neurons is not None and self._daily_neurons is not None:
            self._daily_neurons += neurons-estimated_neurons
        self._reservation = None
        self._save()

    def observe_headers(self, headers):
        now = time.time()
        for key, cap_name in (("requests", "rpd"), ("tokens", "tpm")):
            try:
                limit = int(headers[f"x-ratelimit-limit-{key}"])
                remaining = max(0, int(headers[f"x-ratelimit-remaining-{key}"]))
                reset = duration_seconds(headers.get(f"x-ratelimit-reset-{key}"))
            except (KeyError, TypeError, ValueError):
                continue
            if limit <= 0:
                continue
            cap = getattr(self, cap_name)
            setattr(self, cap_name, min(cap, limit) if cap else limit)
            self._provider[key] = {"limit": limit, "remaining": remaining, "reported_remaining": remaining, "observed_at": now,
                                   "reset_at": now + reset if reset is not None else now}
        self._save()

    def snapshot(self):
        self._refresh()
        def balance(cap, used):
            return None if cap is None or used is None else max(0, cap-used)
        return {"limits": self.limits, "local": {"requests_used_today": self._daily_count,
            "requests_remaining_today": balance(self.rpd, self._daily_count),
            "tokens_used_today": self._daily_tokens, "tokens_remaining_today": balance(self.tpd, self._daily_tokens),
            "neurons_used_today": self._daily_neurons, "neurons_remaining_today": balance(self.daily_neurons, self._daily_neurons),
            "tokens_remaining_minute": balance(self.tpm, sum(n for _, n in self._token_log)),
            "reset_at": self._next_reset()}, "provider": {key: {**value, "fresh": value.get("reset_at", 0)>time.time()}
            for key, value in self._provider.items()}, "account_credit_balance": None}


class JudgeAdapter(ABC):
    @abstractmethod
    def call(self, prompt: str) -> RawResponse: ...

    @property
    @abstractmethod
    def model_id(self) -> str: ...

    @property
    def settings(self) -> dict:
        return {"model_id": self.model_id}

    def close(self):
        return None


class _HTTPAdapter(JudgeAdapter):
    def __init__(self, model_id, limiter, temperature=0., max_tokens=512, client=None,
                 max_retries=3, context_window=None, **kwargs):
        if not math.isfinite(temperature) or not 0 <= temperature <= 2 or max_tokens < 1 or max_retries < 1:
            raise ValueError("Invalid generation parameters")
        self._model_id, self._rate_limiter = model_id, limiter
        self._configured_limits = dict(limiter.limits)
        self._temperature, self._max_tokens = temperature, max_tokens
        self._client = client or httpx.Client(timeout=90.)
        self._max_retries, self._context_window = max_retries, context_window
        self._extra = kwargs

    @property
    def model_id(self):
        return self._model_id

    @property
    def settings(self):
        return {"model_id": self.model_id, "provider": self.__class__.__name__,
                "temperature": self._temperature, "max_tokens": self._max_tokens,
                "context_window": self._context_window, "rate_limits": self._configured_limits, **self._extra}

    def estimate(self, prompt):
        inputs = max(len(prompt.encode('utf-8')) // 3, 1) + 64
        neurons = 0.
        if self._rate_limiter.daily_neurons:
            pricing = self._extra.get('neuron_rates')
            if not pricing:
                raise QuotaExceeded('Neuron budget requires explicit per-model token pricing', scope='configuration')
            neurons = ((len(prompt.encode('utf-8')) + 512) * pricing['input_per_million']
                       + self._max_tokens * pricing['output_per_million']) / 1_000_000
        return {'estimated_tokens': inputs+self._max_tokens, 'input_tokens': inputs,
                'output_tokens': self._max_tokens, 'neurons': neurons}

    def can_fit_today(self, prompt):
        reservation = self.estimate(prompt)
        return self._rate_limiter.daily_block(reservation['estimated_tokens'], reservation['neurons']) is None

    def _usage(self, data):
        usage = data.get('usageMetadata') or data.get('usage') or data.get('result', {}).get('usage', {})
        inputs = usage.get('promptTokenCount', usage.get('prompt_tokens'))
        outputs = usage.get('candidatesTokenCount', usage.get('completion_tokens'))
        if outputs is not None:
            outputs += usage.get('thoughtsTokenCount', 0)
        if any(v is not None and (type(v) is not int or v < 0) for v in (inputs, outputs)):
            raise ValueError('Invalid provider token usage')
        return inputs, outputs

    def close(self):
        try:
            self._client.close()
        finally:
            lock = getattr(self, '_quota_lock', None)
            if lock:
                lock.close()
                self._quota_lock = None

    @abstractmethod
    def _request(self, prompt): ...

    @abstractmethod
    def _decode(self, data): ...

    def call(self, prompt):
        reservation = self.estimate(prompt)
        reserved = reservation['estimated_tokens']
        if self._context_window and reserved > self._context_window:
            raise ValueError("Prompt and output reservation exceed configured context window")
        url, headers, payload = self._request(prompt)
        start = time.monotonic()
        for attempt in range(self._max_retries):
            self._rate_limiter.wait_if_needed(**reservation)
            try:
                response = self._client.post(url, headers=headers, json=payload)
                self._rate_limiter.observe_headers(response.headers)
                response.raise_for_status()
                data = response.json()
                text, tokens, finish = self._decode(data)
                inputs, outputs = self._usage(data)
                if tokens is not None and inputs is not None and outputs is not None and inputs+outputs>tokens:
                    raise ValueError('Inconsistent provider token usage')
                pricing = self._extra.get('neuron_rates')
                neurons = None
                if pricing and tokens is not None:
                    neurons = ((inputs * pricing['input_per_million'] + outputs * pricing['output_per_million']
                                + max(0,tokens-inputs-outputs)*max(pricing.values())) / 1_000_000
                               if inputs is not None and outputs is not None
                               else tokens * max(pricing.values()) / 1_000_000)
                self._rate_limiter.reconcile_tokens(tokens, reserved, input_tokens=inputs, output_tokens=outputs, neurons=neurons)
                if finish in {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "RECITATION", "SPII", "MODEL_ARMOR", "content_filter"}:
                    return RawResponse(self.model_id, text or "", (time.monotonic()-start)*1000, tokens, None, finish)
                if not isinstance(text, str) or not text.strip():
                    return RawResponse(self.model_id, "", (time.monotonic()-start)*1000,
                                       tokens, "empty_or_filtered_response", finish)
                if finish in {"length", "MAX_TOKENS"}:
                    return RawResponse(self.model_id, text, (time.monotonic()-start)*1000,
                                       tokens, "output_truncated", finish)
                return RawResponse(self.model_id, text, (time.monotonic()-start)*1000, tokens, None, finish, inputs, outputs)
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                error = f"http_{status}"  # Never persist credentials, URLs, or provider echo bodies.
                retryable = status == 429 or status >= 500
                delay = duration_seconds(exc.response.headers.get("retry-after")) or 0.
                daily = False
                try:
                    # Inspect only quota metadata. Never persist provider echo bodies.
                    body = exc.response.json().get('error', {})
                    metadata = json.dumps({'message': body.get('message', ''), 'details': body.get('details', [])})
                    daily = bool(re.search(r'\b(tpd|rpd|daily)\b|per[_ ]?day', metadata, re.I))
                    for detail in body.get('details', []):
                        if isinstance(detail, dict):
                            delay = max(delay, duration_seconds(detail.get('retryDelay')) or 0.)
                except (ValueError, AttributeError, TypeError):
                    pass
                if status == 429:
                    if daily or delay > 300 or attempt + 1 == self._max_retries:
                        cooldown = delay or (max(1., self._rate_limiter._next_reset()-time.time()) if daily else 60.)
                        raise QuotaExceeded('Provider daily quota reached' if daily else 'Provider rate limit cooldown', cooldown,
                                            'daily' if daily else 'minute') from None
                elif delay > 300:
                    raise QuotaExceeded('Provider service cooldown', delay, 'service') from None
            except httpx.RequestError:
                error, retryable, delay = "transport_error", True, 0
            except (KeyError, IndexError, TypeError, ValueError, AttributeError):
                error, retryable, delay = "invalid_provider_response", False, 0
            if not retryable or attempt + 1 == self._max_retries:
                return RawResponse(self.model_id, "", (time.monotonic()-start)*1000, error=error)
            time.sleep(max(2 ** attempt, delay))


class GeminiAdapter(_HTTPAdapter):
    def __init__(self, api_key, model_id, limiter, **kwargs):
        if not api_key:
            raise ValueError("Missing GEMINI_API_KEY")
        self._api_key = api_key
        super().__init__(model_id, limiter, **kwargs)

    def _request(self, prompt):
        generation = {"temperature": self._temperature, "maxOutputTokens": self._max_tokens}
        if self._extra.get("json_mode", False):
            generation["responseMimeType"] = "application/json"
        if "thinking_level" in self._extra:
            generation.setdefault("thinkingConfig", {})["thinkingLevel"] = self._extra["thinking_level"]
        if "thinking_budget" in self._extra:
            generation.setdefault("thinkingConfig", {})["thinkingBudget"] = self._extra["thinking_budget"]
        return (f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_id}:generateContent",
                {"x-goog-api-key": self._api_key},
                {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": generation})

    def _decode(self, data):
        blocked = data.get("promptFeedback", {}).get("blockReason")
        if blocked:
            return "", data.get("usageMetadata", {}).get("totalTokenCount"), blocked
        candidate = data.get("candidates", [{}])[0]
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought", False))
        return text, data.get("usageMetadata", {}).get("totalTokenCount"), candidate.get("finishReason")


class GroqAdapter(_HTTPAdapter):
    def __init__(self, api_key, model_id, limiter, **kwargs):
        if not api_key:
            raise ValueError("Missing GROQ_API_KEY")
        self._api_key = api_key
        super().__init__(model_id, limiter, **kwargs)

    def _request(self, prompt):
        payload = {"model": self.model_id, "messages": [{"role": "user", "content": prompt}],
                   "temperature": self._temperature, "max_completion_tokens": self._max_tokens}
        if self._extra.get("json_mode", False):
            payload["response_format"] = {"type": "json_object"}
        for key in ("reasoning_effort", "reasoning_format"):
            if key in self._extra:
                payload[key] = self._extra[key]
        return "https://api.groq.com/openai/v1/chat/completions", {"Authorization": f"Bearer {self._api_key}"}, payload

    def _decode(self, data):
        choice = data["choices"][0]
        return choice["message"].get("content", ""), data.get("usage", {}).get("total_tokens"), choice.get("finish_reason")


class ZaiAdapter(GroqAdapter):
    """Standard Z.ai API for the explicitly selected free Flash model."""

    def call(self, prompt):
        # Free Flash serves one request at a time. Leave a small quiet period
        # after each completed call instead of immediately sending a burst.
        start = time.monotonic()
        wait = getattr(self, '_next_call_at', start) - start
        if wait > 0:
            logger.info('Z.ai sequential pacing: waiting %.1fs', wait)
            time.sleep(wait)
        try:
            response = super().call(prompt)
            response.latency_ms = (time.monotonic() - start) * 1000
            return response
        finally:
            self._next_call_at = time.monotonic() + 2.

    def _request(self, prompt):
        return ('https://api.z.ai/api/paas/v4/chat/completions',
                {'Authorization': f'Bearer {self._api_key}'},
                {'model': self.model_id, 'messages': [{'role': 'user', 'content': prompt}],
                 'temperature': self._temperature, 'max_tokens': self._max_tokens,
                 'thinking': {'type': self._extra.get('thinking_type', 'disabled')}})


class CloudflareAdapter(_HTTPAdapter):
    def __init__(self, api_token, account_id, model_id, limiter, **kwargs):
        if not api_token or not account_id:
            raise ValueError("Missing CLOUDFLARE_API_TOKEN or CLOUDFLARE_ACCOUNT_ID")
        self._api_token, self._account_id = api_token, account_id
        super().__init__(model_id, limiter, **kwargs)

    def _request(self, prompt):
        return (f"https://api.cloudflare.com/client/v4/accounts/{self._account_id}/ai/run/{self.model_id}",
                {"Authorization": f"Bearer {self._api_token}"},
                {"messages": [{"role": "user", "content": prompt}], "temperature": self._temperature,
                 "max_tokens": self._max_tokens})

    def _decode(self, data):
        if data.get("success") is False:
            raise ValueError("Provider reported failure")
        result = data["result"]
        output = result.get("response")
        finish = None
        if isinstance(output, dict):
            output = json.dumps(output)
        if output is None and result.get("choices"):
            choice = result["choices"][0]
            output = choice.get("message", {}).get("content", "")
            finish = choice.get("finish_reason")
        return output or "", result.get("usage", {}).get("total_tokens"), finish


def create_adapter(model_name: str, config: dict, *, state_dir=ROOT / ".state/rate_limits", client=None) -> JudgeAdapter:
    load_environment()
    provider = config["provider"]
    model_id = config.get("model_id", model_name)
    state = Path(state_dir) / f"{text_hash(provider + ':' + model_id)[:20]}.json" if state_dir else None
    lock = None
    if state:
        import fcntl
        state.parent.mkdir(parents=True, exist_ok=True)
        lock = state.with_suffix('.quota.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            raise RuntimeError('Another process is using this provider/model quota ledger') from None
    try:
        limiter = RateLimiter(**{k: v for k, v in config.get("rate_limit", {}).items()
                                 if k in {"rpm", "rpd", "tpm", "tpd", "itpm", "otpm", "daily_neurons"}}, state_path=state,
                              reset_timezone=config.get('daily_reset_timezone'), tpm_basis=config.get('tpm_basis', 'total'))
    except BaseException:
        if lock:lock.close()
        raise
    kwargs = {"temperature": config.get("temperature", 0.), "max_tokens": config.get("max_tokens", 512),
              "context_window": config.get("context_window"), "client": client,
              "max_retries": config.get("max_retries", 3), **config.get("request_options", {})}
    if config.get('neuron_rates'):
        kwargs['neuron_rates'] = config['neuron_rates']
    try:
        if provider == "gemini":
            adapter = GeminiAdapter(os.getenv("GEMINI_API_KEY"), model_id, limiter, **kwargs)
        elif provider == "groq":
            adapter = GroqAdapter(os.getenv("GROQ_API_KEY"), model_id, limiter, **kwargs)
        elif provider == "zai":
            if not os.getenv('GLM_API_KEY'):
                raise ValueError('Missing GLM_API_KEY')
            adapter = ZaiAdapter(os.environ['GLM_API_KEY'], model_id, limiter, **kwargs)
        elif provider == "cloudflare":
            adapter = CloudflareAdapter(os.getenv("CLOUDFLARE_API_TOKEN"), os.getenv("CLOUDFLARE_ACCOUNT_ID"), model_id, limiter, **kwargs)
        else:
            raise ValueError(f"Unknown provider: {provider}")
    except BaseException:
        if lock:lock.close()
        raise
    adapter._quota_lock = lock
    return adapter
