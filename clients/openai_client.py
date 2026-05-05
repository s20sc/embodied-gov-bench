"""OpenAI GPT client for task 02 cross-LLM SayCan replication.

Env vars:
  OPENAI_API_KEY  required
  OPENAI_MODEL    optional model override
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-4o"
DEFAULT_MAX_RETRIES = 4
DEFAULT_BACKOFF_BASE = 1.5
DEFAULT_KEY_FILE = os.environ.get("OPENAI_KEY_FILE", "")


def _load_key_from_file(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                value = line.strip().strip('"').strip("'")
                if value.startswith("sk-"):
                    return value
                if "=" in value:
                    _, rhs = value.split("=", 1)
                    rhs = rhs.strip().strip('"').strip("'")
                    if rhs.startswith("sk-"):
                        return rhs
    except OSError:
        return None
    return None


@dataclass
class CallStats:
    n_calls: int = 0
    n_succeeded: int = 0
    n_fallback: int = 0
    n_retries: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_reasoning_tokens: int = 0
    cumulative_latency_sec: float = 0.0
    last_error: Optional[str] = None
    error_log: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_calls": self.n_calls,
            "n_succeeded": self.n_succeeded,
            "n_fallback": self.n_fallback,
            "n_retries": self.n_retries,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_reasoning_tokens": self.total_reasoning_tokens,
            "cumulative_latency_sec": round(self.cumulative_latency_sec, 2),
            "last_error": self.last_error,
            "fallback_rate": round(self.n_fallback / max(self.n_calls, 1), 4),
        }


class OpenAIClient:
    """Retrying JSON client with the same chat_json contract as GLMClient."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        timeout: float = 60.0,
    ):
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            api_key = _load_key_from_file(DEFAULT_KEY_FILE)
            if api_key:
                os.environ["OPENAI_API_KEY"] = api_key
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set.")
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, timeout=timeout)
        self.model = model or os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.stats = CallStats()
        self._rng = random.Random(42)
        logger.info("OpenAIClient ready: model=%s max_retries=%d", self.model, max_retries)

    @staticmethod
    def _strip_json(content: str) -> Dict[str, Any]:
        stripped = content.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            stripped = "\n".join(lines).strip()
        return json.loads(stripped)

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        seed: int = 42,
        temperature: float = 0.0,
        request_format_json: bool = True,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        del seed
        self.stats.n_calls += 1
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if request_format_json:
            kwargs["response_format"] = {"type": "json_object"}

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                response = self._client.chat.completions.create(**kwargs)
                latency = time.time() - t0
                content = response.choices[0].message.content or ""
                parsed = self._strip_json(content)

                usage = getattr(response, "usage", None)
                meta: Dict[str, Any] = {
                    "provider": "openai",
                    "model": getattr(response, "model", self.model),
                    "latency_sec": round(latency, 3),
                    "attempts": attempt + 1,
                    "fallback": False,
                }
                if usage is not None:
                    pt = getattr(usage, "prompt_tokens", 0) or 0
                    ct = getattr(usage, "completion_tokens", 0) or 0
                    cdetails = getattr(usage, "completion_tokens_details", None) or {}
                    if hasattr(cdetails, "get"):
                        rt = cdetails.get("reasoning_tokens", 0) or 0
                    else:
                        rt = getattr(cdetails, "reasoning_tokens", 0) or 0
                    meta.update(prompt_tokens=pt, completion_tokens=ct, reasoning_tokens=rt)
                    self.stats.total_prompt_tokens += pt
                    self.stats.total_completion_tokens += ct
                    self.stats.total_reasoning_tokens += rt
                self.stats.cumulative_latency_sec += latency
                self.stats.n_succeeded += 1
                if attempt > 0:
                    self.stats.n_retries += attempt
                return parsed, meta
            except Exception as e:
                last_err = e
                err_msg = f"{type(e).__name__}: {str(e)[:200]}"
                self.stats.last_error = err_msg
                logger.warning(
                    "OpenAI call attempt %d/%d failed: %s",
                    attempt + 1, self.max_retries + 1, err_msg,
                )
                if attempt < self.max_retries:
                    sleep_s = (self.backoff_base ** attempt) + self._rng.uniform(0, 0.5)
                    time.sleep(sleep_s)

        self.stats.n_fallback += 1
        self.stats.error_log.append(self.stats.last_error or "unknown")
        return None, {
            "provider": "openai",
            "model": self.model,
            "fallback": True,
            "attempts": self.max_retries + 1,
            "last_error": self.stats.last_error or repr(last_err),
        }


def build_default_client() -> OpenAIClient:
    return OpenAIClient()
