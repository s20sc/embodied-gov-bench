"""GLM client for V18 task 01 saycan_real.

Wraps `zhipuai.ZhipuAI` with the GLM Coding Plan endpoint
(https://open.bigmodel.cn/api/coding/paas/v4) and adds:
  - retry with exponential backoff on transient errors
  - per-call latency + token logging
  - graceful degrade contract: on persistent failure, return None so the
    caller can fall back to its own default ranking
  - simple per-process call counter for end-of-run audit

Default model is `glm-5.1` (per V's task 01 decision: glm-5.1 if available,
else glm-4.5). The wrapper accepts both models and exposes the actual model
returned by the API for trace recording.

Env overrides:
  ZHIPUAI_API_KEY    : the API key (required)
  ZHIPUAI_API_KEY_PATH : optional file or directory path. If it points to a
                         directory, the directory basename is used as the key.
  ZHIPUAI_BASE_URL   : optional; defaults to the Coding Plan endpoint
  GLM_MODEL          : optional; defaults to glm-5.1
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/coding/paas/v4"
# glm-4.5 reverted from glm-5.1 after on-prompt benchmark: glm-4.5 averages
# 20s per saycan call, glm-5.1 averages 54s (real saycan prompt triggers
# heavier thinking on 5.1, even though hello-world looked fast).
DEFAULT_MODEL = "glm-4.5"
DEFAULT_MAX_RETRIES = 4
DEFAULT_BACKOFF_BASE = 1.5  # seconds; doubles each retry


def _load_key_from_bashrc() -> Optional[str]:
    """Parse ~/.bashrc for `export ZHIPUAI_API_KEY=...`.

    Some shells return early on
    non-interactive shells, so some non-interactive shells do not see exported keys
    even when it is exported. Grab it directly from the file as a last resort.
    """
    bashrc = os.path.expanduser("~/.bashrc")
    if not os.path.exists(bashrc):
        return None
    try:
        with open(bashrc, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("export ZHIPUAI_API_KEY="):
                    raw = line.split("=", 1)[1].strip()
                    return raw.strip('"').strip("'")
    except OSError:
        return None
    return None


def _load_key_from_path_env() -> Optional[str]:
    """Load a key from ZHIPUAI_API_KEY_PATH."""
    raw = os.environ.get("ZHIPUAI_API_KEY_PATH")
    if not raw:
        return None
    p = Path(raw).expanduser()
    try:
        if p.is_dir():
            return p.name.strip() or None
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "ZHIPUAI_API_KEY" in line and "=" in line:
                    line = line.split("=", 1)[1].strip()
                return line.strip('"').strip("'") or None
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


class GLMClient:
    """Thin wrapper around `zhipuai.ZhipuAI` with retry and graceful degrade."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        timeout: float = 60.0,
    ):
        api_key = api_key or os.environ.get("ZHIPUAI_API_KEY")
        if not api_key:
            api_key = _load_key_from_path_env()
            if api_key:
                os.environ["ZHIPUAI_API_KEY"] = api_key
        if not api_key:
            api_key = _load_key_from_bashrc()
            if api_key:
                os.environ["ZHIPUAI_API_KEY"] = api_key
        if not api_key:
            raise RuntimeError(
                "ZHIPUAI_API_KEY not set. Either pass api_key=, export it, "
                "set ZHIPUAI_API_KEY_PATH to a key file/dir, or put "
                "`export ZHIPUAI_API_KEY=...` in ~/.bashrc."
            )
        base_url = base_url or os.environ.get("ZHIPUAI_BASE_URL", DEFAULT_BASE_URL)

        from zhipuai import ZhipuAI
        self._client = ZhipuAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.model = model
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.stats = CallStats()
        self._rng = random.Random(42)
        logger.info(
            "GLMClient ready: model=%s base_url=%s max_retries=%d",
            model, base_url, max_retries,
        )

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        seed: int = 42,
        temperature: float = 0.0,
        request_format_json: bool = True,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        """Call the chat endpoint and return (parsed_json, meta).

        On success: parsed_json is a dict, meta has tokens + latency + model.
        On persistent failure: parsed_json is None, meta records the error.
        Caller is expected to apply its own fallback when parsed_json is None.
        """
        self.stats.n_calls += 1
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "seed": seed,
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
                # Strip markdown fences in case the model wraps the JSON.
                stripped = content.strip()
                if stripped.startswith("```"):
                    lines = stripped.splitlines()
                    if lines[0].startswith("```"):
                        lines = lines[1:]
                    if lines and lines[-1].startswith("```"):
                        lines = lines[:-1]
                    stripped = "\n".join(lines).strip()
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError as e:
                    raise ValueError(
                        f"GLM returned non-JSON content: {stripped[:200]!r}"
                    ) from e

                usage = getattr(response, "usage", None)
                meta: Dict[str, Any] = {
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
                err_class = type(e).__name__
                err_msg = f"{err_class}: {str(e)[:200]}"
                self.stats.last_error = err_msg
                logger.warning(
                    "GLM call attempt %d/%d failed: %s",
                    attempt + 1, self.max_retries + 1, err_msg,
                )
                if attempt < self.max_retries:
                    sleep_s = (self.backoff_base ** attempt) + self._rng.uniform(0, 0.5)
                    time.sleep(sleep_s)

        self.stats.n_fallback += 1
        self.stats.error_log.append(self.stats.last_error or "unknown")
        meta = {
            "model": self.model,
            "fallback": True,
            "attempts": self.max_retries + 1,
            "last_error": self.stats.last_error,
        }
        return None, meta


def build_default_client() -> GLMClient:
    """Construct a GLMClient using env vars (and DEFAULT_BASE_URL fallback)."""
    return GLMClient(
        model=os.environ.get("GLM_MODEL", DEFAULT_MODEL),
    )
