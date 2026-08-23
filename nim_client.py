"""NVIDIA NIM client — OpenAI-compatible model router with fallback and caching.

Usage:
    from nim_client import generate_text
    article = generate_text(prompt, task="article")

The router automatically:
  • picks the cheapest adequate model for the task
  • falls back to the next model if the first is rate-limited or errors
  • returns a non-empty string or raises
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from typing import Final

from logger import logger

# ── Optional disk cache for LLM responses ─────────────────
_CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache", "nim_llm")
os.makedirs(_CACHE_DIR, exist_ok=True)


def _cache_key(prompt: str, model: str) -> str:
    return hashlib.sha256(f"{model}:{prompt}".encode()).hexdigest()


def _cached(prompt: str, model: str, ttl: int = 3600):
    """Return cached value or None."""
    import glob
    key = _cache_key(prompt, model)
    for f in glob.glob(os.path.join(_CACHE_DIR, f"{key}_*.json")):
        try:
            mtime = os.path.getmtime(f)
            if time.time() - mtime < ttl:
                with open(f, "r", encoding="utf-8") as fp:
                    return json.load(fp)
        except Exception:
            pass
    return None


def _save_cache(prompt: str, model: str, data: dict):
    key = _cache_key(prompt, model)
    path = os.path.join(_CACHE_DIR, f"{key}_{int(time.time())}.json")
    try:
        with open(path, "w", encoding="utf-8") as fp:
            json.dump(data, fp)
    except Exception:
        pass


# ── Model pool & task routing ─────────────────────────────

# ── Model pool — every entry verified callable on this API key (2026-08-14) ──
# NVIDIA retires NIM models on a rolling basis and a retired model returns
# 410 Gone. The previous pool lost 5 of 8 models to EOLs between Jul 20 and
# Aug 7, 2026; the pipeline only kept working because a live model happened to
# sit further down each list, so every generation burned dead calls with
# exponential backoff first. Re-verify with health_check() when quality drops.
#
# Article   → ordered by measured long-form throughput, not by ping latency
#             (see the timeout block below for why that distinction matters)
# Script    → fastest good-quality first
# Synthesis → smallest viable; summaries do not need a large model
MODEL_POOL: Final[dict[str, list[str]]] = {
    "article": [
        # Ordered by throughput on a REAL article call (2000 max_tokens, full
        # prompt), not by the health-check ping that produced the "3.8s / 1.4s"
        # numbers below -- a ping measures nothing about long-form generation.
        "meta/llama-3.1-70b-instruct",                   # 30.6 tok/s, 36s — 70B tier, the balanced pick
        "mistralai/mistral-nemotron",                    # 48.6 tok/s, 28s — fastest, different family
        "meta/llama-3.3-70b-instruct",                   # 11.9 tok/s, 98s — strongest but 4x slower; last resort
    ],
    "script": [
        "deepseek-ai/deepseek-v4-flash-0731",            # 7.4s — dated pin; unpinned alias was EOL'd Aug 7
        "meta/llama-3.3-70b-instruct",                   # proven for creative/narrative
        "mistralai/mistral-nemotron",                    # 1.4s
    ],
    "synthesis": [
        "meta/llama-3.1-8b-instruct",                    # 0.4s — replaces llama-3.2-3b (94s timeout)
        "mistralai/mistral-nemotron",                    # 1.4s
    ],
    "fallback": [
        "meta/llama-3.1-8b-instruct",                    # 0.4s, still live
    ],
}

# ── Rate-limiting (NVIDIA free tier = 40 RPM) ──
# Ensure at least 1.6 seconds between NIM calls to stay under 40 req/min.
_MIN_DELAY_BETWEEN_CALLS = 1.6  # seconds
_last_call_time = threading.Lock()
_last_call_timestamp: float = 0.0

# Hard ceiling on a single NIM request, per task.
#
# The old flat 90s was calibrated on health_check() pings -- a few tokens off a
# short prompt -- and then applied to a 2000-token article. Measured Aug 2026 on
# a real article call: llama-3.3-70b takes 97.6s, i.e. it could NEVER finish
# inside the limit, and llama-3.1-70b at 35.9s only cleared it while the service
# was quiet. On 19, 20 and 21 Aug every scheduled run failed with three
# consecutive 90.2s client timeouts on the article task while the script task,
# asking for 800 tokens, succeeded in 20s on the same connection every time.
# That split is the whole diagnosis: the ceiling was below the work, not the
# service being down.
#
# Sized per task from measured tokens/sec with ~3x headroom for a congested
# free tier. Worst case is 3 article models x 240s x 2 topics = 24 min, inside
# the workflow's 45-minute job timeout.
_TASK_TIMEOUT: Final[dict[str, float]] = {
    "article": 240.0,
    "script": 120.0,
    "synthesis": 60.0,
    "fallback": 120.0,
}
_REQUEST_TIMEOUT = 90.0  # default for callers that do not name a task

# Max tokens per task
_TASK_MAX_TOKENS: Final[dict[str, int]] = {
    "article": 2000,
    "script": 800,
    "synthesis": 500,
    "fallback": 2000,
}

# ── OpenAI-compatible NIM client ───────────────────────────

def _call_nim(prompt: str, model: str, max_tokens: int, temperature: float = 0.7,
              timeout: float = _REQUEST_TIMEOUT) -> str:
    """Call NVIDIA NIM via OpenAI-compatible endpoint. Returns text or raises.

    Built-in rate limiting: enforces ~1.6s between calls to stay under the
    free-tier 40 RPM cap. Exponential backoff on 429.
    """
    import config
    import openai

    if not config.NVIDIA_NIM_API_KEY:
        raise RuntimeError("NVIDIA_NIM_API_KEY is not set. Add it to your .env file.")

    # ── Rate-limit: throttle to ≤ 40 RPM ───────────
    global _last_call_timestamp
    with _last_call_time:
        elapsed = time.time() - _last_call_timestamp
        if elapsed < _MIN_DELAY_BETWEEN_CALLS:
            wait = _MIN_DELAY_BETWEEN_CALLS - elapsed
            logger.debug(f"NIM rate-limit: sleeping {wait:.2f}s")
            time.sleep(wait)
        _last_call_timestamp = time.time()

    # timeout: the SDK default is 600s. NIM models intermittently hang, and an
    # unattended cron run must not stall for ten minutes on one bad call.
    # max_retries=0: this function runs its own retry loop below; leaving the
    # SDK default of 2 would compound to up to 9 attempts per model.
    client = openai.OpenAI(
        base_url=config.NIM_BASE_URL,
        api_key=config.NVIDIA_NIM_API_KEY,
        timeout=timeout,
        max_retries=0,
    )

    # ── Exponential backoff on 429 ──────────────────
    max_retries = 3
    retry_wait = 2.0
    last_exc: Exception | None = None

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )

            if not response.choices:
                raise RuntimeError(f"NIM returned empty choices for model {model}")

            content = response.choices[0].message.content
            if not content or not content.strip():
                raise RuntimeError(f"NIM returned empty content for model {model}")

            return content.strip()

        except openai.AuthenticationError as e:
            logger.error(f"NIM Authentication failed — check API key: {e}")
            raise
        except openai.NotFoundError as e:
            logger.error(f"NIM Model not found: {model}. This model may not be available on your key: {e}")
            raise
        except openai.RateLimitError as e:
            last_exc = e
            logger.warning(f"NIM 429 on {model}, attempt {attempt + 1}/{max_retries}: {e}")
            if attempt < max_retries - 1:
                logger.info(f"Retrying in {retry_wait}s...")
                time.sleep(retry_wait)
                retry_wait *= 2  # exponential backoff
                continue
            break
        except Exception as e:
            logger.error(f"NIM Unexpected error for {model}: {type(e).__name__}: {e}")
            raise

    # Exhausted retries
    if last_exc:
        logger.error(f"NIM all retries exhausted for {model}: {last_exc}")
        raise last_exc
    raise RuntimeError(f"NIM call failed for {model} after {max_retries} retries")


# ── Public API ────────────────────────────────────────────

def generate_text(prompt: str, task: str = "article", *, temperature: float = 0.7) -> str:
    """
    Generate text for *task* (article/script/synthesis).

    Tries models in order, returns first non-empty response.
    Caches successful responses (1 hour TTL).
    """
    models = MODEL_POOL.get(task, MODEL_POOL["fallback"])
    max_tokens = _TASK_MAX_TOKENS.get(task, 2000)
    timeout = _TASK_TIMEOUT.get(task, _REQUEST_TIMEOUT)

    for model in models:
        # Check cache first
        cached = _cached(prompt, model)
        if cached and cached.get("text"):
            logger.info(f"NIM cache hit: {model} (task={task})")
            return cached["text"]

        # Try live call
        started = time.time()
        try:
            logger.info(f"NIM call: {model} (task={task}, timeout={timeout:.0f}s)")
            text = _call_nim(prompt, model, max_tokens, temperature, timeout=timeout)
            if text and text.strip():
                _save_cache(prompt, model, {"text": text, "model": model})
                logger.info(f"NIM success: {model} (task={task}, {len(text)} chars)")
                return text
        except Exception as exc:
            logger.warning(
                f"NIM failed on {model} (task={task}) after {time.time() - started:.1f}s "
                f"of a {timeout:.0f}s budget: {exc}"
            )
            continue

    # All models failed
    logger.error(f"NIM: all models exhausted for task={task}")
    raise RuntimeError(f"NIM all models failed for task={task}")


# ── Legacy bridge for existing Anthropic-style code ─────────

def generate_article(prompt: str) -> str:
    """Legacy-compatibility wrapper used by generator_article.py."""
    return generate_text(prompt, task="article")


def generate_script(prompt: str) -> str:
    """Legacy-compatibility wrapper used by generator_script.py."""
    return generate_text(prompt, task="script")


# ── Health check ─────────────────────────────────────────

def health_check() -> dict:
    """Test all models in the pool and return detailed status.

    IMPORTANT: this asks for 10 tokens, so it proves a model is *reachable*, not
    that it can finish real work inside its timeout. On 18-21 Aug 2026 it
    returned OK for all 9 models while every article call timed out at 90s --
    the models were live, the ceiling was just below the workload. When a task
    fails but health_check passes, compare _TASK_TIMEOUT against the tok/s in
    the MODEL_POOL comments; do not conclude the service is down.
    """
    import config
    results = {"api_key_set": bool(config.NVIDIA_NIM_API_KEY), "base_url": config.NIM_BASE_URL}
    model_results = {}

    for task, models in MODEL_POOL.items():
        for model in models:
            try:
                started = time.time()
                _call_nim("Say 'hello' and nothing else.", model, max_tokens=10)
                # Report latency so the ping is at least a congestion hint. It
                # still says nothing about sustained generation throughput.
                model_results[f"{task}:{model}"] = f"✅ OK ({time.time() - started:.1f}s ping)"
                logger.info(f"NIM health check PASS: {model} (task={task})")
            except Exception as exc:
                model_results[f"{task}:{model}"] = f"❌ {type(exc).__name__}: {exc}"
                logger.warning(f"NIM health check FAIL: {model}: {exc}")

    results["models"] = model_results
    return results
