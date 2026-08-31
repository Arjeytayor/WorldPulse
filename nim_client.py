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
    # Re-measured 2026-08-31 with reasoning disabled (see _MODEL_EXTRA_BODY),
    # 3 runs per model on the REAL prompts. Ordered by measured reliability
    # first and wall time second.
    #
    # The 2026-08-29 ordering that produced this pool was wrong, and the reason
    # is worth keeping: it ranked on speed and word count without ever READING
    # an output. nemotron-3-super was logged as "1185 words, verbose" and
    # lightning as "503 words, best script output" -- those were not verbose
    # answers, they were the models' reasoning traces, and on 30 Aug that pool
    # published 13.7kB of a model planning an article instead of an article.
    # Word count was the tell and it was sitting in the data, unread.
    #
    # Every model previously in this pool was Meta, and NVIDIA retired all three
    # at one timestamp (EOL 2026-08-26T09:00Z). Each pool now spans at least two
    # vendors so a single vendor decision cannot empty it again.
    "article": [
        "openai/gpt-oss-120b",                           # 7.7-13.6s, 506-592 words, 0/3 leaked, 3/3 in spec
        "nvidia/nemotron-3-super-120b-a12b",             # 12-36s, 458-527 words, 0/3 leaked (503s occasionally)
        "nvidia/nemotron-3.5-lightning-30b-a3b",         # third pick, depth only — tuned for the script prompt
    ],
    "script": [
        "nvidia/nemotron-3.5-lightning-30b-a3b",         # 1.7-4.3s, 132-152 words, 0/3 leaked (3/3 leaked untoggled)
        "openai/gpt-oss-120b",                           # second vendor; 8.5s at 2500 tokens
    ],
    "synthesis": [
        "nvidia/nemotron-3.5-lightning-30b-a3b",         # 49 tok/s
        "openai/gpt-oss-120b",                           # 130 tok/s on short output
    ],
    "fallback": [
        # Was meta/llama-3.1-8b-instruct, which went EOL with the rest and left
        # this pool at zero live models -- any caller not naming a task could
        # not succeed at all.
        "openai/gpt-oss-120b",
    ],
}

# Removed 2026-08-29, all verified unusable rather than merely slow:
#   meta/llama-3.1-70b-instruct     410 Gone, EOL 2026-08-26T09:00Z
#   meta/llama-3.3-70b-instruct     410 Gone, EOL 2026-08-26T09:00Z
#   meta/llama-3.1-8b-instruct      410 Gone, EOL 2026-08-26T09:00Z
#   mistralai/mistral-nemotron      listed in /v1/models but 500s on every call
#                                   (5 consecutive: 1 in CI, 4 while probing).
#                                   Being in the catalogue is not being served.
#   deepseek-ai/deepseek-v4-flash   reasoning model, 282s for a script -- more
#                                   than double the budget; the two CI timeouts
#                                   at 120.1s and 121.7s were this.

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
# Reasoning models spend part of the completion budget thinking before they
# write, and that share is NOT free -- gpt-oss-120b given 800 tokens for a
# script returned 35 words, or hung for 300s; given 2500 it returned a correct
# script in 8.5s. The ceiling was sized for non-reasoning models, so it starved
# the output rather than the reasoning. Same class of mistake as the 90s article
# timeout: a budget calibrated on the wrong workload.
#
# These are ceilings, not targets. Article length is set by the prompt.
_TASK_MAX_TOKENS: Final[dict[str, int]] = {
    "article": 3000,
    "script": 2500,
    "synthesis": 1500,
    "fallback": 3000,
}

# Per-model request extras. Reasoning models default to thinking out loud, and
# when max_tokens cuts them off mid-thought the trace itself is returned as the
# answer (see the gate in _call_nim). Switching reasoning off at the source is
# the fix; the gate is the net for when it fails.
#
# Measured 2026-08-31, 3 runs each on the real prompts:
#
#   nemotron-3.5-lightning  script, no toggle   3/3 LEAKED, ~1540 words each
#                           script, thinking:false  0/3 leaked, 132-152 words, 1.7-4.3s
#   nemotron-3-super        article, no toggle  leaked in production 30 Aug
#                           article, thinking:false 0/3 leaked, 458-527 words, 12-36s
#   gpt-oss-120b            article, no toggle  timed out ~242s on 3/3 prod calls
#                           article, thinking:false 0/3 leaked, 506-592 words, 7.7-13.6s
#
# That last row is the one to remember: gpt-oss was not a slow model, it was an
# unbounded one. Same model, same prompt, same budget -- 242s and nothing usable,
# versus 10s and a clean article. Reasoning was eating the entire timeout.
#
# thinking:false is the only switch that worked everywhere. `detailed thinking
# off` (the documented Nemotron system prompt) was ignored by both nemotrons.
# `reasoning_effort` is fine on gpt-oss but 503'd 3/3 on nemotron-3-super and made
# lightning LEAK, so it is not used. Anything absent from this map is called
# unmodified, which keeps an unsupported parameter from turning a working model
# into a 400 -- add a model here only after measuring it.
_MODEL_EXTRA_BODY: Final[dict[str, dict]] = {
    "openai/gpt-oss-120b": {"chat_template_kwargs": {"thinking": False}},
    "nvidia/nemotron-3-super-120b-a12b": {"chat_template_kwargs": {"thinking": False}},
    "nvidia/nemotron-3.5-lightning-30b-a3b": {"chat_template_kwargs": {"thinking": False}},
}


class _UnusableOutput(RuntimeError):
    """The model answered, but what it returned is not publishable.

    Distinct from a transport failure on purpose: the call succeeded, so
    retrying the SAME model with the same settings will likely reproduce it.
    generate_text() should move to the next model instead of burning backoff.
    """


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
            extra_body = _MODEL_EXTRA_BODY.get(model)
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                **({"extra_body": extra_body} if extra_body else {}),
            )

            if not response.choices:
                raise RuntimeError(f"NIM returned empty choices for model {model}")

            message = response.choices[0].message
            content = message.content
            if not content or not content.strip():
                raise RuntimeError(f"NIM returned empty content for model {model}")

            # ── Reject a reasoning trace posing as an answer ──
            # On 2026-08-30 this function returned 13,730 chars of a model
            # planning an article -- "We need to write a Substack article..." --
            # truncated mid-sentence before it wrote one. It went to Telegram and
            # the run exited 0, because the only test here was "is the string
            # non-empty".
            #
            # The mechanism: these models stream reasoning, then the answer. When
            # max_tokens cuts them off mid-reasoning, no closing delimiter is
            # ever emitted, so the NIM parser cannot split trace from answer and
            # puts the WHOLE trace in .content. finish_reason is 'length' exactly
            # when that happens, which makes it a reliable detector.
            #
            # Rejecting truncation costs nothing real: every task here is bounded
            # (a 400-600 word article is ~800 tokens against a 3000 budget), so
            # hitting the ceiling always means runaway, never a long good answer.
            finish = response.choices[0].finish_reason
            if finish == "length":
                raise _UnusableOutput(
                    f"{model} hit the {max_tokens}-token ceiling (finish_reason=length); "
                    f"output is a truncated reasoning trace, not an answer"
                )

            # Belt and braces: some builds populate both fields with the same
            # string rather than setting finish_reason. Same failure, so treat
            # content that merely repeats the trace as unusable too.
            reasoning = getattr(message, "reasoning_content", None) or ""
            if reasoning and reasoning.strip() == content.strip():
                raise _UnusableOutput(
                    f"{model} returned its reasoning trace as the answer "
                    f"(content is identical to reasoning_content)"
                )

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
        except _UnusableOutput as e:
            # Not a transport error — the call worked and the answer is bad.
            # Log it as its own thing so this never again reads as success.
            logger.error(f"NIM unusable output from {model}: {e}")
            raise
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


# ── Pool liveness ─────────────────────────────────────────

def live_model_ids(timeout: float = 20.0) -> set[str]:
    """Model ids the API currently serves. Empty set if the catalogue is unreachable."""
    import config
    import openai

    if not config.NVIDIA_NIM_API_KEY:
        return set()
    client = openai.OpenAI(
        base_url=config.NIM_BASE_URL,
        api_key=config.NVIDIA_NIM_API_KEY,
        timeout=timeout,
        max_retries=1,
    )
    return {m.id for m in client.models.list().data}


def verify_pool() -> dict:
    """Compare MODEL_POOL against the live catalogue and report per-task depth.

    NVIDIA retires free-tier models on a rolling schedule. Three of the five
    models in this pool went 410 Gone at the same instant (EOL 2026-08-26T09:00Z)
    and the pipeline did not report it for three days -- the 28 Aug run passed
    with the article pool down to a single live model and said nothing, because
    "success" is one bit and it does not carry depth.

    So the number this returns is DEPTH, not a list of names. A task at depth 1
    has no fallback: the next transient 500 ends the run. That is the state
    worth warning about, and it is invisible from the outcome of a run.

    Never raises. A catalogue lookup that fails must not stop a run that would
    otherwise generate fine -- returning checked=False says "unknown", which is
    honestly different from "all present".
    """
    report: dict = {"checked": False, "missing": [], "depth": {}}
    try:
        live = live_model_ids()
    except Exception as exc:
        logger.warning(f"Could not fetch NIM model catalogue ({type(exc).__name__}: {exc}) — pool liveness unknown")
        return report
    if not live:
        logger.warning("NIM model catalogue came back empty — pool liveness unknown")
        return report

    report["checked"] = True
    missing: list[str] = []
    for task, models in MODEL_POOL.items():
        alive = [m for m in models if m in live]
        report["depth"][task] = (len(alive), len(models))
        for m in models:
            if m not in live and m not in missing:
                missing.append(m)
    report["missing"] = missing

    for m in missing:
        logger.warning(f"Pooled model no longer served by NIM: {m}")
    for task, (alive, total) in report["depth"].items():
        if alive == 0:
            logger.error(f"NIM pool '{task}' has NO live models ({alive}/{total}) — this task cannot succeed")
        elif alive == 1 and total > 1:
            # total == 1 means the pool was declared with one model on purpose
            # (fallback), so depth 1 there is healthy, not a warning.
            logger.warning(f"NIM pool '{task}' is down to its last model ({alive}/{total}) — no fallback left")
    return report


def pool_warning_line(report: dict) -> str:
    """One-line pool health summary for the Telegram card, or '' when healthy.

    This goes in the briefing card rather than the log on purpose. Logging it
    would repeat this project's signature failure -- warning in a place nobody
    reads. The card is the one surface that gets opened every morning.
    """
    if not report.get("checked"):
        return "⚠️ Model pool liveness: could not be checked this run"
    risky = [
        f"{t} {a}/{n}"
        for t, (a, n) in report.get("depth", {}).items()
        if a == 0 or (a == 1 and n > 1)
    ]
    if not risky and not report.get("missing"):
        return ""
    parts = []
    if report.get("missing"):
        parts.append(f"{len(report['missing'])} pooled model(s) retired")
    if risky:
        parts.append("no fallback left for " + ", ".join(risky))
    return "⚠️ " + "; ".join(parts)
