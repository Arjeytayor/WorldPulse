# WorldPulse

An autonomous daily finance newsroom. It discovers what the world is talking
about, researches it, writes a Substack-ready article and a YouTube Shorts
script, localises both for an African/Nigerian reader, and delivers them to
Telegram — every morning, without being asked.

It runs unattended on GitHub Actions at **05:52 UTC / 06:52 WAT**.

---

## Why it exists

Most side projects only run when you run them. That hides breakage: a feed
dies, a model is retired, an index fills with test data, and you find out
months later. WorldPulse is built to run **daily, unattended, and to fail
loudly** — the schedule is the test harness, not a convenience.

That design has already paid for itself. Bugs found only because the pipeline
ran on a schedule and reported failure:

| Bug | How long it was invisible |
|---|---|
| Dedup compared articles against research syntheses — never once fired | since inception |
| Africa context index held 3 placeholder strings, not 24 real ones | since June |
| `rdt` CLI called with a flag that doesn't exist — Tier 1 Reddit was a no-op | since June |
| Article timeout (90s) set below the article workload (98–143s) | 4 consecutive failed runs |
| Articles were generated from ~47 words of headlines, quotes invented | since inception |

None were visible to a manual run.

---

## How a run works

```
 1. Discover      Google News RSS + Reddit Atom  →  ~380 headlines  →  15 topics
 2. Score & pick  engagement scoring, 7-day semantic dedup  →  top 2 topics
 3a. Ground       match topics to publisher articles, fetch the real text
 3b. Deep dive    Agent-Reach (X, Reddit, YouTube) for high-engagement topics
 4. Generate      article + Shorts script per topic, via NVIDIA NIM
 5. Card          build the briefing card
 6. Deliver       Telegram
 7. Publish       Substack draft + X thread   (both off by default)
 7b. Verify       a run that produced nothing is a FAILED run
 8. Cleanup       prune caches older than 7 days
```

Step 7b is the reason failures are visible at all: every per-topic error only
logs and continues, so without an explicit "did anything get produced?" check
the pipeline reported success while writing zero files.

---

## Setup

Requires **Python 3.11+**.

```bash
git clone https://github.com/Arjeytayor/WorldPulse.git
cd WorldPulse
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Windows
# python3 -m venv .venv && .venv/bin/pip install -r requirements.txt    # Linux/macOS

cp .env.example .env      # then fill in the keys below
python seed_context.py    # one-time: build the Africa context index
python run_once.py        # one full run
```

### Required credentials

Only two services are genuinely required:

| Variable | Where from | Notes |
|---|---|---|
| `NVIDIA_NIM_API_KEY` | https://build.nvidia.com/ | free tier, 40 RPM |
| `NIM_BASE_URL` | `https://integrate.api.nvidia.com/v1` | |
| `TELEGRAM_BOT_TOKEN` | @BotFather | delivery + failure alerts |
| `TELEGRAM_CHAT_ID` | your chat with the bot | |

`PERPLEXITY_API_KEY` is optional — without it, research synthesis falls back to
a local summariser.

**Reddit credentials are no longer obtainable.** Reddit closed self-service app
registration in 2026; new OAuth apps require approval that is almost always
denied. WorldPulse therefore reads Reddit through public Atom feeds, which
carry headlines but no upvote scores. This is a permanent ceiling, not a
pending setup step. Set `USE_REDDIT_RSS=false` to skip Reddit entirely and save
~6 minutes per run.

### Feature toggles

All default to off/safe:

| Variable | Default | Effect |
|---|---|---|
| `USE_DYNAMIC_TOPICS` | `true` | discover trending topics instead of static `DAILY_TOPICS` |
| `USE_REDDIT_RSS` | `true` | read Reddit via Atom feeds |
| `HUMANIZE` | `false` | run the humanizer pass, save both versions |
| `POST_SUBSTACK` | `false` | auto-publish as a Substack draft |
| `POST_X` | `false` | auto-post a thread to X |

---

## Entry points

| Command | Use |
|---|---|
| `python run_once.py` | one full run; **exits 1 on failure** — this is what CI and cron call |
| `python main.py` | long-running APScheduler process |
| `python run_fresh.py` | clears dedup state, runs, logs to console |
| `python seed_context.py` | rebuild the Africa context index |
| `python -c "import nim_client; print(nim_client.health_check())"` | check model availability |

> `health_check()` proves models are **reachable**, not that they can finish
> real work inside their timeout. It passed all nine models throughout a
> four-day outage caused purely by a too-low timeout. When a task fails but
> health_check passes, compare `_TASK_TIMEOUT` against the tok/s figures in the
> `MODEL_POOL` comments.

---

## Architecture

| Module | Responsibility |
|---|---|
| `scheduler.py` | pipeline orchestration, the 8 steps above |
| `topic_discoverer.py` | trending headlines → candidate topics |
| `topic_scorer.py` | engagement scoring, duplicate filtering |
| `research.py` | two-stage research orchestrator |
| `news_client.py` | RSS research + publisher-article matching |
| `reddit_client.py` | Reddit OAuth client, Atom-feed fallback |
| `agent_reach.py` | deep dive across X, Reddit, YouTube, web pages |
| `vector_store.py` | embedding, dedup, Africa context retrieval |
| `nim_client.py` | NVIDIA NIM router with per-task fallback + timeouts |
| `generator_article.py` / `generator_script.py` | LLM generation |
| `humanizer.py` | light post-processing before delivery |
| `telegram_bot.py` | delivery and failure alerts |
| `posts.py` | Substack + X publishing |
| `logger.py` | shared logger, credential redaction, CI streaming |

### Model routing

`nim_client.MODEL_POOL` routes per task and falls through on failure. Models
are ordered by **measured throughput on the real workload**, not by ping
latency — the strongest model was once listed first while being 4× slower than
any other and physically unable to finish an article inside the timeout.

Per-task timeouts live in `_TASK_TIMEOUT`. Article is 240s because a real
article call was measured at 98s locally and 143s on a GitHub runner.

### Deduplication

Topics covered in the last 7 days are stored in `vector_index/recent_topics.json`
and compared by embedding similarity at threshold **0.70**, measured: the same
subject on consecutive days scores 0.84–0.87, genuinely different subjects
0.11–0.32.

Known limit: a heavily reworded topic ("gold rallies as investors seek safety"
vs "gold prices safe haven flows") scores 0.45–0.56 and slips through.
Catching it would need ~0.40, which is barely above the 0.32 two unrelated
finance topics already score. A missed duplicate costs one repeated brief; a
false positive can empty the run.

### Source grounding

The article model is given the **actual text** of the articles behind the
headlines, not just the headlines. Publisher stories are matched to a topic by
embedding similarity at threshold **0.45** (true matches measured 0.473–0.663,
false matches 0.299–0.428).

Grounding is best-effort and deliberately strict. Returning nothing is a
correct answer — most topics are covered by no feed in the pool, and grounding
an article in the wrong story is worse than grounding it in nothing.

Only **direct publisher feeds** are usable: Google News links are opaque
redirects that land on a consent wall and return ~20KB of CSS rather than
article text.

---

## Failure handling

The project's recurring failure mode has been *silent* degradation — code that
returns empty, logs at a level nobody reads, and lets the run report success.
Countermeasures now in place:

- **A run that produces nothing fails** (step 7b) and exits 1.
- **Telegram alerts on failure**, once — the workflow only alerts for failures
  the pipeline itself couldn't report (install errors, timeouts, dead runners).
- **Logs stream to stdout in CI.** A file-only logger on an ephemeral runner is
  a black hole; every CI failure was undiagnosable until this changed.
- **Credentials are redacted at the logger**, before any handler. `requests`
  puts the full URL in exception strings and the Telegram base URL embeds the
  bot token, so any `exc_info=True` near a Telegram call would otherwise write
  the token to a public CI log.
- **Thin sources are dropped and warned**, not silently used. Some publishers
  return HTTP 200 with an empty bot-wall page to datacenter IPs.

### Reading a failure

Start with the per-model lines in the log:

```
NIM failed on <model> (task=article) after 240.0s of a 240s budget: ...
```

Elapsed at the full budget means the ceiling is too low. A 4xx/5xx means the
model itself is unwell. That distinction is the difference between a one-line
fix and a wrong diagnosis.

---

## CI

`.github/workflows/daily.yml` — `ubuntu-latest`, Python 3.11, 45-minute cap.

Caches dedup state (`vector_index/`) between runs so "recently covered" survives
the ephemeral runner, and caches the HuggingFace model to avoid re-downloading
`all-MiniLM-L6-v2` each morning.

Secrets required as **repository secrets**: `NVIDIA_NIM_API_KEY`,
`NIM_BASE_URL`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`.

---

## Known limitations

- **Reddit is headline-only, permanently** — no upvote data. See Setup.
- **Grounding hits roughly half of picked topics.** Academic papers and
  Africa-specific stories often have no publisher coverage in the pool.
- **No market data.** Articles cannot cite today's naira rate or Bitcoin price
  unless a matched source article mentions it.
- **Some publishers wall datacenter IPs**, so CI grounds fewer sources than a
  local run.
- **`agent_reach` Tier 1 Reddit (`rdt`) can never succeed** — it requires OAuth
  credentials that can no longer be obtained.
- `main.py` still refers to the project's former name, AfricanPulse.

---

## Repo layout

```
outputs/articles/     generated Substack drafts
outputs/scripts/      generated Shorts scripts
cache/                research + LLM response caches (pruned at 7 days)
vector_index/         dedup state + Africa context index (gitignored)
logs/                 run logs (gitignored)
tests/                pytest suite
```

`.env` is gitignored and must never be committed — this repository is public.
