"""Pipeline scheduler — APScheduler with corrected deep-dive timing."""

from datetime import date
import html

from logger import logger


# ── Source grounding ──────────────────────────────────────
#
# Measured Aug 2026 across 47 cached briefs: the synthesis handed to the
# article model had a median length of 47 words and a maximum of 95 -- it was
# _local_synth() concatenating a handful of headlines. The model was therefore
# asked to produce a 400-600 word financial analysis, with figures, quotes and
# analyst views, from two headlines. Every specific in the output was invented.
#
# This attaches the actual text of the articles behind those headlines. It runs
# only for the topics already picked for generation (2 per run), not for all 15
# discovered ones, so the cost is a handful of fetches rather than dozens.

# Enough text for the model to quote figures and attribute claims; short enough
# that three sources plus the prompt stay well inside the article context.
_EXCERPT_CHARS = 2500

# Below this a "successful" fetch is really a bot wall or an empty shell --
# CoinDesk's Vercel checkpoint returns 345 chars of nothing. Treating that as
# source text would be worse than having none, so it is dropped and logged.
_MIN_USEFUL_CHARS = 600

NL = chr(10)   # heredoc-safe newline for the excerpt blocks below


def _clean_excerpt(raw: str) -> str:
    """Strip the Jina Reader header block and collapse whitespace."""
    text = raw or ""
    marker = "Markdown Content:"
    if marker in text:
        text = text.split(marker, 1)[1]
    return " ".join(text.split())


def _attach_source_excerpts(research: dict, limit: int = 3) -> None:
    """Append real article text to ``research['synthesis']``. Never raises.

    Grounding is best-effort by design: a topic no publisher covered, or one
    whose sources are all behind bot walls, must still produce a run. It just
    produces the thin, headline-only article it always did -- and now says so
    in the log instead of degrading silently.
    """
    topic = research.get("_query") or research.get("_topic", "")
    display = research.get("_headline", topic)
    try:
        from news_client import fetch_publisher_articles
        from agent_reach import fetch_web_page

        candidates = fetch_publisher_articles(topic, limit=limit)
        if not candidates:
            logger.warning(
                f"No publisher source matched '{display}' — article will be "
                f"generated from headlines alone"
            )
            research["_source_count"] = 0
            return

        blocks, used = [], []
        for item in candidates:
            excerpt = _clean_excerpt(fetch_web_page(item["link"]))
            if len(excerpt) < _MIN_USEFUL_CHARS:
                logger.warning(
                    f"Source too thin ({len(excerpt)} chars) — {item['source_label']}: "
                    f"{item['link']} — likely a bot wall; dropping"
                )
                continue
            blocks.append(
                f"[{item['source_label']}] {item['title']}" + NL + excerpt[:_EXCERPT_CHARS]
            )
            used.append(item)

        research["_source_count"] = len(blocks)
        research["_sources"] = [
            {"title": i["title"], "link": i["link"], "source": i["source_label"]}
            for i in used
        ]

        if not blocks:
            logger.warning(
                f"All {len(candidates)} source fetches for '{display}' were unusable "
                f"— article will be generated from headlines alone"
            )
            return

        header = (
            "Source articles (use these for facts, figures and attribution; "
            "do not invent specifics beyond them):"
        )
        research["synthesis"] = (
            research.get("synthesis", "")
            + NL + NL + header
            + NL + NL + (NL + NL).join(blocks)
        )
        logger.info(
            f"Grounded '{display}' in {len(blocks)} source article(s), "
            f"{sum(len(b) for b in blocks)} chars"
        )
    except Exception:
        logger.error(f"Source grounding failed for '{display}'", exc_info=True)
        research.setdefault("_source_count", 0)


def _select_grounded_topics(candidates: list[dict], max_picks: int = 2) -> list[dict]:
    """Attach source excerpts across ranked *candidates*, preferring grounded topics.

    Stops fetching as soon as *max_picks* grounded topics are found so healthy
    runs pay zero extra fetches. Falls back to the highest-scored ungrounded
    candidates only when fewer than *max_picks* topics have real publisher text.
    """
    grounded: list[dict] = []
    ungrounded: list[dict] = []

    for research in candidates:
        _attach_source_excerpts(research)
        if research.get("_source_count", 0) > 0:
            grounded.append(research)
            if len(grounded) >= max_picks:
                break
        else:
            ungrounded.append(research)

    selected = (grounded + ungrounded)[:max_picks]
    logger.info(
        f"Ground-first selection: {len(grounded)} grounded, "
        f"{max(0, len(selected) - len(grounded))} headline-only fallback "
        f"(checked {len(grounded) + len(ungrounded)}/{len(candidates)} candidate(s))"
    )
    return selected


def run_pipeline() -> int:
    """Full daily pipeline — fetch, score, deep-dive, generate, deliver.

    Returns the number of topics that produced content. Raises on failure so
    callers (``run_once.py``, cron) see a non-zero exit code — a scheduled run
    that cannot report failure is indistinguishable from one that succeeded.
    """
    from research import fetch_all_briefs, cleanup_old_cache
    from topic_scorer import pick_best_topics
    from generator_article import generate_article
    from generator_script import generate_script
    from telegram_bot import send_daily_output
    from humanizer import humanize
    from agent_reach import deep_dive
    from config import DEEP_DIVE_THRESHOLD
    from nim_client import verify_pool, pool_warning_line
    import config

    try:
        logger.info("=== WorldPulse pipeline started ===")

        # ── Step 0: Is the model pool still alive? ──
        # Cheap (one catalogue call) and it runs first so the warning is
        # attached to a run that may still succeed. A pool at depth 1 works
        # right up until the day it doesn't; that is the state to surface.
        pool_line = pool_warning_line(verify_pool())

        # ── Step 1: Fetch broad discovery (Stage 1 only) ──
        logger.info("Fetching research briefs...")
        all_research = fetch_all_briefs()
        total_topics = len(all_research)

        # ── Step 2: Deduplicate + score + ground-first pick ──
        logger.info("Scoring and picking best topics...")
        candidate_pool_size = max(config.MAX_DAILY_PICKS * 2 + 1, 5)
        candidates = pick_best_topics(all_research, max_picks=candidate_pool_size)
        if not candidates:
            logger.warning("No topics passed deduplication — skipping today")
            return 0

        # ── Step 3a: Ground candidates and prefer topics backed by real articles ──
        best_topics = _select_grounded_topics(candidates, max_picks=config.MAX_DAILY_PICKS)
        picked_count = len(best_topics)
        logger.info(f"Selected {picked_count} topics for content generation")

        # ── Step 3b: Fetch one live spot market snapshot for all picked topics ──
        try:
            from market_data import fetch_market_snapshot, format_market_snapshot
            snapshot = fetch_market_snapshot()
            n_quotes = len(snapshot.get("quotes") or {})
            logger.info(f"Market snapshot fetched: {n_quotes} spot quote(s)")
            for research in best_topics:
                label = research.get("_headline") or research.get("_topic", "")
                research["_market_snapshot"] = format_market_snapshot(label, snapshot)
        except Exception:
            logger.warning("Market snapshot step failed — continuing without spot quotes", exc_info=True)

        # ── Step 3: Deep dive (Stage 2) for picked topics only ──
        for research in best_topics:
            topic = research.get("_topic", "")
            display_topic = research.get("_headline", topic)  # Show headline if available
            engagement = research.get("engagement_score", 0)

            if engagement >= DEEP_DIVE_THRESHOLD:
                logger.info(f"Topic '{display_topic}' (engagement={engagement}) — firing Agent-Reach deep dive")
                # The deep dive is enrichment, not a requirement: it scrapes
                # third-party sources (Nitter, Reddit, YouTube captions) that
                # change shape or disappear without notice. Letting it raise
                # here aborted the entire run — including the topics that never
                # needed a deep dive — so a supplementary source could take the
                # pipeline down. Degrade to a normal run instead; Step 7b still
                # fails the run if nothing at all gets generated.
                try:
                    raw = deep_dive(topic, research)
                    research["_deep_dive"] = raw
                    research["_deep_dive_fired"] = True
                except Exception:
                    logger.error(
                        f"Deep dive failed for '{display_topic}' — "
                        f"continuing without it",
                        exc_info=True,
                    )
                    research["_deep_dive"] = {}
                    research["_deep_dive_fired"] = False
            else:
                logger.info(f"Topic '{display_topic}' (engagement={engagement}) — deep dive skipped (below threshold)")
                research["_deep_dive"] = {}
                research["_deep_dive_fired"] = False

        # ── Step 4: Generate content ──
        generated_count = 0
        for research in best_topics:
            topic = research.get("_topic", "")
            display_topic = research.get("_headline", topic)
            logger.info(f"Generating article + script for '{display_topic}'...")

            article_orig = generate_article(research, save=False)
            script_orig = generate_script(research, save=False)

            # Skip if either generation produced empty content
            if not article_orig or not article_orig.strip():
                logger.error(f"Article generation failed for topic '{display_topic}' — skipping")
                continue
            if not script_orig or not script_orig.strip():
                logger.error(f"Script generation failed for topic '{display_topic}' — skipping")
                continue

            # Humanizer pass (optional — config flag)
            if config.HUMANIZE_DEFAULT:
                article_humanized = humanize(article_orig)
                script_humanized = humanize(script_orig)
            else:
                article_humanized = None
                script_humanized = None

            article = article_humanized if article_humanized else article_orig
            script = script_humanized if script_humanized else script_orig

            # Build paths (sanitized slug for Windows + Linux safety)
            import os
            topic_slug = config.safe_topic_slug(topic, fallback="topic")
            today = date.today().isoformat()
            articles_dir = os.path.join(config.OUTPUT_DIR, "articles")
            scripts_dir = os.path.join(config.OUTPUT_DIR, "scripts")
            article_path = os.path.join(articles_dir, f"{today}_{topic_slug}.md")
            script_path = os.path.join(scripts_dir, f"{today}_{topic_slug}_script.md")
            article_orig_path = os.path.join(articles_dir, f"{today}_{topic_slug}_original.md")
            script_orig_path = os.path.join(scripts_dir, f"{today}_{topic_slug}_original_script.md")

            # Save even if Telegram fails (so we have the content)
            os.makedirs(os.path.dirname(article_path), exist_ok=True)
            with open(article_path, "w", encoding="utf-8") as f:
                f.write(article)
            os.makedirs(os.path.dirname(script_path), exist_ok=True)
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(script)
            # Always save original too
            with open(article_orig_path, "w", encoding="utf-8") as f:
                f.write(article_orig)
            with open(script_orig_path, "w", encoding="utf-8") as f:
                f.write(script_orig)

            generated_count += 1

            # ── Step 5: Build briefing card ──
            score = research.get("_score", 0)
            word_count = len(article.split())
            runtime_estimate = max(1, len(script.split()) // 3) if script else 0
            humanize_status = "Applied" if config.HUMANIZE_DEFAULT else "Skipped (original only)"

            safe_display = html.escape(display_topic)
            source_count = research.get("_source_count", 0)
            grounding_label = str(source_count) if source_count > 0 else "0 (headline-only)"
            briefing = f"""📡 <b>WorldPulse Daily Brief — {date.today().strftime('%B %d, %Y')}</b>

{pool_line + chr(10) + chr(10) if pool_line else ""}Topics researched today: {total_topics}
Topics filtered as duplicate: {total_topics - picked_count}
Topics selected for content: {picked_count}

━━━━━━━━━━━━━━
📝 TODAY'S ARTICLE
Topic: {safe_display}
Trending score: {score:.2f}
Word count: {word_count}
Sources grounded: {grounding_label}
Deep dive fired: {'Yes' if research.get('_deep_dive_fired') else 'No'}
Humanizer: {humanize_status}

🎬 TODAY'S SHORTS SCRIPT
Topic: {safe_display}
Estimated runtime: ~{runtime_estimate}s

Content ready below 👇"""

            # ── Step 6: Deliver ──
            send_daily_output(
                briefing, article, script,
                article_path, script_path,
                article_orig_path, script_orig_path,
                article_humanized if config.HUMANIZE_DEFAULT else "",
                script_humanized if config.HUMANIZE_DEFAULT else ""
            )

            # ── Step 7: Publish to Substack + X ──
            if config.POST_SUBSTACK or config.POST_X:
                from posts import publish_article, post_x

            if config.POST_SUBSTACK:
                logger.info(f"Publishing article to Substack: {topic}")
                try:
                    publish_article(
                        title=topic,
                        article=article,
                        excerpt=research.get("synthesis", "")[:200],
                        publish=False,  # always draft first for manual review
                    )
                except Exception:
                    logger.error("Substack publish failed", exc_info=True)

            if config.POST_X:
                logger.info(f"Posting to X: {topic}")
                try:
                    # Build a concise thread from the script + article
                    from posts import post_x_thread
                    hook = research.get("synthesis", topic)[:200]
                    # First tweet: the hook
                    # Second tweet: one key data point
                    data_point = research.get("synthesis", ".")[:250]
                    thread = [
                        hook,
                        f"Key signal: {data_point}",
                        "Follow for daily global finance takes.",
                    ]
                    post_x_thread(thread)
                except Exception:
                    logger.error("X post failed", exc_info=True)

        # ── Step 7b: A run that produced nothing is a failed run ──
        # Every per-topic failure above only logs and `continue`s, so without
        # this check the pipeline reaches "completed successfully" having
        # written zero files — the exact failure a dead model pool produces.
        if generated_count == 0:
            # Point at the log, not at health_check(): health_check pings for 10
            # tokens and passed all 9 models throughout the 19-21 Aug outage,
            # while every article call was timing out. The per-model "failed
            # after Xs of a Ys budget" lines are what actually identify the
            # cause -- a timeout means the ceiling is too low, a 4xx/5xx means
            # the model is genuinely unwell.
            raise RuntimeError(
                f"Pipeline generated no content: {picked_count} topic(s) selected, "
                f"0 produced both an article and a script. Read the 'NIM failed on "
                f"<model>' lines above: they report elapsed time against the task's "
                f"timeout budget."
            )

        # ── Step 8: Cleanup ──
        cleanup_old_cache(days=7)
        logger.info(
            f"=== WorldPulse pipeline completed successfully — "
            f"{generated_count}/{picked_count} topics generated ==="
        )
        return generated_count

    except Exception:
        logger.error("Pipeline top-level failure", exc_info=True)
        raise


def start():
    """Start the APScheduler (blocking).  Called from main.py."""
    import pytz
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    wat = pytz.timezone("Africa/Lagos")
    scheduler = BlockingScheduler(timezone=wat)
    scheduler.add_job(run_pipeline, CronTrigger(hour=7, minute=0, timezone=wat))
    print("WorldPulse scheduler started. Running daily at 07:00 WAT.")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        print("Scheduler stopped.")
