"""Native research client — replaces last30days Claude Code skill.

Uses only Python + HTTP. No CLIs, no auth required for the free tier.
Sources:
  • Reddit           (OAuth if configured, else Atom RSS — see reddit_client)
  • Google News RSS  (public, no key needed)
  • Perplexity API   (optional — produces excellent synthesis, needs key)

Produces the same dict format the rest of the pipeline expects.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Final
from urllib.parse import quote
from xml.etree import ElementTree

import requests

from logger import logger
from config import L30_CACHE_DIR, PERPLEXITY_API_KEY


GN_RSS_URL: Final[str] = "https://news.google.com/rss/search?q={query}&hl=en-GB&gl=GB&ceid=GB:en"
PERPLEXITY_API: Final[str] = "https://api.perplexity.ai/chat/completions"

# Direct publisher RSS feeds.
#
# These matter for one reason Google News cannot cover: their <link> is a real
# publisher URL, so the article body behind it can actually be fetched. Google
# News links are opaque /rss/articles/CBMi... redirects that land on
# consent.google.com, and fetching one returns ~20KB of Google CSS rather than
# any article text -- verified Aug 2026. So every URL the pipeline can read is
# in this dict.
#
# Dropped Aug 2026 after probing all six: reuters_top 301s to a 404 (the
# reutersagency.com feed is gone) and fxstreet returns 200 with 886KB of HTML
# and zero <item> elements (the feed endpoint now serves the site).
# Pool size is the binding constraint on grounding: matching is only as good as
# the chance some publisher covered the same story. Four feeds gave 97 headlines
# and matched roughly a third of picked topics. Every feed below was probed for
# a 200, parseable <item>s, and a real publisher <link> (Aug 2026).
#
# The Nigerian and pan-African outlets are here for a specific reason: no
# Western publisher covers the naira, so "Nigerian naira devaluation dollar
# scarcity" matched nothing at all -- and the Africa angle is the whole point of
# this pipeline. Rejected in the same probe: nairametrics and cnbcafrica (feeds
# do not parse), punchng (read timeout), aljazeera (its /all feed is mostly
# non-finance and just adds noise).
GLOBAL_RSS_FEEDS: Final[dict[str, str]] = {
    # Markets and business
    "ft_markets": "https://www.ft.com/?format=rss",
    "cnbc_top": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "yahoo_finance": "https://finance.yahoo.com/news/rssindex",
    "marketwatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "bbc_business": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "guardian_biz": "https://www.theguardian.com/uk/business/rss",
    "investing_com": "https://www.investing.com/rss/news.rss",
    # Crypto
    "coindesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "cointelegraph": "https://cointelegraph.com/rss",
    # Africa / Nigeria
    "premiumtimes": "https://www.premiumtimesng.com/feed",
    "businessday_ng": "https://businessday.ng/feed/",
    "theafricareport": "https://www.theafricareport.com/feed/",
}

# Regional / sector Google News search endpoints used by _global_news() to
# measure 24h / 72h / 7d publication velocity for engagement scoring.
REGIONAL_NEWS_URLS: Final[dict[str, str]] = {
    "us": "https://news.google.com/rss/search?q={query}+site:bloomberg.com+OR+site:reuters.com+OR+site:wsj.com&hl=en-US&gl=US&ceid=US:en",
    "uk": "https://news.google.com/rss/search?q={query}+site:ft.com+OR+site:reuters.com+OR+site:bbc.com&hl=en-GB&gl=GB&ceid=GB:en",
    "asia": "https://news.google.com/rss/search?q={query}+site:scmp.com+OR+site:nikkei.com+OR+site:reuters.com&hl=en-SG&gl=SG&ceid=SG:en",
    "emerging": "https://news.google.com/rss/search?q={query}+emerging+markets&hl=en-GB&gl=GB&ceid=GB:en",
    "crypto": "https://news.google.com/rss/search?q={query}+crypto+OR+bitcoin+OR+ethereum&hl=en-GB&gl=GB&ceid=GB:en",
}

# Words that carry no topical signal when matching a headline to a topic.
_STOPWORDS: Final[frozenset[str]] = frozenset("""
a an and are as at be by for from has have in is it its of on or that the to
with what why how new says said will after over amid ahead more most than
this these those but not can could would should may might up down
""".split())

_FEED_TTL = 900  # seconds; the picked topics are processed within a minute or two
_feed_cache: dict[str, tuple[float, list[dict]]] = {}


def _significant(text: str) -> set[str]:
    """Lowercase content words of *text*, stopwords and short tokens removed."""
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def _publisher_feed_items(name: str, url: str) -> list[dict]:
    """Fetch one publisher feed, cached for _FEED_TTL. Never raises."""
    now = time.time()
    hit = _feed_cache.get(name)
    if hit and now - hit[0] < _FEED_TTL:
        return hit[1]

    items: list[dict] = []
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        root = ElementTree.fromstring(r.content)
        for item in root.findall(".//item")[:30]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            if title and link.startswith("http"):
                items.append({
                    "title": title,
                    "link": link,
                    "pubDate": (item.findtext("pubDate") or "").strip(),
                    "source_label": name,
                })
    except Exception:
        # A publisher feed going dark must not break research; the caller
        # simply gets fewer candidates. Warn rather than debug -- a feed that
        # dies silently is how reuters_top stayed in this list while 404ing.
        logger.warning(f"Publisher feed '{name}' unavailable — skipping")

    _feed_cache[name] = (now, items)
    return items


# Relevance is judged by embedding similarity, not word overlap.
#
# Word matching was tried first and has a precision ceiling that shows up as
# soon as the pool grows. At 237 headlines, "Nigerian naira devaluation dollar
# scarcity" matched "the multi-million DOLLAR Norwegian scam", and a Bessent
# Treasury topic matched "Mortgage and refinance interest rates today" on
# nothing but BOND and MARKET. Rarity weighting helped the ranking but could not
# separate the two populations: a false match scored 7.5 while a true one scored
# 6.4. No threshold exists on that axis.
#
# all-MiniLM-L6-v2 is already a dependency (vector_store uses it for dedup) and
# is already loaded by the time this runs, so the marginal cost is encoding a
# few hundred short strings. Measured on this pool (Aug 2026):
#
#   true  matches: 0.473 - 0.663   (Bessent/Treasury, BitMart, Bitcoin ETF)
#   false matches: 0.299 - 0.428   (mortgage rates, Norwegian scam, Japan licence)
#
# 0.45 sits in the empty valley between them. Precision wins ties: grounding an
# article in a story about something else is worse than grounding it in nothing.
_RELEVANCE_THRESHOLD = 0.45

_embed_cache: dict[int, tuple[list[dict], object]] = {}


def _embedded_pool() -> tuple[list[dict], object]:
    """Pool of publisher items plus their headline embeddings, cached per run."""
    import numpy as np
    from vector_store import embed

    pool: list[dict] = []
    for name, url in GLOBAL_RSS_FEEDS.items():
        pool.extend(_publisher_feed_items(name, url))
    if not pool:
        return [], None

    key = hash(tuple(item["link"] for item in pool))
    hit = _embed_cache.get(key)
    if hit is not None:
        return hit

    vectors = embed([item["title"] for item in pool])
    _embed_cache.clear()          # only ever one pool per run
    _embed_cache[key] = (pool, vectors)
    return pool, vectors


def fetch_publisher_articles(topic: str, limit: int = 3) -> list[dict]:
    """Return up to *limit* publisher stories genuinely about *topic*.

    Returning nothing is a correct and common answer -- most topics are covered
    by no feed in the pool, and a false match poisons the article it grounds.
    """
    topic = (topic or "").strip()
    if not topic:
        return []
    try:
        from vector_store import embed

        pool, vectors = _embedded_pool()
        if not pool:
            return []

        # MiniLM L2-normalises, so the dot product is already cosine similarity.
        query = embed([topic])[0]
        scores = vectors @ query

        ranked = sorted(range(len(pool)), key=lambda i: -float(scores[i]))
        seen: set[str] = set()
        out: list[dict] = []
        for i in ranked:
            score = float(scores[i])
            if score < _RELEVANCE_THRESHOLD:
                break                      # ranked, so everything after is worse
            item = pool[i]
            if item["link"] in seen:
                continue
            seen.add(item["link"])
            out.append(dict(item, match_score=round(score, 3)))
            if len(out) >= limit:
                break
        return out
    except Exception:
        logger.error(f"Publisher matching failed for '{topic}'", exc_info=True)
        return []


def _age_bucket(pub_date: str) -> float | None:
    """Age of an RSS ``pubDate`` in hours, or None if it cannot be parsed."""
    if not pub_date:
        return None
    try:
        dt = parsedate_to_datetime(pub_date)
    except Exception:
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - dt) / timedelta(hours=1)


class SimpleResearchClient:
    """Lightweight research engine with optional Perplexity enrichment."""

    def __init__(self, perplexity_key: str | None = None):
        self.perplexity_key = perplexity_key
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AfricanPulse/1.0"
        })

    # ── Public ─────────────────────────────────────────────

    def fetch_topic_brief(self, topic: str) -> dict:
        """Return a last30days-compatible dict for *topic*."""
        today = date.today().isoformat()
        cache_file = os.path.join(L30_CACHE_DIR, f"{self._safe_key(topic)}_{today}.json")
        os.makedirs(L30_CACHE_DIR, exist_ok=True)

        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass

        # Gather raw signals (multi-source, multi-region)
        reddit = self._reddit_search(topic, limit=5)
        news, news_stats = self._global_news(topic, limit=8)
        engagement = self._rough_engagement(reddit, news, news_stats)

        # Optional Perplexity for AI synthesis
        synthesis = self._perplexity_synth(topic) or self._local_synth(topic, reddit, news)

        result = {
            "topic": topic,
            "synthesis": synthesis,
            "engagement_score": engagement,
            "reddit": reddit,
            "x": [],  # left to agent_reach / deep_dive
            "youtube": [],
            "polymarket": [],
            "top_query": topic,
            "sources": ["reddit", "google-news", "regional-news"],
        }

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        return result

    # ── Reddit (free, no key) ─────────────────────────────

    def _reddit_search(self, topic: str, limit: int = 5) -> list[dict]:
        """Search Reddit via the authenticated API.

        Unauthenticated reddit.com/search.json returns 403; see reddit_client.
        Returns [] when Reddit is unconfigured.
        """
        try:
            import reddit_client

            data = reddit_client.get(
                "/search", {"q": topic, "limit": limit, "sort": "hot", "t": "week"}
            )
            if not data:
                return []
            posts = []
            for child in data.get("data", {}).get("children", [])[:limit]:
                p = child.get("data", {})
                posts.append({
                    "subreddit": p.get("subreddit", ""),
                    "title": p.get("title", ""),
                    "upvotes": p.get("ups", 0),
                    "url": f"https://reddit.com{p.get('permalink', '')}",
                    "selftext": p.get("selftext", "")[:500],
                })
            return posts
        except Exception:
            logger.error(f"Reddit search failed for '{topic}'", exc_info=True)
            return []

    # ── Google News RSS (free, no key) ─────────────────────

    def _google_news(self, topic: str, limit: int = 5) -> list[dict]:
        try:
            url = GN_RSS_URL.format(query=quote(topic))
            r = self._session.get(url, timeout=15)
            r.raise_for_status()
            root = ElementTree.fromstring(r.content)
            items = []
            for item in root.findall(".//item")[:limit]:
                items.append({
                    "title": item.findtext("title", ""),
                    "link": item.findtext("link", ""),
                    "pubDate": item.findtext("pubDate", ""),
                })
            return items
        except Exception:
            logger.error(f"Google News RSS failed for '{topic}'", exc_info=True)
            return []

    # ── Global multi-source news (Tier-2/3 fallback) ────────

    def _global_news(self, topic: str, limit: int = 8) -> tuple[list[dict], dict]:
        """Fetch news from Google News + regional RSS feeds.

        Returns ``(items, stats)``. Items are truncated to *limit* for the
        generation prompt, but stats describe everything found before the
        truncation -- breadth of coverage is the honest engagement signal and
        would otherwise be thrown away by the cut to 8.
        """
        all_items = []
        regions_hit = 0
        fresh_24h = fresh_72h = fresh_7d = 0
        dated_items = 0  # items whose pubDate parsed, fresh or not

        # 1. Google News (general, always works)
        try:
            gn = self._google_news(topic, limit=5)
            all_items.extend(gn)
            if gn:
                regions_hit += 1
        except Exception:
            pass

        # 2. Regional / sector-specific Google News
        region_keys = ["us", "uk", "asia", "emerging", "crypto"]
        for key in region_keys:
            try:
                url = REGIONAL_NEWS_URLS[key].format(query=quote(topic))
                r = self._session.get(url, timeout=15)
                r.raise_for_status()
                root = ElementTree.fromstring(r.content)
                every = root.findall(".//item")

                # Count publication recency across the WHOLE feed, not just the
                # three items kept for the prompt. This costs no extra requests
                # and is the only signal here that actually separates a
                # breaking story from a quiet one.
                for item in every:
                    bucket = _age_bucket(item.findtext("pubDate", ""))
                    if bucket is None:
                        continue
                    dated_items += 1
                    if bucket <= 24:
                        fresh_24h += 1
                    if bucket <= 72:
                        fresh_72h += 1
                    if bucket <= 168:
                        fresh_7d += 1

                found = every[:3]
                for item in found:
                    all_items.append({
                        "title": item.findtext("title", ""),
                        "link": item.findtext("link", ""),
                        "pubDate": item.findtext("pubDate", ""),
                        "source_label": f"gn-{key}",
                    })
                if found:
                    regions_hit += 1
            except (requests.RequestException, ElementTree.ParseError) as exc:
                logger.warning(f"Regional Google News feed '{key}' failed for '{topic}': {exc}")
                continue

        # 3. Deduplicate by title
        seen = set()
        deduped = []
        for item in all_items:
            title = (item.get("title") or "").strip()
            if title and title not in seen:
                seen.add(title)
                deduped.append(item)

        stats = {
            "total_found": len(all_items),
            "unique_found": len(deduped),
            "regions_hit": regions_hit,
            "fresh_24h": fresh_24h,
            "fresh_72h": fresh_72h,
            "fresh_7d": fresh_7d,
            "dated_items": dated_items,
        }
        return deduped[:limit], stats

    # ── Perplexity (optional — needs key) ────────────────────

    def _perplexity_synth(self, topic: str) -> str | None:
        if not self.perplexity_key:
            return None
        try:
            r = requests.post(
                PERPLEXITY_API,
                headers={
                    "Authorization": f"Bearer {self.perplexity_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "sonar",
                    "messages": [
                        {
                            "role": "system",
                            "content": "Summarise what the community is saying about this topic in 3-4 sentences. Include trending themes and sentiment.",
                        },
                        {"role": "user", "content": topic},
                    ],
                    "max_tokens": 300,
                },
                timeout=30,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception:
            logger.warning("Perplexity synthesis failed — falling back to local")
            return None

    # ── Local synthesis (no external AI) ────────────────────

    def _local_synth(self, topic: str, reddit: list, news: list) -> str:
        parts = [f"Global trending discussion on '{topic}':\n"]
        if reddit:
            parts.append("Reddit community highlights:")
            for post in reddit[:3]:
                parts.append(f"- r/{post['subreddit']}: {post['title']} ({post['upvotes']}→)")
        if news:
            sources = {}
            for item in news[:5]:
                src = item.get("source_label", "news")
                sources.setdefault(src, []).append(item)
            parts.append("\nGlobal news signals:")
            for src, items in list(sources.items())[:3]:
                for it in items[:2]:
                    parts.append(f"- [{src}] {it['title']}")
        return "\n".join(parts)

    # ── Helpers ─────────────────────────────────────────────

    def _rough_engagement(self, reddit: list, news: list, stats: dict | None = None) -> int:
        """Heuristic engagement score, 0-9999.

        This used to be ``sum(upvotes) + len(news) * 50``. Once Reddit started
        returning 403 the upvote term went permanently to zero, and because
        ``news`` is truncated to 8 the ceiling became 8 * 50 = 400 -- below
        DEEP_DIVE_THRESHOLD. The deep-dive stage was therefore unreachable on
        every run while the pipeline still reported success.

        The score now rests on publication *velocity*, which is the only
        signal in these feeds that actually discriminates. Volume does not:
        Google News caps each feed at 100 results and nearly every topic
        saturates it, so article counts measured a 1.15x spread across sampled
        topics while 24-hour counts measured 47x (0 for "Nigeria naira CBN"
        against 47 for "Middle East conflict oil risk").

        Recent articles are weighted far above older ones, so the score tracks
        how much is happening *now* rather than how much has ever been written.

        Reddit upvotes still count when OAuth credentials are configured, so
        approved API access strengthens the score rather than being required
        by it.
        """
        score = sum(p.get("upvotes", 0) for p in reddit)

        stats = stats or {}
        score += stats.get("fresh_24h", 0) * 40
        score += stats.get("fresh_72h", 0) * 10
        score += stats.get("fresh_7d", 0) * 2

        # Fall back to a flat count only when NO publication dates could be
        # parsed at all. A topic whose dates parsed fine but are all months old
        # is genuinely stale and must be allowed to score low -- otherwise the
        # fallback promotes dead topics above live ones.
        if score == 0 and news and stats.get("dated_items", 0) == 0:
            score = len(news) * 50

        return min(score, 9999)

    @staticmethod
    def _safe_key(topic: str) -> str:
        from config import safe_topic_slug
        return safe_topic_slug(topic, fallback="topic", max_len=60)


# ── Module-level helpers (mirrors research.py interface) ─

def fetch_topic_brief(topic: str) -> dict:
    """Drop-in replacement for the old last30days fetch."""
    client = SimpleResearchClient(perplexity_key=PERPLEXITY_API_KEY)
    return client.fetch_topic_brief(topic)


def fetch_all_briefs(topics: list[str] | None = None) -> list[dict]:
    from config import DAILY_TOPICS
    topics = topics or DAILY_TOPICS
    client = SimpleResearchClient(perplexity_key=PERPLEXITY_API_KEY)
    results = []
    for topic in topics:
        result = client.fetch_topic_brief(topic)
        if result:
            result["_topic"] = topic
            results.append(result)
        time.sleep(0.5)  # be kind to free APIs
    return results
