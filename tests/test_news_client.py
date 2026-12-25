"""Unit tests for news_client.py and config.safe_topic_slug."""

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import config
import news_client


def _rss_xml(items: list[tuple[str, datetime]]) -> bytes:
    entries = []
    for i, (title, dt) in enumerate(items):
        pub = format_datetime(dt.astimezone(timezone.utc))
        entries.append(
            f"<item><title>{title}</title>"
            f"<link>https://example.com/{i}</link>"
            f"<pubDate>{pub}</pubDate></item>"
        )
    return f"<rss><channel>{''.join(entries)}</channel></rss>".encode("utf-8")


class TestRegionalVelocityAndEngagement:
    def test_regional_news_urls_defined_for_all_keys(self):
        for key in ("us", "uk", "asia", "emerging", "crypto"):
            assert key in news_client.REGIONAL_NEWS_URLS
            assert "{query}" in news_client.REGIONAL_NEWS_URLS[key]

    def test_global_news_counts_velocity_and_reaches_deep_dive_threshold(self, monkeypatch):
        now = datetime.now(timezone.utc)
        fresh_xml = _rss_xml([(f"Breaking oil story {i}", now - timedelta(hours=2)) for i in range(6)])

        class FakeResp:
            def __init__(self, content: bytes):
                self.content = content

            def raise_for_status(self):
                pass

        client = news_client.SimpleResearchClient()
        monkeypatch.setattr(client._session, "get", lambda url, timeout=15: FakeResp(fresh_xml))

        items, stats = client._global_news("oil prices", limit=8)
        assert len(items) > 0
        # 5 regional feeds * 6 fresh items = 30 fresh_24h items
        assert stats["fresh_24h"] == 30
        assert stats["dated_items"] == 30
        assert stats["regions_hit"] == 6  # general + 5 regional

        score = client._rough_engagement([], items, stats)
        assert score >= config.DEEP_DIVE_THRESHOLD

    def test_stale_dated_items_do_not_trigger_fallback_score(self):
        client = news_client.SimpleResearchClient()
        stats = {"fresh_24h": 0, "fresh_72h": 0, "fresh_7d": 0, "dated_items": 12}
        score = client._rough_engagement([], [{"title": "Old story"}], stats)
        assert score == 0


class TestSafeTopicSlug:
    def test_strips_windows_illegal_characters(self):
        raw = 'Fed: "Will 24/7 S&P? | Growth < 3%*"'
        slug = config.safe_topic_slug(raw)
        assert slug == "fed_will_24_7_s_p_growth_3"
        for bad in (":", "?", "/", "\\", '"', "|", "<", ">", "*"):
            assert bad not in slug

    def test_empty_uses_fallback(self):
        assert config.safe_topic_slug("///???", fallback="article") == "article"
