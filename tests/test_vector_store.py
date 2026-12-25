"""Offline unit tests for hybrid entity + embedding dedup in vector_store.py."""

import json
from datetime import date, timedelta

import numpy as np

import vector_store


def _unit(x: float, y: float) -> np.ndarray:
    v = np.array([x, y], dtype=np.float32)
    return v / np.linalg.norm(v)


def _pair_with_cosine(cos: float) -> tuple[np.ndarray, np.ndarray]:
    """Return two 2D unit vectors whose dot product equals *cos*."""
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([cos, np.sqrt(max(0.0, 1.0 - cos * cos))], dtype=np.float32)
    return a, b


class TestHybridDedup:
    def _write_recent(self, tmp_path, monkeypatch, entries: list[dict]) -> None:
        path = tmp_path / "recent_topics.json"
        path.write_text(json.dumps(entries), encoding="utf-8")
        monkeypatch.setattr(vector_store, "RECENT_TOPICS_PATH", str(path))

    def test_catches_reworded_same_entity_within_3_day_cooldown(self, tmp_path, monkeypatch):
        yesterday = (date.today() - timedelta(days=1)).isoformat()
        self._write_recent(tmp_path, monkeypatch, [{"topic": "gold prices safe haven flows", "date": yesterday}])

        a, b = _pair_with_cosine(0.52)
        monkeypatch.setattr(vector_store, "embed", lambda texts: np.vstack([a, b]))

        assert vector_store.is_duplicate("gold rallies as investors seek safety") is True

    def test_allows_different_entity_in_mid_similarity_band(self, tmp_path, monkeypatch):
        yesterday = (date.today() - timedelta(days=1)).isoformat()
        self._write_recent(tmp_path, monkeypatch, [{"topic": "ECB interest rate decision", "date": yesterday}])

        a, b = _pair_with_cosine(0.55)
        monkeypatch.setattr(vector_store, "embed", lambda texts: np.vstack([a, b]))

        # Fed vs ECB shares no entity and is below 0.70 -> must NOT be dropped
        assert vector_store.is_duplicate("Fed interest rate decision") is False

    def test_allows_same_entity_after_3_day_cooldown_expires(self, tmp_path, monkeypatch):
        four_days_ago = (date.today() - timedelta(days=4)).isoformat()
        self._write_recent(tmp_path, monkeypatch, [{"topic": "gold prices safe haven flows", "date": four_days_ago}])

        a, b = _pair_with_cosine(0.52)
        monkeypatch.setattr(vector_store, "embed", lambda texts: np.vstack([a, b]))

        # Outside 3-day entity cooldown and below 0.70 -> allowed
        assert vector_store.is_duplicate("gold rallies as investors seek safety") is False

    def test_high_similarity_still_blocked_up_to_7_days(self, tmp_path, monkeypatch):
        five_days_ago = (date.today() - timedelta(days=5)).isoformat()
        self._write_recent(tmp_path, monkeypatch, [{"topic": "Some niche fintech story", "date": five_days_ago}])

        a, b = _pair_with_cosine(0.84)
        monkeypatch.setattr(vector_store, "embed", lambda texts: np.vstack([a, b]))

        assert vector_store.is_duplicate("Same niche fintech story") is True

    def test_same_entity_below_mid_threshold_is_not_blocked(self, tmp_path, monkeypatch):
        yesterday = (date.today() - timedelta(days=1)).isoformat()
        self._write_recent(tmp_path, monkeypatch, [{"topic": "Bitcoin ETF inflows surge", "date": yesterday}])

        a, b = _pair_with_cosine(0.30)
        monkeypatch.setattr(vector_store, "embed", lambda texts: np.vstack([a, b]))

        assert vector_store.is_duplicate("Bitcoin mining energy regulation in Texas") is False
