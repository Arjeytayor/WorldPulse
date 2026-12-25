"""Tests for ground-first topic selection in scheduler.py."""

import scheduler


def _make_candidate(name: str, score: float) -> dict:
    return {"_topic": name, "_headline": name, "_score": score, "synthesis": f"Brief on {name}"}


class TestSelectGroundedTopics:
    def test_grounded_third_beats_ungrounded_second(self, monkeypatch):
        sources_by_topic = {"t1": 2, "t2": 0, "t3": 1, "t4": 2, "t5": 1}
        checked = []

        def fake_attach(research: dict, limit: int = 3) -> None:
            checked.append(research["_topic"])
            research["_source_count"] = sources_by_topic[research["_topic"]]

        monkeypatch.setattr(scheduler, "_attach_source_excerpts", fake_attach)

        candidates = [_make_candidate(f"t{i}", 1.0 - i * 0.1) for i in range(1, 6)]
        picked = scheduler._select_grounded_topics(candidates, max_picks=2)

        assert [p["_topic"] for p in picked] == ["t1", "t3"]
        # Stops as soon as 2 grounded topics are found — never touches t4 or t5
        assert checked == ["t1", "t2", "t3"]

    def test_stops_immediately_when_top_two_are_grounded(self, monkeypatch):
        checked = []

        def fake_attach(research: dict, limit: int = 3) -> None:
            checked.append(research["_topic"])
            research["_source_count"] = 2

        monkeypatch.setattr(scheduler, "_attach_source_excerpts", fake_attach)

        candidates = [_make_candidate(f"t{i}", 1.0 - i * 0.1) for i in range(1, 6)]
        picked = scheduler._select_grounded_topics(candidates, max_picks=2)

        assert [p["_topic"] for p in picked] == ["t1", "t2"]
        assert checked == ["t1", "t2"]

    def test_falls_back_to_top_ungrounded_when_none_match(self, monkeypatch):
        def fake_attach(research: dict, limit: int = 3) -> None:
            research["_source_count"] = 0

        monkeypatch.setattr(scheduler, "_attach_source_excerpts", fake_attach)

        candidates = [_make_candidate(f"t{i}", 1.0 - i * 0.1) for i in range(1, 5)]
        picked = scheduler._select_grounded_topics(candidates, max_picks=2)

        assert [p["_topic"] for p in picked] == ["t1", "t2"]

    def test_combines_one_grounded_with_highest_ranked_fallback(self, monkeypatch):
        def fake_attach(research: dict, limit: int = 3) -> None:
            research["_source_count"] = 1 if research["_topic"] == "t3" else 0

        monkeypatch.setattr(scheduler, "_attach_source_excerpts", fake_attach)

        candidates = [_make_candidate(f"t{i}", 1.0 - i * 0.1) for i in range(1, 5)]
        picked = scheduler._select_grounded_topics(candidates, max_picks=2)

        assert [p["_topic"] for p in picked] == ["t3", "t1"]
