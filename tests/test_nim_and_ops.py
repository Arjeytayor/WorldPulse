"""Offline unit tests for nim_client pool checks, ops_data parsing, and agent_reach Reddit guard."""

from datetime import datetime, timedelta

import agent_reach
import nim_client
import ops_data


class TestNimPoolHealth:
    def test_verify_pool_reports_healthy_depth(self, monkeypatch):
        all_models = {m for models in nim_client.MODEL_POOL.values() for m in models}
        monkeypatch.setattr(nim_client, "live_model_ids", lambda timeout=20.0: all_models)

        report = nim_client.verify_pool()
        assert report["checked"] is True
        assert report["missing"] == []
        assert nim_client.pool_warning_line(report) == ""

    def test_verify_pool_warns_when_pool_drops_to_depth_one(self, monkeypatch):
        # Leave only the first article model alive
        first_article = nim_client.MODEL_POOL["article"][0]
        monkeypatch.setattr(nim_client, "live_model_ids", lambda timeout=20.0: {first_article})

        report = nim_client.verify_pool()
        assert report["checked"] is True
        assert len(report["missing"]) >= 1
        line = nim_client.pool_warning_line(report)
        assert "retired" in line
        assert "no fallback left" in line

    def test_pool_warning_line_when_catalogue_unreachable(self, monkeypatch):
        monkeypatch.setattr(nim_client, "live_model_ids", lambda timeout=20.0: set())
        report = nim_client.verify_pool()
        assert report["checked"] is False
        assert "could not be checked" in nim_client.pool_warning_line(report)


class TestOpsData:
    def test_build_runs_classifies_ok_degraded_and_gated(self):
        t0 = datetime(2026, 12, 20, 7, 0, 0)
        recs = [
            # Run 1: clean ok
            ops_data.LogRecord(t0, "INFO", "scheduler.run_pipeline", "=== WorldPulse pipeline started ==="),
            ops_data.LogRecord(t0 + timedelta(seconds=5), "INFO", "nim_client.generate_text", "NIM call: openai/gpt-oss-120b (task=article, timeout=240s)"),
            ops_data.LogRecord(t0 + timedelta(seconds=15), "INFO", "nim_client.generate_text", "NIM success: openai/gpt-oss-120b (task=article, 3200 chars)"),
            ops_data.LogRecord(t0 + timedelta(seconds=20), "INFO", "scheduler.run_pipeline", "=== WorldPulse pipeline completed successfully — 1/1 topics generated ==="),
            # Run 2: degraded (90s wasted on a failed call before recovering)
            ops_data.LogRecord(t0 + timedelta(hours=1), "INFO", "scheduler.run_pipeline", "=== WorldPulse pipeline started ==="),
            ops_data.LogRecord(t0 + timedelta(hours=1, seconds=5), "INFO", "nim_client.generate_text", "NIM call: nvidia/nemotron-3-super-120b-a12b (task=article, timeout=240s)"),
            ops_data.LogRecord(t0 + timedelta(hours=1, seconds=95), "WARNING", "nim_client.generate_text", "NIM failed on nvidia/nemotron-3-super-120b-a12b (task=article) after 90.0s of a 240s budget: Timeout"),
            ops_data.LogRecord(t0 + timedelta(hours=1, seconds=105), "INFO", "nim_client.generate_text", "NIM call: test/model (task=article, timeout=240s)"),
            ops_data.LogRecord(t0 + timedelta(hours=1, seconds=110), "INFO", "scheduler.run_pipeline", "=== WorldPulse pipeline completed successfully — 1/1 topics generated ==="),
        ]
        runs = ops_data.build_runs(recs)
        assert len(runs) == 2
        assert runs[0].status == "degraded"  # newest first
        assert runs[1].status == "ok"

        # Synthetic test/model must be excluded from model_stats
        stats = ops_data.model_stats(runs)
        names = {s.model for s in stats}
        assert "test/model" not in names
        assert "openai/gpt-oss-120b" in names

    def test_read_output_detects_leaked_reasoning_trace(self, tmp_path):
        leaked_file = tmp_path / "2026-12-20_oil_prices.md"
        leaked_file.write_text("We need to write a Substack article about oil prices.", encoding="utf-8")
        out = ops_data._read_output(leaked_file, "article")
        assert out.verdict == "leaked"
        assert "we need to" in out.tells

        ok_file = tmp_path / "2026-12-20_gold_prices.md"
        ok_file.write_text(" ".join(["word"] * 450), encoding="utf-8")
        ok_out = ops_data._read_output(ok_file, "article")
        assert ok_out.verdict == "ok"


class TestAgentReachRedditGuard:
    def test_skips_dead_unauthenticated_reddit_json(self, monkeypatch):
        import reddit_client

        monkeypatch.setattr(reddit_client, "is_configured", lambda: False)
        assert agent_reach._reddit_json_search("bitcoin", "Bitcoin", 5) == []
