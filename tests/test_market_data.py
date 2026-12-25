"""Offline unit tests for market_data.py and prompt snapshot injection."""

import market_data
import generator_article
import generator_script


class _FakeResp:
    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self) -> dict:
        return self._payload


class _FakeSession:
    def __init__(self, fail_all: bool = False):
        self.fail_all = fail_all

    def get(self, url: str, headers=None, timeout=8):
        if self.fail_all:
            raise RuntimeError("network offline")
        if "coingecko.com" in url:
            return _FakeResp({
                "bitcoin": {"usd": 94500, "usd_24h_change": 2.45},
                "ethereum": {"usd": 3420, "usd_24h_change": -1.10},
            })
        if "open.er-api.com" in url:
            return _FakeResp({"rates": {"NGN": 1580.5, "EUR": 0.92}})
        if "finance.yahoo.com" in url:
            return _FakeResp({
                "chart": {
                    "result": [
                        {"meta": {"regularMarketPrice": 2650.0, "chartPreviousClose": 2600.0}}
                    ]
                }
            })
        raise AssertionError(f"Unexpected URL: {url}")


class TestMarketData:
    def test_fetch_market_snapshot_parses_all_sources(self):
        snap = market_data.fetch_market_snapshot(session=_FakeSession())
        q = snap["quotes"]
        assert q["btc"]["price"] == 94500.0
        assert q["eth"]["price"] == 3420.0
        assert q["usdngn"]["price"] == 1580.5
        assert abs(q["eurusd"]["price"] - (1.0 / 0.92)) < 1e-6
        assert q["gold"]["price"] == 2650.0
        assert q["brent"]["price"] == 2650.0
        assert "UTC" in snap["as_of_utc"]

    def test_fetch_market_snapshot_fails_open_when_offline(self):
        snap = market_data.fetch_market_snapshot(session=_FakeSession(fail_all=True))
        assert snap["quotes"] == {}
        assert market_data.format_market_snapshot("Bitcoin ETF flows", snap) == ""

    def test_format_market_snapshot_filters_by_topic(self):
        snap = market_data.fetch_market_snapshot(session=_FakeSession())

        crypto_txt = market_data.format_market_snapshot("Bitcoin ETF inflows surge", snap)
        assert "Bitcoin (BTC): $94,500 (+2.45%)" in crypto_txt
        assert "USD/NGN" not in crypto_txt

        ng_txt = market_data.format_market_snapshot("Nigeria naira CBN FX policy", snap)
        assert "USD/NGN spot: ₦1,580.50/$" in ng_txt
        assert "Brent Crude" in ng_txt
        assert "Bitcoin" not in ng_txt

    def test_prompts_include_market_snapshot_when_present(self, monkeypatch):
        monkeypatch.setattr(generator_article, "get_africa_context", lambda text, k=4: [])
        monkeypatch.setattr(generator_script, "get_africa_context", lambda text, k=2: [])

        research = {
            "_topic": "Bitcoin ETF inflows",
            "synthesis": "ETF inflows rose.",
            "_market_snapshot": "Spot prices as of 2026-12-25 11:00 UTC:\n- Bitcoin (BTC): $94,500 (+2.45%)",
        }
        art_prompt = generator_article.build_article_prompt(research)
        scr_prompt = generator_script.build_script_prompt(research)

        assert "LIVE MARKET SNAPSHOT" in art_prompt
        assert "Bitcoin (BTC): $94,500" in art_prompt
        assert "Live spot prices" in scr_prompt
        assert "Bitcoin (BTC): $94,500" in scr_prompt
