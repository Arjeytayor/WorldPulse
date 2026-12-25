"""Lightweight, fail-open spot market-data snapshot for article/script grounding.

Fetches current spot figures from free, no-key public endpoints so generated
briefs can cite real dated numbers (BTC, ETH, Gold, Brent, WTI, US 10Y, DXY,
S&P 500, USD/NGN, EUR/USD) instead of guessing from LLM training memory.

Every individual fetch is isolated and fail-open: if an endpoint is down or
rate-limited, that line is omitted and the pipeline continues unaffected.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

import requests

from logger import logger

_TIMEOUT = 8
_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) WorldPulse/1.0"}

_COINGECKO_URL = (
    "https://api.coingecko.com/api/v3/simple/price"
    "?ids=bitcoin,ethereum&vs_currencies=usd&include_24hr_change=true"
)
_YAHOO_CHART_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=5d&interval=1d"
)
_FX_URL = "https://open.er-api.com/v6/latest/USD"

_YAHOO_SYMBOLS: dict[str, tuple[str, str]] = {
    "gold": ("GC=F", "Gold (COMEX)"),
    "brent": ("BZ=F", "Brent Crude"),
    "wti": ("CL=F", "WTI Crude"),
    "us10y": ("^TNX", "US 10Y Yield"),
    "dxy": ("DX-Y.NYB", "US Dollar Index (DXY)"),
    "sp500": ("^GSPC", "S&P 500"),
}

_TOPIC_BUCKETS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("bitcoin", "btc", "ethereum", "eth", "crypto", "stablecoin", "defi"), ("btc", "eth", "us10y", "dxy")),
    (("oil", "opec", "brent", "wti", "crude", "iran", "hormuz", "energy"), ("brent", "wti", "dxy", "gold")),
    (("gold", "bullion", "safe haven", "precious"), ("gold", "us10y", "dxy")),
    (("naira", "cbn", "nigeria", "africa", "lagos"), ("usdngn", "brent", "dxy")),
    (("euro", "ecb", "eurusd", "eurozone"), ("eurusd", "dxy", "us10y")),
    (("fed", "federal reserve", "inflation", "cpi", "pce", "treasury", "yield", "bond", "dollar", "tariff"), ("us10y", "dxy", "sp500", "gold")),
)
_DEFAULT_KEYS: tuple[str, ...] = ("sp500", "us10y", "dxy", "gold", "brent")


def _fetch_crypto(session: requests.Session) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    try:
        r = session.get(_COINGECKO_URL, headers=_HEADERS, timeout=_TIMEOUT)
        r.raise_for_status()
        payload = r.json()
        for key, cg_id in (("btc", "bitcoin"), ("eth", "ethereum")):
            item = payload.get(cg_id) or {}
            price = item.get("usd")
            if isinstance(price, (int, float)):
                chg = item.get("usd_24h_change")
                out[key] = {
                    "price": float(price),
                    "change_pct": float(chg) if isinstance(chg, (int, float)) else None,
                }
    except Exception as exc:
        logger.warning(f"Market snapshot (crypto) unavailable: {exc}")
    return out


def _fetch_yahoo_quote(session: requests.Session, symbol: str) -> dict[str, float | None] | None:
    try:
        url = _YAHOO_CHART_URL.format(symbol=quote(symbol, safe=""))
        r = session.get(url, headers=_HEADERS, timeout=_TIMEOUT)
        r.raise_for_status()
        result = (r.json().get("chart") or {}).get("result") or []
        if not result:
            return None
        meta = result[0].get("meta") or {}
        price = meta.get("regularMarketPrice")
        prev = meta.get("chartPreviousClose") or meta.get("previousClose")
        if not isinstance(price, (int, float)):
            return None
        chg = None
        if isinstance(prev, (int, float)) and prev > 0:
            chg = ((float(price) - float(prev)) / float(prev)) * 100.0
        return {"price": float(price), "change_pct": chg}
    except Exception as exc:
        logger.warning(f"Market snapshot ({symbol}) unavailable: {exc}")
        return None


def _fetch_fx(session: requests.Session) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    try:
        r = session.get(_FX_URL, headers=_HEADERS, timeout=_TIMEOUT)
        r.raise_for_status()
        rates = r.json().get("rates") or {}
        ngn = rates.get("NGN")
        eur = rates.get("EUR")
        if isinstance(ngn, (int, float)) and ngn > 0:
            out["usdngn"] = {"price": float(ngn), "change_pct": None}
        if isinstance(eur, (int, float)) and eur > 0:
            out["eurusd"] = {"price": 1.0 / float(eur), "change_pct": None}
    except Exception as exc:
        logger.warning(f"Market snapshot (FX) unavailable: {exc}")
    return out


def fetch_market_snapshot(session: requests.Session | None = None) -> dict[str, Any]:
    """Fetch a best-effort dict of current spot quotes. Never raises."""
    sess = session or requests.Session()
    quotes: dict[str, dict[str, float | None]] = {}

    quotes.update(_fetch_crypto(sess))
    for key, (symbol, _label) in _YAHOO_SYMBOLS.items():
        q = _fetch_yahoo_quote(sess, symbol)
        if q is not None:
            quotes[key] = q
    quotes.update(_fetch_fx(sess))

    return {
        "as_of_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "quotes": quotes,
    }


def _select_keys_for_topic(topic: str) -> list[str]:
    low = (topic or "").lower()
    keys: list[str] = []
    for keywords, bucket_keys in _TOPIC_BUCKETS:
        if any(kw in low for kw in keywords):
            for k in bucket_keys:
                if k not in keys:
                    keys.append(k)
    return keys if keys else list(_DEFAULT_KEYS)


def _format_quote_line(key: str, q: dict[str, float | None]) -> str:
    price = q["price"]
    chg = q.get("change_pct")
    chg_str = f" ({chg:+.2f}%)" if chg is not None else ""

    if key == "btc":
        return f"- Bitcoin (BTC): ${price:,.0f}{chg_str}"
    if key == "eth":
        return f"- Ethereum (ETH): ${price:,.0f}{chg_str}"
    if key == "gold":
        return f"- Gold (COMEX): ${price:,.2f}/oz{chg_str}"
    if key == "brent":
        return f"- Brent Crude: ${price:,.2f}/bbl{chg_str}"
    if key == "wti":
        return f"- WTI Crude: ${price:,.2f}/bbl{chg_str}"
    if key == "us10y":
        return f"- US 10Y Treasury Yield: {price:.2f}%{chg_str}"
    if key == "dxy":
        return f"- US Dollar Index (DXY): {price:.2f}{chg_str}"
    if key == "sp500":
        return f"- S&P 500: {price:,.1f}{chg_str}"
    if key == "usdngn":
        return f"- USD/NGN spot: ₦{price:,.2f}/$"
    if key == "eurusd":
        return f"- EUR/USD: {price:.4f}"
    return f"- {key}: {price:.2f}{chg_str}"


def format_market_snapshot(topic: str, snapshot: dict[str, Any] | None) -> str:
    """Format only the spot quotes relevant to *topic* for prompt injection."""
    if not snapshot:
        return ""
    quotes = snapshot.get("quotes") or {}
    if not quotes:
        return ""

    keys = _select_keys_for_topic(topic)
    lines = [_format_quote_line(k, quotes[k]) for k in keys if k in quotes]
    if not lines:
        # Fall back to any available default quotes if topic-specific feeds failed
        lines = [_format_quote_line(k, quotes[k]) for k in _DEFAULT_KEYS if k in quotes]
    if not lines:
        return ""

    as_of = snapshot.get("as_of_utc", "")
    header = f"Spot prices as of {as_of}:" if as_of else "Spot prices:"
    return header + "\n" + "\n".join(lines)
