"""
Historical price data connector.

Primary source: yfinance (free, no API key, reliable for NSE tickers via
the `.NS` suffix). This is a deliberate deviation from the thesis doc's
"try NSE official first" ordering: NSE's own historical endpoint is an
unofficial, cookie-gated, Cloudflare-fronted JSON API that breaks often
and needs a real browser session to look legitimate (see
connectors/nse_official.py for a best-effort implementation). For a
system that needs to *run reliably*, yfinance is the safer default;
NSE-official is kept as an opt-in fallback/cross-check, matching the
doc's "cross-source validation" step.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import pandas as pd

logger = logging.getLogger(__name__)


def _normalize(df: pd.DataFrame, source: str) -> pd.DataFrame:
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    rename_map = {"adj close": "adj_close", "date": "date"}
    df = df.rename(columns=rename_map)
    keep = ["date", "open", "high", "low", "close", "adj_close", "volume"]
    for col in keep:
        if col not in df.columns:
            df[col] = df.get("close")
    df = df[keep].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["source"] = source
    return df


def fetch_yfinance(symbol_ns: str, days: int) -> pd.DataFrame:
    """symbol_ns must already carry the exchange suffix, e.g. 'TATAPOWER.NS'."""
    import yfinance as yf  # imported lazily so the rest of the package
    # can be unit-tested in environments without yfinance installed.

    end = datetime.utcnow()
    start = end - timedelta(days=days)
    ticker = yf.Ticker(symbol_ns)
    hist = ticker.history(start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), auto_adjust=False)
    if hist.empty:
        logger.warning("yfinance returned no data for %s", symbol_ns)
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "adj_close", "volume", "source"])
    return _normalize(hist, source="yfinance")


def get_historical_prices(symbol_ns: str, days: int, allow_nse_fallback: bool = True) -> pd.DataFrame:
    """Try yfinance first; if it comes back empty, try the best-effort
    NSE official client. Returns an empty (but correctly-shaped)
    DataFrame if every source fails, so callers can check `.empty`
    and flag missing_price_data rather than crash."""
    try:
        df = fetch_yfinance(symbol_ns, days)
    except Exception as e:  # noqa: BLE001 - deliberately broad: any network/lib
        logger.warning("yfinance fetch failed for %s: %s", symbol_ns, e)
        df = pd.DataFrame()

    if not df.empty:
        return df

    if allow_nse_fallback:
        try:
            from connectors.nse_official import fetch_nse_official
            nse_symbol = symbol_ns.replace(".NS", "").replace(".BO", "")
            df = fetch_nse_official(nse_symbol, days)
            if not df.empty:
                return df
        except Exception as e:  # noqa: BLE001
            logger.warning("NSE official fallback failed for %s: %s", symbol_ns, e)

    return pd.DataFrame(columns=["date", "open", "high", "low", "close", "adj_close", "volume", "source"])
