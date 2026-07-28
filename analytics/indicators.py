"""
Deterministic technical-indicator computation and the Quantitative
Suitability Score (QSS), computed BEFORE any LLM call - the Quantitative
Analysis Agent hands these numbers to the LLM, it never asks the model to
compute or invent them.

    QSS = 0.30*T + 0.20*M + 0.15*V + 0.15*L + 0.20*F

No talib dependency - everything here is plain pandas/numpy so the
install stays light.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=window).mean()


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window, min_periods=window).mean()
    avg_loss = loss.rolling(window, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


def _macd_hist(close: pd.Series) -> pd.Series:
    macd_line = _ema(close, 12) - _ema(close, 26)
    signal_line = _ema(macd_line, 9)
    return macd_line - signal_line


def _atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def _adx(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr = _atr(df, window).replace(0, np.nan)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(window).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(window).mean() / atr
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100
    return dx.rolling(window, min_periods=window).mean().fillna(0.0)


def compute_raw_indicators(price_df: pd.DataFrame) -> dict:
    """price_df must have columns: date, open, high, low, close, volume,
    sorted ascending by date. Returns the latest value of each indicator
    plus a couple of derived ratios used by the scoring model below."""
    df = price_df.copy().sort_values("date").reset_index(drop=True)
    close = df["close"]

    df["sma50"] = _sma(close, 50)
    df["sma200"] = _sma(close, 200)
    df["rsi14"] = _rsi(close, 14)
    df["macd_hist"] = _macd_hist(close)
    df["atr14"] = _atr(df, 14)
    df["adx14"] = _adx(df, 14)
    df["adv20"] = (df["close"] * df["volume"]).rolling(20, min_periods=5).mean()

    latest = df.iloc[-1]
    macd_hist_positive_days = int((df["macd_hist"].tail(10) > 0).sum())

    return {
        "close": float(latest["close"]),
        "sma50": _safe_float(latest["sma50"]),
        "sma200": _safe_float(latest["sma200"]),
        "rsi14": _safe_float(latest["rsi14"]),
        "macd_hist": _safe_float(latest["macd_hist"]),
        "macd_hist_positive_days": macd_hist_positive_days,
        "adx14": _safe_float(latest["adx14"]),
        "atr14": _safe_float(latest["atr14"]),
        "atr_pct": _safe_float(latest["atr14"] / latest["close"] * 100) if latest["close"] else None,
        "adv20": _safe_float(latest["adv20"]),
        "history_days": int(len(df)),
    }


def _safe_float(v) -> float | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return float(v)


def score_trend(ind: dict) -> float:
    if ind["sma50"] is None or ind["sma200"] is None:
        return 50.0
    score = 50.0
    if ind["close"] > ind["sma50"] > ind["sma200"]:
        score = 85.0
    elif ind["close"] > ind["sma200"]:
        score = 65.0
    elif ind["close"] < ind["sma200"]:
        score = 30.0
    if ind["adx14"] and ind["adx14"] > 25:
        score = min(100.0, score + 10)
    return score


def score_momentum(ind: dict) -> float:
    rsi = ind["rsi14"] or 50.0
    score = 50.0
    if 55 <= rsi <= 70:
        score = 80.0
    elif 45 <= rsi < 55:
        score = 55.0
    elif rsi > 70:
        score = 60.0  # overbought - momentum present but riskier
    elif rsi < 30:
        score = 20.0
    if ind["macd_hist"] and ind["macd_hist"] > 0 and ind["macd_hist_positive_days"] >= 5:
        score = min(100.0, score + 10)
    return score


def score_volatility(ind: dict, risk_appetite: str) -> float:
    atr_pct = ind["atr_pct"]
    if atr_pct is None:
        return 50.0
    bands = {
        "low": (0, 2.5, 4.0),
        "medium": (0, 4.0, 7.0),
        "high": (0, 7.0, 12.0),
    }
    _, comfortable_ceiling, hard_ceiling = bands.get(risk_appetite.lower(), bands["medium"])
    if atr_pct <= comfortable_ceiling:
        return 85.0
    if atr_pct <= hard_ceiling:
        # linear falloff between comfortable and hard ceiling
        span = hard_ceiling - comfortable_ceiling
        return max(20.0, 85.0 - 65.0 * (atr_pct - comfortable_ceiling) / span)
    return 10.0


def score_liquidity(ind: dict) -> float:
    adv = ind["adv20"]  # avg daily traded value in INR
    if adv is None:
        return 50.0
    # Rough banding for NSE-listed names (INR daily traded value)
    if adv >= 500_000_000:
        return 90.0
    if adv >= 100_000_000:
        return 75.0
    if adv >= 20_000_000:
        return 55.0
    if adv >= 5_000_000:
        return 35.0
    return 15.0


def score_fundamentals(fundamentals: dict | None) -> tuple[float, bool]:
    """Returns (score, was_available). If no fundamentals payload was
    retrieved, returns a neutral 50 and flags it as unavailable so the
    calling agent can add a missing_data_flag rather than silently
    treating it as a real signal."""
    if not fundamentals:
        return 50.0, False
    roe = fundamentals.get("roe")
    debt_equity = fundamentals.get("debt_equity")
    cfo_positive = fundamentals.get("cfo_positive")
    score = 50.0
    if roe is not None:
        score += 15 if roe >= 15 else (-10 if roe < 5 else 0)
    if debt_equity is not None:
        score += 15 if debt_equity <= 0.5 else (-15 if debt_equity >= 1.5 else 0)
    if cfo_positive is not None:
        score += 10 if cfo_positive else -20
    return float(max(0.0, min(100.0, score))), True


def compute_qss(scores: dict[str, float]) -> float:
    return (
        0.30 * scores["trend_score"]
        + 0.20 * scores["momentum_score"]
        + 0.15 * scores["volatility_score"]
        + 0.15 * scores["liquidity_score"]
        + 0.20 * scores["fundamental_score"]
    )


def build_feature_snapshot(price_df: pd.DataFrame, risk_appetite: str,
                            fundamentals: dict | None = None) -> dict:
    """Top-level entry point the Quantitative Analysis Agent calls.
    Returns everything needed to (a) run hard filters, (b) compute QSS,
    and (c) hand a compact, LLM-ready feature snapshot to the LLM."""
    ind = compute_raw_indicators(price_df)
    fundamentals_score, fundamentals_available = score_fundamentals(fundamentals)

    scores = {
        "trend_score": round(score_trend(ind), 1),
        "momentum_score": round(score_momentum(ind), 1),
        "volatility_score": round(score_volatility(ind, risk_appetite), 1),
        "liquidity_score": round(score_liquidity(ind), 1),
        "fundamental_score": round(fundamentals_score, 1),
    }
    qss = round(compute_qss(scores), 1)

    hard_filter_flags = {
        "min_history_ok": ind["history_days"] >= 200,
        "liquidity_ok": scores["liquidity_score"] >= 35,
        "missing_data_ok": ind["sma200"] is not None,
    }
    missing_data_flags = []
    if not fundamentals_available:
        missing_data_flags.append("fundamentals_unavailable")
    if ind["history_days"] < 200:
        missing_data_flags.append("insufficient_price_history")

    return {
        "indicators": ind,
        "feature_snapshot": scores,
        "qss": qss,
        "hard_filter_flags": hard_filter_flags,
        "missing_data_flags": missing_data_flags,
    }
