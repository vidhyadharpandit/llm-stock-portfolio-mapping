import numpy as np
import pandas as pd

from analytics.indicators import build_feature_snapshot, compute_qss


def _make_price_df(n=300, seed=0, drift=0.15, vol=1.2):
    rng = np.random.default_rng(seed)
    price = 100 + np.cumsum(rng.normal(drift, vol, n))
    dates = pd.date_range("2025-01-01", periods=n, freq="B").astype(str)
    return pd.DataFrame({
        "date": dates,
        "open": price + rng.normal(0, 0.5, n),
        "high": price + np.abs(rng.normal(1, 0.5, n)),
        "low": price - np.abs(rng.normal(1, 0.5, n)),
        "close": price,
        "volume": rng.integers(1_000_000, 5_000_000, n),
    })


def test_uptrend_scores_high_trend():
    df = _make_price_df(drift=0.3, vol=0.8)
    out = build_feature_snapshot(df, risk_appetite="medium")
    assert out["feature_snapshot"]["trend_score"] >= 60
    assert out["hard_filter_flags"]["min_history_ok"] is True


def test_short_history_fails_hard_filter():
    df = _make_price_df(n=50)
    out = build_feature_snapshot(df, risk_appetite="medium")
    assert out["hard_filter_flags"]["min_history_ok"] is False
    assert "insufficient_price_history" in out["missing_data_flags"]


def test_missing_fundamentals_flagged():
    df = _make_price_df()
    out = build_feature_snapshot(df, risk_appetite="medium", fundamentals=None)
    assert "fundamentals_unavailable" in out["missing_data_flags"]
    assert out["feature_snapshot"]["fundamental_score"] == 50.0


def test_qss_formula_weights():
    scores = {
        "trend_score": 100, "momentum_score": 0, "volatility_score": 0,
        "liquidity_score": 0, "fundamental_score": 0,
    }
    assert compute_qss(scores) == 30.0  # only the 0.30 trend weight contributes
