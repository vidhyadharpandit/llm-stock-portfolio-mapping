from __future__ import annotations

from agents.base import BaseAgent
from analytics.indicators import build_feature_snapshot
from config import CONFIG
from connectors import indian_stock_api, price_data
from storage import db


class HistoricalDataAgent(BaseAgent):
    """No LLM calls here - purely deterministic fetch + feature
    computation, per the thesis doc (the Quant Analysis Agent is where
    LLM reasoning happens, on top of these numbers)."""
    name = "historical_data"

    def run(self, symbol: str, risk_appetite: str, run_id: str) -> dict:
        price_df = price_data.get_historical_prices(symbol, days=CONFIG.price_history_days)
        if price_df.empty:
            self.logger.warning("No price data available for %s from any source.", symbol)
            result = {
                "symbol": symbol,
                "data_available": False,
                "feature_snapshot": {},
                "qss": None,
                "hard_filter_flags": {"min_history_ok": False, "liquidity_ok": False, "missing_data_ok": False},
                "missing_data_flags": ["no_price_data"],
            }
            self.log_decision(run_id, symbol, result)
            return result

        db.insert_prices(symbol, price_df.to_dict("records"), source=price_df["source"].iloc[-1])

        fundamentals = None
        stock_payload = indian_stock_api.get_stock(symbol.replace(".NS", ""))
        if stock_payload:
            fin = stock_payload.get("financials") or stock_payload.get("keyMetrics") or {}
            fundamentals = {
                "roe": fin.get("roe"),
                "debt_equity": fin.get("debtToEquity") or fin.get("debt_equity"),
                "cfo_positive": fin.get("cfoPositive"),
            }

        snapshot = build_feature_snapshot(price_df, risk_appetite=risk_appetite, fundamentals=fundamentals)
        result = {"symbol": symbol, "data_available": True, **snapshot}
        self.log_decision(run_id, symbol, result)
        return result
