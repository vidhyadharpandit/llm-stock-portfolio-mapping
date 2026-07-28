from __future__ import annotations

from agents.base import BaseAgent
from llm.schemas import QUANTITATIVE_DECISION_TOOL

SYSTEM_PROMPT = """You are a quantitative equity analysis agent for the \
Indian stock market. Your task is to decide whether a stock is suitable to \
BUY for the current investor context.

Rules:
1. Use only the provided structured features and any explicitly retrieved \
tool outputs.
2. Do not invent prices, ratios, or filings.
3. Think step by step internally, but return only the required structured \
output.
4. A BUY decision requires: hard filters passed, quantitative evidence \
aligned across trend, momentum, volatility, liquidity, and fundamentals, \
and compatibility with investor risk appetite and horizon.
5. If evidence is insufficient or conflicting, return IGNORE.
6. Explain the decision concisely in the rationale fields.
7. A BUY additionally requires a Quantitative Suitability Score (QSS) of at \
least 60 AND all hard_filter_flags true - if either condition fails, return \
IGNORE regardless of how the individual sub-scores look.
"""

USER_TEMPLATE = """Investor context:
- Risk appetite: {risk_appetite}
- Horizon days: {horizon_days}
- Theme: {theme}

Stock:
- Symbol: {symbol}
- Company: {company_name}
- Sector: {sector}
- Industry: {industry}
- Market cap bucket: {market_cap_bucket}

Feature snapshot (0-100 each): {feature_snapshot}
Quantitative Suitability Score (QSS): {qss}
Hard filter flags: {hard_filter_flags}
Missing data flags: {missing_data_flags}
Raw indicators (for reference only, already summarized above): {indicators}
"""


class QuantitativeAnalysisAgent(BaseAgent):
    name = "quantitative_analysis"

    def run(self, company: dict, historical_result: dict, investor_profile: dict, run_id: str) -> dict:
        if not historical_result.get("data_available"):
            decision = {
                "symbol": company["symbol"],
                "decision": "IGNORE",
                "buy_candidate_quantitative": False,
                "reason_codes": ["NO_PRICE_DATA"],
                "rationale_short": "No historical price data was available for this symbol.",
                "rationale_detailed": "The Historical Data Agent could not retrieve price data "
                                       "from any configured source, so no quantitative decision can be made.",
                "confidence_raw": 0.0,
                "needs_review": True,
                "missing_data_flags": ["no_price_data"],
            }
            self.log_decision(run_id, company["symbol"], decision)
            return decision

        user_prompt = USER_TEMPLATE.format(
            risk_appetite=investor_profile.get("risk_appetite"),
            horizon_days=int(investor_profile.get("horizon_years", 1)) * 365,
            theme=company.get("theme"),
            symbol=company["symbol"],
            company_name=company.get("company_name"),
            sector=company.get("sector"),
            industry=company.get("industry"),
            market_cap_bucket=company.get("market_cap_bucket", investor_profile.get("market_cap_preference")),
            feature_snapshot=historical_result["feature_snapshot"],
            qss=historical_result["qss"],
            hard_filter_flags=historical_result["hard_filter_flags"],
            missing_data_flags=historical_result["missing_data_flags"],
            indicators=historical_result["indicators"],
        )
        decision = self.llm.structured_call(SYSTEM_PROMPT, user_prompt, QUANTITATIVE_DECISION_TOOL)
        self.log_decision(run_id, company["symbol"], decision)
        return decision
