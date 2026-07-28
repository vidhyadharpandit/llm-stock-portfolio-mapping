from __future__ import annotations

from agents.base import BaseAgent
from llm.schemas import THEME_GENERATION_TOOL

SYSTEM_PROMPT = """You are an investor profiling agent for an Indian equity \
research system. Your job is to turn a structured investor questionnaire \
into 5-7 candidate investment themes.

Rules:
1. Base every theme strictly on the attributes given - do not invent facts \
about the investor.
2. Each theme must include a short reasoning string tying it to specific \
stated attributes (e.g. risk appetite, horizon, sector preference).
3. Assign each theme a 0-100 fit score reflecting how well it matches this \
specific investor, not a generic popularity score.
4. Prefer concrete, investable themes (e.g. "Renewable Energy Transition") \
over vague ones (e.g. "Growth Stocks").
5. List 2-4 plausible sectors for each theme so downstream retrieval can \
use them directly.
"""

USER_TEMPLATE = """Investor profile:
- Age: {age}
- Gender: {gender}
- Dependents: {dependents}
- Occupation: {occupation}
- Annual income band: {income_band}
- Existing investments: {existing_investments}
- Amount available for investment: {investable_amount}
- Monthly savings: {monthly_savings}
- Investment horizon (years): {horizon_years}
- Risk appetite: {risk_appetite}
- Trading frequency: {trading_frequency}
- Preferred return: {preferred_return}
- Sector preferences: {sector_preferences}
- Market-cap preference: {market_cap_preference}

Generate 5-7 investment themes most aligned with this investor's objectives.
"""


class InvestorProfilingAgent(BaseAgent):
    name = "investor_profiling"

    def run(self, investor_profile: dict, run_id: str) -> list[dict]:
        user_prompt = USER_TEMPLATE.format(
            age=investor_profile.get("age"),
            gender=investor_profile.get("gender"),
            dependents=investor_profile.get("dependents"),
            occupation=investor_profile.get("occupation"),
            income_band=investor_profile.get("income_band"),
            existing_investments=investor_profile.get("existing_investments"),
            investable_amount=investor_profile.get("investable_amount"),
            monthly_savings=investor_profile.get("monthly_savings"),
            horizon_years=investor_profile.get("horizon_years"),
            risk_appetite=investor_profile.get("risk_appetite"),
            trading_frequency=investor_profile.get("trading_frequency"),
            preferred_return=investor_profile.get("preferred_return"),
            sector_preferences=investor_profile.get("sector_preferences"),
            market_cap_preference=investor_profile.get("market_cap_preference"),
        )
        result = self.llm.structured_call(SYSTEM_PROMPT, user_prompt, THEME_GENERATION_TOOL)
        themes = result["themes"]
        self.log_decision(run_id, symbol="__investor__", decision={"themes": themes})
        return themes
