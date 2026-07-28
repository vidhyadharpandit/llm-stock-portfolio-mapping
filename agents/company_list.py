from __future__ import annotations

import logging

from agents.base import BaseAgent
from connectors import indian_stock_api
from llm.schemas import COMPANY_JUSTIFICATION_TOOL
from ontology.theme_graph import ThemeGraph
from storage import db, vector_store

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an equity research agent deciding whether a \
candidate NSE-listed company genuinely belongs in an investor's theme-based \
shortlist. Use ONLY the evidence bundle given to you - never invent sector, \
financial, or business-description facts. If the evidence is too thin to \
decide, set include=false and say so in the rationale."""

USER_TEMPLATE = """Investor theme: {theme_name}
Theme reasoning: {theme_reasoning}
Investor risk appetite: {risk_appetite}
Investor market-cap preference: {market_cap_preference}

Candidate company evidence bundle:
- Symbol: {symbol}
- Company name: {company_name}
- Sector (from data source): {sector}
- Industry (from data source): {industry}
- Exchange: {exchange}

Decide whether this company should be included in the shortlist for this theme.
"""

HARD_EXCLUSIONS = {"tobacco", "alcohol", "gambling"}


class CompanyListAgent(BaseAgent):
    name = "company_list"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.theme_graph = ThemeGraph()

    def _candidates_for_theme(self, theme: dict) -> list[dict]:
        """Deterministic retrieval: expand the theme via the ontology,
        then query the Indian Stock Market API's industry_search for each
        sector/industry. Falls back to whatever sectors the LLM already
        attached to the theme if the API key isn't configured or a query
        returns nothing."""
        expansion = self.theme_graph.expand_theme(theme["name"])
        query_terms = expansion["industries"] or expansion["sectors"] or theme.get("sectors", [])

        candidates: dict[str, dict] = {}
        for term in query_terms:
            for raw in indian_stock_api.industry_search(term):
                symbol = raw.get("exchangeCodeNsi") or raw.get("tickerId") or raw.get("symbol")
                if not symbol:
                    continue
                candidates[symbol] = {
                    "symbol": symbol if symbol.endswith(".NS") else f"{symbol}.NS",
                    "company_name": raw.get("companyName", symbol),
                    "sector": raw.get("mgSector", term),
                    "industry": raw.get("mgIndustry", term),
                    "exchange": "NSE",
                }
        return list(candidates.values())

    def _passes_hard_filters(self, candidate: dict, investor_profile: dict) -> bool:
        exclusions = set(x.lower() for x in investor_profile.get("exclusions", []))
        text = f"{candidate.get('sector','')} {candidate.get('industry','')}".lower()
        if any(ex in text for ex in exclusions | HARD_EXCLUSIONS):
            return False
        if candidate.get("exchange") != "NSE":
            return False
        return True

    def run(self, themes: list[dict], investor_profile: dict, run_id: str,
            max_companies_per_theme: int = 5) -> list[dict]:
        shortlist: list[dict] = []

        for theme in themes:
            candidates = self._candidates_for_theme(theme)
            candidates = [c for c in candidates if self._passes_hard_filters(c, investor_profile)]

            if not candidates:
                self.logger.warning(
                    "No candidates found for theme '%s' (check INDIAN_STOCK_API_KEY / "
                    "ontology coverage for this theme).", theme["name"]
                )
                continue

            # Optional semantic re-rank if the vector store already has
            # embeddings for these companies (upserted on a prior run).
            try:
                vector_store.upsert_company_docs(candidates)
                ranked_symbols = vector_store.query_companies_by_theme(
                    f"{theme['name']}: {theme['reasoning']}", n_results=len(candidates)
                )
                order = {s: i for i, s in enumerate(ranked_symbols)}
                candidates.sort(key=lambda c: order.get(c["symbol"], len(candidates)))
            except Exception as e:  # noqa: BLE001 - vector store is optional enrichment
                self.logger.info("Semantic re-rank skipped (%s).", e)

            kept_for_theme = 0
            for candidate in candidates:
                if kept_for_theme >= max_companies_per_theme:
                    break
                user_prompt = USER_TEMPLATE.format(
                    theme_name=theme["name"],
                    theme_reasoning=theme["reasoning"],
                    risk_appetite=investor_profile.get("risk_appetite"),
                    market_cap_preference=investor_profile.get("market_cap_preference"),
                    symbol=candidate["symbol"],
                    company_name=candidate["company_name"],
                    sector=candidate["sector"],
                    industry=candidate["industry"],
                    exchange=candidate["exchange"],
                )
                decision = self.llm.structured_call(
                    SYSTEM_PROMPT, user_prompt, COMPANY_JUSTIFICATION_TOOL
                )
                self.log_decision(run_id, candidate["symbol"], decision)
                if decision.get("include"):
                    candidate["theme"] = theme["name"]
                    candidate["theme_alignment_score"] = decision["theme_alignment_score"]
                    candidate["rationale"] = decision["rationale"]
                    db.upsert_company(candidate)
                    shortlist.append(candidate)
                    kept_for_theme += 1

        return shortlist
