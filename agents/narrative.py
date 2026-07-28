from __future__ import annotations

from agents.base import BaseAgent
from llm.llm_client import pretty
from llm.schemas import NARRATIVE_TOOL

SYSTEM_PROMPT = """You are a personalized portfolio narrative agent for an \
Indian retail investor. You are given: the investor's profile, a list of \
stocks flagged BUY on quantitative grounds, a list of stocks flagged \
buyable on sentiment grounds, and any critic notes. Synthesize a portfolio \
recommendation that:
1. Weights allocation buckets by both quantitative alignment (risk/horizon \
fit) and sentiment momentum - prefer stocks that clear BOTH bars, but you \
may include a quantitative-only pick if sentiment evidence was simply \
absent (not negative).
2. Explains its rationale in plain language addressed to the investor.
3. Lists specific tickers per bucket with an approximate weight percentage \
that sums to ~100%.
4. Flags anything the critic raised as a material concern.
5. Never invents a stock, price target, or fact not present in the inputs.
"""

USER_TEMPLATE = """Investor profile: {investor_profile}

Stocks with a quantitative BUY:
{quant_buys}

Stocks with a sentiment BUY:
{sentiment_buys}

Critic notes (issues flagged, if any):
{critic_notes}
"""


class PersonalizedNarrativeAgent(BaseAgent):
    name = "narrative"

    def run(self, investor_profile: dict, quant_results: list[dict], sentiment_results: list[dict],
            critic_notes: list[dict], run_id: str) -> dict:
        quant_buys = [r for r in quant_results if r.get("buy_candidate_quantitative")]
        sentiment_buys = [r for r in sentiment_results if r.get("buy_candidate_sentiment")]

        user_prompt = USER_TEMPLATE.format(
            investor_profile=pretty(investor_profile),
            quant_buys=pretty(quant_buys) if quant_buys else "None",
            sentiment_buys=pretty(sentiment_buys) if sentiment_buys else "None",
            critic_notes=pretty(critic_notes) if critic_notes else "None",
        )
        narrative = self.llm.structured_call(SYSTEM_PROMPT, user_prompt, NARRATIVE_TOOL, max_tokens=3000)
        self.log_decision(run_id, symbol="__portfolio__", decision=narrative)
        return narrative
