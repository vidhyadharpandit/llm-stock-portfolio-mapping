from __future__ import annotations

import re

from agents.base import BaseAgent
from config import CONFIG
from llm.schemas import SENTIMENT_ARTICLE_TOOL

SYSTEM_PROMPT = """You are a financial news sentiment and event-analysis \
agent for Indian equities.

Your task:
1. Determine whether the article/filing is relevant to the target stock.
2. Classify its event type (e.g. earnings beat/miss, guidance raise/cut, \
order win/contract loss, regulatory approval/action, capex/acquisition/ \
divestiture, governance change/fraud/litigation, funding/debt refinancing/ \
rating change, macro-sector commentary, rumor/clarification/rebuttal).
3. Classify sentiment from the perspective of likely stock-price impact: \
POSITIVE, NEGATIVE, or NEUTRAL.
4. Estimate event severity, horizon, and whether the event is resolved or \
unresolved.
5. Think step by step internally, but return only the required structured \
output.
6. Do not hallucinate. If the evidence is weak or ambiguous, say so and \
lower your confidence.
"""

USER_TEMPLATE = """Target stock:
- Symbol: {symbol}
- Company: {company_name}
- Sector: {sector}

Investor context:
- Risk appetite: {risk_appetite}
- Horizon days: {horizon_days}
- Theme: {theme}

Article:
- article_id: {article_id}
- Title: {title}
- Summary: {summary}
- Source: {source}
- Published at: {published_at}
"""


def _mask_company_name(text: str, company_name: str) -> str:
    if not text or not company_name:
        return text
    pattern = re.compile(re.escape(company_name), re.IGNORECASE)
    return pattern.sub("[TARGET_COMPANY]", text)


class SentimentAnalysisAgent(BaseAgent):
    name = "sentiment_analysis"

    def _classify_article(self, article: dict, company: dict, investor_profile: dict,
                           mask_company_name: bool) -> dict:
        title = article.get("title") or ""
        summary = article.get("summary") or ""
        company_name = company.get("company_name", "")
        if mask_company_name:
            title = _mask_company_name(title, company_name)
            summary = _mask_company_name(summary, company_name)

        user_prompt = USER_TEMPLATE.format(
            symbol=company["symbol"],
            company_name="[TARGET_COMPANY]" if mask_company_name else company_name,
            sector=company.get("sector"),
            risk_appetite=investor_profile.get("risk_appetite"),
            horizon_days=int(investor_profile.get("horizon_years", 1)) * 365,
            theme=company.get("theme"),
            article_id=article["article_id"],
            title=title,
            summary=summary,
            source=article.get("source"),
            published_at=article.get("published_at"),
        )
        return self.llm.structured_call(SYSTEM_PROMPT, user_prompt, SENTIMENT_ARTICLE_TOOL)

    def run(self, company: dict, articles: list[dict], investor_profile: dict, run_id: str) -> dict:
        symbol = company["symbol"]
        if not articles:
            result = {
                "symbol": symbol,
                "lookback_days": CONFIG.news_lookback_days,
                "articles_considered": 0,
                "official_filings_considered": 0,
                "event_summary": [],
                "weighted_sentiment_score": 0.0,
                "llm_decision": "INSUFFICIENT_EVIDENCE",
                "buy_candidate_sentiment": False,
                "confidence_raw": 0.0,
                "rationale": "No news articles were available for this stock in the lookback window.",
                "provenance_refs": [],
            }
            self.log_decision(run_id, symbol, result)
            return result

        classifications = []
        for article in articles:
            pass_a = self._classify_article(article, company, investor_profile, mask_company_name=False)
            if CONFIG.sentiment_bias_control:
                pass_b = self._classify_article(article, company, investor_profile, mask_company_name=True)
                # Bias-control rule: if the masked pass disagrees on polarity,
                # trust the more conservative (lower-confidence / more NEUTRAL)
                # of the two rather than the name-visible pass, since research
                # shows company-name priors can inflate positivity.
                if pass_a["polarity"] != pass_b["polarity"]:
                    final = pass_b if pass_b["polarity"] == "NEUTRAL" else pass_a
                    final["confidence_raw"] = min(pass_a["confidence_raw"], pass_b["confidence_raw"]) * 0.8
                    final["rationale_short"] += " (bias-control: name-visible/masked passes disagreed; confidence reduced.)"
                else:
                    final = pass_a
            else:
                final = pass_a
            classifications.append(final)

        relevant = [c for c in classifications if c.get("relevant_to_target")]
        official_filings_considered = sum(
            1 for a in articles if a.get("provider") == "indianapi" or "filing" in (a.get("source") or "").lower()
        )

        severity_weight = {"LOW": 0.5, "MEDIUM": 1.0, "HIGH": 1.5}
        polarity_sign = {"POSITIVE": 1.0, "NEGATIVE": -1.0, "NEUTRAL": 0.0}
        weighted_scores = [
            polarity_sign[c["polarity"]] * severity_weight[c["severity"]] * c["confidence_raw"]
            for c in relevant
        ]
        weighted_sentiment_score = round(sum(weighted_scores) / len(weighted_scores), 3) if weighted_scores else 0.0

        unresolved_high_severity_negative = any(
            c["polarity"] == "NEGATIVE" and c["severity"] == "HIGH" and c["resolved_status"] == "UNRESOLVED"
            for c in relevant
        )

        distinct_sources = len(set(a.get("source") for a in articles if a.get("source")))
        has_two_independent_sources = distinct_sources >= 2 or official_filings_considered >= 1

        avg_confidence = round(sum(c["confidence_raw"] for c in relevant) / len(relevant), 3) if relevant else 0.0

        buy_candidate_sentiment = (
            avg_confidence >= 0.65
            and weighted_sentiment_score > 0.20
            and has_two_independent_sources
            and not unresolved_high_severity_negative
        )

        event_summary = [
            {"event_type": c["event_type"], "polarity": c["polarity"], "severity": c["severity"]}
            for c in relevant
        ]

        result = {
            "symbol": symbol,
            "lookback_days": CONFIG.news_lookback_days,
            "articles_considered": len(articles),
            "official_filings_considered": official_filings_considered,
            "event_summary": event_summary,
            "weighted_sentiment_score": weighted_sentiment_score,
            "llm_decision": "POSITIVE_BUYABLE" if buy_candidate_sentiment else "NOT_BUYABLE",
            "buy_candidate_sentiment": buy_candidate_sentiment,
            "confidence_raw": avg_confidence,
            "rationale": (
                f"{len(relevant)}/{len(articles)} articles judged relevant; "
                f"weighted sentiment {weighted_sentiment_score}, avg confidence {avg_confidence}, "
                f"unresolved high-severity negative event: {unresolved_high_severity_negative}."
            ),
            "provenance_refs": [f"news://article/{a['article_id']}" for a in articles],
            "article_classifications": classifications,
        }
        self.log_decision(run_id, symbol, result)
        return result
