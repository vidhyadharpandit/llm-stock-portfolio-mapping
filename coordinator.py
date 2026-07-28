"""
Coordinator: the "root agent" described in the thesis - dispatches work to
every specialized agent in order, running independent per-company work in
parallel with a thread pool (all the I/O here is network calls to the LLM
or a data API, so threads are enough; no need for asyncio).

Pipeline:
    investor_profiling -> company_list
        -> per company, in parallel: historical_data, business_news
        -> per company, in parallel: quantitative_analysis, sentiment_analysis
        -> per company: critic review of both decisions
    -> narrative

Every agent decision is written to the SQLite decision registry
(storage/db.py) under `run_id`, so `storage.db.get_decisions_for_run(run_id)`
always reconstructs the full reasoning trail for a given pipeline run.
"""
from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

from agents.business_news import BusinessNewsAgent
from agents.company_list import CompanyListAgent
from agents.critic import CriticAgent
from agents.historical_data import HistoricalDataAgent
from agents.investor_profiling import InvestorProfilingAgent
from agents.narrative import PersonalizedNarrativeAgent
from agents.quantitative_analysis import QuantitativeAnalysisAgent
from agents.sentiment_analysis import SentimentAnalysisAgent
from config import CONFIG
from llm.llm_client import LLMClient

logger = logging.getLogger("coordinator")


class Coordinator:
    def __init__(self):
        llm_client = LLMClient()
        self.investor_profiling_agent = InvestorProfilingAgent(llm_client)
        self.company_list_agent = CompanyListAgent(llm_client)
        self.historical_data_agent = HistoricalDataAgent(llm_client)
        self.business_news_agent = BusinessNewsAgent(llm_client)
        self.quant_agent = QuantitativeAnalysisAgent(llm_client)
        self.sentiment_agent = SentimentAnalysisAgent(llm_client)
        self.critic_agent = CriticAgent(llm_client)
        self.narrative_agent = PersonalizedNarrativeAgent(llm_client)

    def _collect_company_data(self, company: dict, investor_profile: dict, run_id: str) -> dict:
        symbol = company["symbol"]
        with ThreadPoolExecutor(max_workers=2) as ex:
            hist_future = ex.submit(
                self.historical_data_agent.run, symbol, investor_profile.get("risk_appetite", "medium"), run_id
            )
            news_future = ex.submit(
                self.business_news_agent.run, symbol, company.get("company_name", symbol), run_id
            )
            historical_result = hist_future.result()
            articles = news_future.result()
        return {"historical_result": historical_result, "articles": articles}

    def _analyze_company(self, company: dict, data: dict, investor_profile: dict, run_id: str) -> dict:
        symbol = company["symbol"]
        with ThreadPoolExecutor(max_workers=2) as ex:
            quant_future = ex.submit(
                self.quant_agent.run, company, data["historical_result"], investor_profile, run_id
            )
            sentiment_future = ex.submit(
                self.sentiment_agent.run, company, data["articles"], investor_profile, run_id
            )
            quant_result = quant_future.result()
            sentiment_result = sentiment_future.result()

        critic_notes = []
        for agent_name, decision, inputs in [
            ("quantitative_analysis", quant_result, data["historical_result"]),
            ("sentiment_analysis", sentiment_result, {"articles_considered": len(data["articles"])}),
        ]:
            try:
                review = self.critic_agent.review(agent_name, decision, inputs, run_id, symbol)
                if review.get("recommend_rerun") or review.get("severity", 0) >= 6:
                    critic_notes.append({"symbol": symbol, "agent": agent_name, **review})
            except Exception as e:  # noqa: BLE001 - critic pass is best-effort, never blocks the pipeline
                logger.warning("Critic review failed for %s/%s: %s", symbol, agent_name, e)

        return {"quant_result": quant_result, "sentiment_result": sentiment_result, "critic_notes": critic_notes}

    def run_pipeline(self, investor_profile: dict) -> dict:
        run_id = str(uuid.uuid4())
        logger.info("Starting pipeline run %s", run_id)

        for warning in CONFIG.sanity_check():
            logger.warning(warning)

        themes = self.investor_profiling_agent.run(investor_profile, run_id)
        logger.info("Generated %d themes", len(themes))

        companies = self.company_list_agent.run(themes, investor_profile, run_id)
        logger.info("Shortlisted %d companies", len(companies))

        quant_results, sentiment_results, all_critic_notes = [], [], []

        with ThreadPoolExecutor(max_workers=4) as ex:
            data_futures = {
                ex.submit(self._collect_company_data, c, investor_profile, run_id): c for c in companies
            }
            company_data = {}
            for fut in as_completed(data_futures):
                c = data_futures[fut]
                try:
                    company_data[c["symbol"]] = fut.result()
                except Exception as e:  # noqa: BLE001
                    logger.error("Data collection failed for %s: %s", c["symbol"], e)

        with ThreadPoolExecutor(max_workers=4) as ex:
            analysis_futures = {
                ex.submit(self._analyze_company, c, company_data[c["symbol"]], investor_profile, run_id): c
                for c in companies if c["symbol"] in company_data
            }
            for fut in as_completed(analysis_futures):
                c = analysis_futures[fut]
                try:
                    result = fut.result()
                    quant_results.append(result["quant_result"])
                    sentiment_results.append(result["sentiment_result"])
                    all_critic_notes.extend(result["critic_notes"])
                except Exception as e:  # noqa: BLE001
                    logger.error("Analysis failed for %s: %s", c["symbol"], e)

        narrative = self.narrative_agent.run(
            investor_profile, quant_results, sentiment_results, all_critic_notes, run_id
        )

        return {
            "run_id": run_id,
            "themes": themes,
            "companies": companies,
            "quant_results": quant_results,
            "sentiment_results": sentiment_results,
            "critic_notes": all_critic_notes,
            "narrative": narrative,
        }
