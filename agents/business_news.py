from __future__ import annotations

from agents.base import BaseAgent
from connectors import indian_stock_api, news_aggregator
from storage import db, vector_store


class BusinessNewsAgent(BaseAgent):
    """Also purely deterministic fetch/dedup - the News Sentiment
    Analysis Agent is where the LLM reasons over these articles."""
    name = "business_news"

    def run(self, symbol: str, company_name: str, run_id: str) -> list[dict]:
        articles = news_aggregator.fetch_and_dedupe(company_name, symbol)

        # Fold in the Indian Stock Market API's own recent-news field as
        # an additional signal source when available.
        try:
            extra = indian_stock_api.stock_news(symbol.replace(".NS", ""))
            for item in extra:
                url = item.get("url", "")
                if url and not any(a.get("url") == url for a in articles):
                    articles.append({
                        "article_id": f"indianapi_{abs(hash(url))}",
                        "title": item.get("title"),
                        "summary": item.get("summary") or item.get("description"),
                        "url": url,
                        "source": item.get("source", "indianapi"),
                        "published_at": item.get("date") or item.get("published_at"),
                        "provider_sentiment_score": None,
                        "provider": "indianapi",
                    })
        except Exception as e:  # noqa: BLE001
            self.logger.info("Indian Stock API recent-news fold-in skipped (%s).", e)

        if articles:
            db.insert_articles(symbol, articles)
            try:
                vector_store.upsert_article_docs(symbol, articles)
            except Exception as e:  # noqa: BLE001 - vector store is optional enrichment
                self.logger.info("Article embedding skipped (%s).", e)
        else:
            self.logger.warning("No news articles found for %s (%s).", symbol, company_name)

        self.log_decision(run_id, symbol, {"articles_found": len(articles)})
        return articles
