"""
Local, no-server vector store for the semantic retrieval stage of the
Company List Agent (and, optionally, news article similarity).

Uses chromadb in persistent local-file mode (no external service to run)
with sentence-transformers' all-MiniLM-L6-v2 for embeddings - free, runs
on CPU, no API key required. This matches the thesis doc's suggestion of
"an open model like all-MiniLM" rather than paying for embeddings
separately when Anthropic's API (used for all reasoning) doesn't offer
an embeddings endpoint.

First call downloads the ~80MB MiniLM model from the internet; after
that it's cached locally and works offline.
"""
from __future__ import annotations

import logging

from config import CONFIG

logger = logging.getLogger(__name__)

_client = None
_embed_fn = None


def _get_client():
    global _client, _embed_fn
    if _client is not None:
        return _client, _embed_fn

    import chromadb
    from chromadb.utils import embedding_functions

    _embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    _client = chromadb.PersistentClient(path=str(CONFIG.data_dir / "vector_store"))
    return _client, _embed_fn


def _collection(name: str):
    client, embed_fn = _get_client()
    return client.get_or_create_collection(name=name, embedding_function=embed_fn)


def upsert_company_docs(companies: list[dict]) -> None:
    """companies: list of {symbol, company_name, sector, industry, description}"""
    if not companies:
        return
    col = _collection("company_docs")
    col.upsert(
        ids=[c["symbol"] for c in companies],
        documents=[
            f"{c.get('company_name','')} | sector: {c.get('sector','')} | "
            f"industry: {c.get('industry','')} | {c.get('description','')}"
            for c in companies
        ],
        metadatas=[{"symbol": c["symbol"]} for c in companies],
    )


def query_companies_by_theme(theme_query_text: str, n_results: int = 15) -> list[str]:
    """Returns symbols ranked by semantic similarity to the theme description."""
    col = _collection("company_docs")
    if col.count() == 0:
        return []
    n_results = min(n_results, col.count())
    result = col.query(query_texts=[theme_query_text], n_results=n_results)
    return [m["symbol"] for m in result.get("metadatas", [[]])[0]]


def upsert_article_docs(symbol: str, articles: list[dict]) -> None:
    if not articles:
        return
    col = _collection("news_docs")
    col.upsert(
        ids=[a["article_id"] for a in articles],
        documents=[f"{a.get('title','')} - {a.get('summary','')}" for a in articles],
        metadatas=[{"symbol": symbol, "article_id": a["article_id"]} for a in articles],
    )
