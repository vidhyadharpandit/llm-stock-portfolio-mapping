"""
Lightweight persistence layer using SQLite (stdlib - no server to run).

Four logical tables, matching the four storage layers described in the
thesis methodology:
  - prices          : time-series OHLCV (the "time-series store")
  - articles        : raw + enriched news/filings text (the "document store")
  - companies       : company metadata resolved by the Company List Agent
  - decisions       : append-only log of every agent decision (the
                      "decision registry"), so the full reasoning trail
                      for a pipeline run is always reconstructable.

Swap-out note: if you outgrow SQLite (concurrent writers, larger
history), the schema below maps directly onto TimescaleDB/Postgres -
only the connection layer would need to change.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

from config import CONFIG

DB_PATH = CONFIG.data_dir / "pipeline.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (
    symbol TEXT PRIMARY KEY,
    company_name TEXT,
    exchange TEXT,
    sector TEXT,
    industry TEXT,
    market_cap_bucket TEXT,
    raw_json TEXT,
    updated_at REAL
);

CREATE TABLE IF NOT EXISTS prices (
    symbol TEXT,
    date TEXT,
    open REAL, high REAL, low REAL, close REAL, adj_close REAL, volume REAL,
    source TEXT,
    retrieved_at REAL,
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS articles (
    article_id TEXT PRIMARY KEY,
    symbol TEXT,
    title TEXT,
    summary TEXT,
    url TEXT,
    source TEXT,
    published_at TEXT,
    raw_json TEXT,
    retrieved_at REAL
);

CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    symbol TEXT,
    agent TEXT,
    decision_json TEXT,
    created_at REAL
);
"""


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(SCHEMA)
    return conn


def upsert_company(company: dict[str, Any]) -> None:
    conn = get_conn()
    with conn:
        conn.execute(
            """INSERT INTO companies (symbol, company_name, exchange, sector, industry,
                                       market_cap_bucket, raw_json, updated_at)
               VALUES (:symbol, :company_name, :exchange, :sector, :industry,
                       :market_cap_bucket, :raw_json, :updated_at)
               ON CONFLICT(symbol) DO UPDATE SET
                   company_name=excluded.company_name, exchange=excluded.exchange,
                   sector=excluded.sector, industry=excluded.industry,
                   market_cap_bucket=excluded.market_cap_bucket,
                   raw_json=excluded.raw_json, updated_at=excluded.updated_at""",
            {
                "symbol": company.get("symbol"),
                "company_name": company.get("company_name"),
                "exchange": company.get("exchange", "NSE"),
                "sector": company.get("sector"),
                "industry": company.get("industry"),
                "market_cap_bucket": company.get("market_cap_bucket"),
                "raw_json": json.dumps(company, default=str),
                "updated_at": time.time(),
            },
        )
    conn.close()


def insert_prices(symbol: str, rows: Iterable[dict[str, Any]], source: str) -> int:
    conn = get_conn()
    count = 0
    with conn:
        for r in rows:
            conn.execute(
                """INSERT OR REPLACE INTO prices
                   (symbol, date, open, high, low, close, adj_close, volume, source, retrieved_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (symbol, r["date"], r.get("open"), r.get("high"), r.get("low"),
                 r.get("close"), r.get("adj_close"), r.get("volume"), source, time.time()),
            )
            count += 1
    conn.close()
    return count


def insert_articles(symbol: str, articles: Iterable[dict[str, Any]]) -> int:
    conn = get_conn()
    count = 0
    with conn:
        for a in articles:
            conn.execute(
                """INSERT OR IGNORE INTO articles
                   (article_id, symbol, title, summary, url, source, published_at, raw_json, retrieved_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (a["article_id"], symbol, a.get("title"), a.get("summary"), a.get("url"),
                 a.get("source"), a.get("published_at"), json.dumps(a, default=str), time.time()),
            )
            count += 1
    conn.close()
    return count


def log_decision(run_id: str, symbol: str, agent: str, decision: dict[str, Any]) -> None:
    conn = get_conn()
    with conn:
        conn.execute(
            "INSERT INTO decisions (run_id, symbol, agent, decision_json, created_at) VALUES (?,?,?,?,?)",
            (run_id, symbol, agent, json.dumps(decision, default=str), time.time()),
        )
    conn.close()


def get_decisions_for_run(run_id: str) -> list[dict[str, Any]]:
    conn = get_conn()
    cur = conn.execute(
        "SELECT symbol, agent, decision_json, created_at FROM decisions WHERE run_id=? ORDER BY id",
        (run_id,),
    )
    out = [
        {"symbol": r[0], "agent": r[1], "decision": json.loads(r[2]), "created_at": r[3]}
        for r in cur.fetchall()
    ]
    conn.close()
    return out
