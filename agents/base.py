from __future__ import annotations

import logging

from llm.llm_client import LLMClient
from storage import db


class BaseAgent:
    name: str = "base_agent"

    def __init__(self, llm_client: LLMClient | None = None):
        self.llm = llm_client or LLMClient()
        self.logger = logging.getLogger(self.name)

    def log_decision(self, run_id: str, symbol: str, decision: dict) -> None:
        db.log_decision(run_id=run_id, symbol=symbol, agent=self.name, decision=decision)
