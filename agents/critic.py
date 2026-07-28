from __future__ import annotations

from agents.base import BaseAgent
from llm.llm_client import pretty
from llm.schemas import CRITIC_REVIEW_TOOL

SYSTEM_PROMPT = """You are a critic reviewing another agent's structured \
financial decision. Identify any internal inconsistencies, unsupported \
claims, or signs the agent may have relied on information not present in \
its input (hallucination risk). Rate overall severity 1 (fine) to 10 \
(seriously flawed, should not be trusted as-is)."""

USER_TEMPLATE = """Agent under review: {agent_name}
Decision to review:
{decision_json}

Original inputs available to that agent:
{inputs_json}
"""


class CriticAgent(BaseAgent):
    name = "critic"

    def review(self, agent_name: str, decision: dict, original_inputs: dict, run_id: str, symbol: str) -> dict:
        user_prompt = USER_TEMPLATE.format(
            agent_name=agent_name,
            decision_json=pretty(decision),
            inputs_json=pretty(original_inputs),
        )
        review = self.llm.structured_call(SYSTEM_PROMPT, user_prompt, CRITIC_REVIEW_TOOL)
        self.log_decision(run_id, symbol, {"reviewed_agent": agent_name, **review})
        return review
