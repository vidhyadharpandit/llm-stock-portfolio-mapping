"""
Thin wrapper around the OpenAI Python SDK.

Every agent decision in this system goes through `structured_call`, which
forces the model to answer via a single function/tool call matching a
schema in llm/schemas.py. Each schema is defined in a provider-neutral
shape ({"name", "description", "input_schema"}) - this module translates
that into OpenAI's function-calling format internally, so llm/schemas.py
itself never needed to change when the system was switched from Anthropic
to OpenAI.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from openai import OpenAI

from config import CONFIG

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or CONFIG.openai_api_key
        self.model = model or CONFIG.openai_model
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to your .env file "
                "(see .env.example) before running any agent."
            )
        self._client = OpenAI(api_key=self.api_key)

    def _to_openai_tool(self, tool: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool["input_schema"],
            },
        }

    def structured_call(
        self,
        system_prompt: str,
        user_prompt: str,
        tool: dict[str, Any],
        max_tokens: int = 1500,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        """Force the model to respond via exactly one call to `tool`, and
        return the parsed arguments dict from that tool call."""
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tools=[self._to_openai_tool(tool)],
            tool_choice={"type": "function", "function": {"name": tool["name"]}},
        )
        message = response.choices[0].message
        if message.tool_calls:
            for call in message.tool_calls:
                if call.function.name == tool["name"]:
                    return json.loads(call.function.arguments)
        raise RuntimeError(
            f"OpenAI did not return the expected tool call '{tool['name']}'. "
            f"Raw response: {message}"
        )

    def text_call(self, system_prompt: str, user_prompt: str, max_tokens: int = 2000,
                  temperature: float = 0.4) -> str:
        """Plain free-text call, used where we want prose rather than a
        rigid JSON shape."""
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""


def pretty(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str)
