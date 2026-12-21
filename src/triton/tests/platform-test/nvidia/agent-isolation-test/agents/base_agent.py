"""
base_agent.py — Base class for all pipeline agents.

隔离机制核心：
每次实例化 BaseAgent 都创建一个全新的 Anthropic client 会话。
每次 run() / run_json() 调用都是**无状态的单轮对话**，
不携带任何来自其他 Agent 或先前调用的上下文。

这是三 Agent 隔离设计的底层保障——Agent 之间只通过
结构化 JSON 产物通信，而非共享对话历史。
"""

import json
import os

import anthropic


class BaseAgent:
    """
    Stateless single-turn LLM agent.

    Each call to run() or run_json() sends a brand-new conversation
    to the API with no memory of previous calls or other agents.
    """

    MODEL = "claude-sonnet-4-6"

    def __init__(self, system_prompt: str):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY not set. "
                "LLM mode requires the API key. "
                "Use --mode static for keyless operation."
            )
        # New client per agent instance — no shared state
        self._client = anthropic.Anthropic(api_key=api_key)
        self._system = system_prompt

    def run(self, user_message: str, max_tokens: int = 8192) -> str:
        """Single-turn call. Returns raw text."""
        resp = self._client.messages.create(
            model=self.MODEL,
            max_tokens=max_tokens,
            system=self._system,
            messages=[{"role": "user", "content": user_message}],
        )
        return resp.content[0].text

    def run_json(self, user_message: str, max_tokens: int = 8192) -> dict:
        """
        Single-turn call with JSON prefill.

        Uses assistant-turn prefill ({ ) to strongly bias the model
        toward valid JSON output, then parses and returns the dict.
        """
        resp = self._client.messages.create(
            model=self.MODEL,
            max_tokens=max_tokens,
            system=self._system,
            messages=[
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": "{"},
            ],
        )
        raw = "{" + resp.content[0].text
        return json.loads(raw)
