"""Groq provider implementation with rate limit monitoring."""

from typing import Any, Dict, List, Optional
from llm.providers.base import BaseProvider


class GroqProvider(BaseProvider):

    def __init__(
        self,
        name: str = "Groq",
        base_url: str = "https://api.groq.com/openai/v1",
        api_key_env: str = "GROQ_API_KEY",
        models: List[str] = None,
        priority: int = 20,
        timeout: Optional[float] = None,
    ):
        if models is None:
            models = [
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "qwen/qwen3.8-27b",
                "llama-3.3-70b-versatile",
                "llama-3.1-8b-instant",
            ]
        super().__init__(
            name=name, base_url=base_url, api_key_env=api_key_env, models=models, priority=priority,
            timeout=timeout,
        )

    def request_extras(self, model: str, think: Optional[bool]) -> Dict[str, Any]:
        """Background calls (think=False) ask Groq's reasoning models to think as little as
        they can: gpt-oss supports low/medium/high, Qwen3 supports "none"."""
        if think is not False:
            return {}
        m = model.lower()
        if "gpt-oss" in m:
            return {"reasoning_effort": "low"}
        if "qwen3" in m:
            return {"reasoning_effort": "none"}
        return {}
