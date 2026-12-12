"""Phase 0 (knowledge-graph plan): model routing, thinking switch, cooldowns, search fallback."""
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import openai
import pytest

from core.interfaces import Message
from llm.providers.base import BaseProvider, ProviderError
from llm.providers.ollama import OllamaProvider
from llm.router import LLMRouter


class _Recorder:
    """A provider double that accepts think= and records every call."""

    def __init__(self, name, priority, fail=False):
        self.name, self.priority, self.fail = name, priority, fail
        self.calls = []

    def is_available(self):
        return True

    def complete(self, messages, tools=None, temperature=0.7, max_tokens=2048, think=None):
        self.calls.append({"think": think})
        if self.fail:
            raise ProviderError(f"{self.name} down")
        return {"provider": self.name, "content": "ok", "usage": {}}


class _Plain:
    """An older provider double without the think parameter."""

    def __init__(self, name, priority):
        self.name, self.priority, self.calls = name, priority, 0

    def is_available(self):
        return True

    def complete(self, messages, tools=None, temperature=0.7, max_tokens=2048):
        self.calls += 1
        return {"provider": self.name, "content": "ok", "usage": {}}


MSG = [Message(role="user", content="hi")]


def test_background_calls_use_utility_ladder_with_thinking_off():
    ollama, groq, nvidia = _Recorder("ollama", 5), _Recorder("groq", 10), _Recorder("nvidia", 30)
    router = LLMRouter(providers={"ollama": ollama, "groq": groq, "nvidia": nvidia})
    res = router.complete(MSG)                       # no policy = background call
    assert res["provider"] == "groq"                 # fast hosted model first, not the local one
    assert groq.calls == [{"think": False}]
    assert ollama.calls == []


def test_background_ladder_falls_back_to_local_model_without_thinking():
    ollama, groq = _Recorder("ollama", 5), _Recorder("groq", 10, fail=True)
    router = LLMRouter(providers={"ollama": ollama, "groq": groq})
    res = router.complete(MSG)
    assert res["provider"] == "ollama"
    assert ollama.calls == [{"think": False}]


def test_agent_policy_keeps_model_default_thinking():
    ollama = _Recorder("ollama", 5)
    router = LLMRouter(providers={"ollama": ollama})
    router.complete(MSG, policy=["ollama"])
    assert ollama.calls == [{"think": None}]


def test_providers_without_think_parameter_still_work():
    plain = _Plain("groq", 10)
    router = LLMRouter(providers={"groq": plain})
    assert router.complete(MSG)["content"] == "ok"
    assert plain.calls == 1


def test_ollama_switches_thinking_off_only_for_thinking_models():
    p = OllamaProvider(models=["qwen3:8b", "llama3.2:3b"])
    assert p.request_extras("qwen3:8b", False) == {"reasoning_effort": "none"}
    assert p.request_extras("qwen3:8b", None) == {}
    assert p.request_extras("llama3.2:3b", False) == {}


def _provider(models):
    p = BaseProvider.__new__(BaseProvider)
    p.name, p.models, p.api_key_env, p.api_key = "fake", list(models), "X", "k"
    p._failed_models, p._retry_at, p._completion_timeout = set(), {}, 5
    p.last_rate_limits = {}
    p.client = MagicMock()
    del p.client.chat.completions.with_raw_response
    return p


def _response(text="fine"):
    msg = SimpleNamespace(content=text, role="assistant", tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)


def test_timeout_only_cools_a_model_down(monkeypatch):
    import llm.providers.base as base
    monkeypatch.setattr(base, "TRANSIENT_COOLDOWN_SEC", 0.2)
    p = _provider(["slow", "backup"])
    p.client.chat.completions.create.side_effect = [openai.APITimeoutError(request=MagicMock()), _response()]
    assert p.complete(MSG)["model"] == "backup"
    assert "slow" in p._failed_models                   # skipped for now...
    time.sleep(0.25)
    p.client.chat.completions.create.side_effect = None
    p.client.chat.completions.create.return_value = _response("back")
    assert p.complete(MSG)["model"] == "slow"           # ...and back after the cooldown


def test_removed_model_stays_skipped_for_the_session():
    p = _provider(["gone", "backup"])
    err = RuntimeError("Error code: 404 - model is no longer available")
    p.client.chat.completions.create.side_effect = [err, _response()]
    p.complete(MSG)
    assert "gone" in p._failed_models and "gone" not in p._retry_at


def test_api_error_is_not_sent_twice():
    p = _provider(["m"])
    p.client = MagicMock()
    p.client.chat.completions.with_raw_response.create.side_effect = openai.APITimeoutError(request=MagicMock())
    with pytest.raises(ProviderError):
        p.complete(MSG)
    assert p.client.chat.completions.create.call_count == 0


def _chunk(content=None, reasoning=None):
    delta = SimpleNamespace(content=content, tool_calls=None, reasoning=reasoning)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


def test_stream_separates_thinking_from_answer():
    p = _provider(["qwen3:8b"])
    p.client.chat.completions.create.return_value = iter([
        _chunk(reasoning="The user asks "), _chunk(reasoning="about Colombo."),
        _chunk(content="<think>inline thought</think>"), _chunk(content="Colombo is "), _chunk(content="a city."),
    ])
    answer, thought = [], []
    res = p.stream(MSG, on_delta=answer.append, on_reasoning=thought.append)
    assert "".join(answer) == "Colombo is a city." == res["content"]
    assert "".join(thought) == "The user asks about Colombo.inline thought"


def test_search_falls_back_to_wikipedia(monkeypatch):
    import tools.web_tools as wt

    def boom(*a, **k):
        raise RuntimeError("search engine down")

    monkeypatch.setattr(wt, "_ddg_api", boom)
    monkeypatch.setattr(wt, "_ddg_html", lambda q, n: [])

    class R:
        status_code = 200

        @staticmethod
        def json():
            return {"query": {"search": [{"title": "Sri Lanka", "snippet": "island <b>country</b>"}]}}

    monkeypatch.setattr(wt.requests, "get", lambda *a, **k: R())
    res = wt.search_results("sri lanka", 3)
    assert res == [{"title": "Sri Lanka - Wikipedia", "url": "https://en.wikipedia.org/wiki/Sri_Lanka",
                    "snippet": "island country"}]
