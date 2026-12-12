"""Knowledge-graph plan, Phase 6: Peter uses the signed-in user's name; thinking is shown live.

  * the web Peter's prompt names the user, never 'Sir Anton'
  * a thinking model's reasoning streams as 'thinking' events (batched), then 'thinking_done'
    the moment the answer starts; it never reaches the answer, the stream or the event log
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

from agents.base import BaseAgent
from agents.peter import PeterAgent


def test_prompt_uses_the_signed_in_users_name():
    peter = PeterAgent.__new__(PeterAgent)
    peter.set_user_name("udeshi")
    assert "assistant for udeshi" in peter.system_prompt
    assert "Sir" not in peter.system_prompt and "Anton" not in peter.system_prompt
    peter.set_user_name("  ")
    assert "assistant for the user" in peter.system_prompt


def test_compiler_prompt_uses_the_name():
    from engine.task_compiler import COMPILER_SYSTEM_PROMPT
    text = COMPILER_SYSTEM_PROMPT.format(name="udeshi")
    assert "udeshi" in text and "Anton" not in text


class ThinkingRouter:
    def stream(self, messages, on_delta, policy=None, tools=None, on_reasoning=None, **kw):
        for piece in ["Okay, the user asks ", "for a one-sentence ", "definition of Colombo. " * 12]:
            on_reasoning(piece)
        on_delta("Colombo is the commercial capital of Sri Lanka. ")
        on_delta("It lies on the west coast.")
        return {"content": "Colombo is the commercial capital of Sri Lanka. It lies on the west coast.",
                "tool_calls": None, "usage": {}}


def _agent(monkeypatch):
    captured = []
    import agents.base as base
    monkeypatch.setattr(base, "emit", lambda t, **kw: captured.append({"type": t, **kw}))
    guard = MagicMock()
    guard.check_input.return_value = SimpleNamespace(allowed=True)
    guard.check_output.return_value = SimpleNamespace(allowed=True)
    agent = BaseAgent(agent_id="peter", name="Peter", system_prompt="sys", policy=["ollama"], tool_names=[],
                      max_steps=3, router=ThinkingRouter(), vector=MagicMock(), graph=MagicMock(),
                      guardrails=guard, tools=MagicMock())
    agent.record_turns = False
    return agent, captured


def test_thinking_streams_live_then_folds_before_the_answer(monkeypatch):
    agent, events = _agent(monkeypatch)
    sentences = []
    answer = agent.run("define Colombo in one sentence", on_sentence=lambda s, t: sentences.append(s))
    types = [e["type"] for e in events]
    thinking = [e for e in events if e["type"] == "thinking"]
    assert thinking and "".join(e["text"] for e in thinking).startswith("Okay, the user asks")
    assert all(e.get("persist") is False for e in thinking)              # never in the replay log
    done = types.index("thinking_done")
    assert types.index("thinking") < done
    assert "Okay" not in answer and "Okay" not in "".join(sentences)
    assert "".join(sentences).startswith("Colombo is the commercial capital")
    # batched: a long thought is a handful of events, not one per token
    assert len(thinking) <= 4


def test_routers_without_thinking_still_stream(monkeypatch):
    agent, events = _agent(monkeypatch)

    class Plain:
        def stream(self, messages, on_delta, policy=None, tools=None):
            on_delta("Hello there.")
            return {"content": "Hello there.", "tool_calls": None, "usage": {}}

    agent.router = Plain()
    assert agent.run("hi", on_sentence=lambda s, t: None) == "Hello there."
    assert not [e for e in events if e["type"] in ("thinking", "thinking_done")]
