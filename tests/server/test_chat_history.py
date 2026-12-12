"""Knowledge-graph plan, Phase 4: the conversation survives reloads, sign-ins and restarts.

  * every chat turn is saved per user (user message + Peter's reply with task/turn ids)
  * GET /api/chat/history returns it oldest first; DELETE starts a fresh conversation
  * users never see each other's history
  * Peter reads the last exchanges as short-term context, also after a restart
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from core.interfaces import Message  # noqa: E402


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PETER_DATA_DIR", str(tmp_path / "data"))
    import server.chat_store as cs
    monkeypatch.setattr(cs, "_stores", {})
    from server.app import create_app
    from server.auth import create_access_token

    class Peter:
        last_turn_id = None
        n = 0

        def run(self, user_input, on_sentence=None, **kw):
            self.n += 1
            self.last_turn_id = f"turn-{self.n}"
            return f"Answer to: {user_input}"

    peter = Peter()
    from server.routes import chat_routes
    monkeypatch.setattr(chat_routes.pool, "get_or_create",
                        lambda user: (peter, None, None, SimpleNamespace(on_turn=lambda *a: None)))
    c = TestClient(create_app())
    hdr = lambda uid: {"Authorization": f"Bearer {create_access_token(uid, uid.title())}"}   # noqa: E731
    return c, hdr


def test_turns_are_saved_and_come_back_in_order(client):
    c, hdr = client
    c.post("/api/chat", json={"message": "what is henna?"}, headers=hdr("alice"))
    c.post("/api/chat", json={"message": "and its history?"}, headers=hdr("alice"))
    msgs = c.get("/api/chat/history", headers=hdr("alice")).json()["messages"]
    assert [(m["role"], m["content"]) for m in msgs] == [
        ("user", "what is henna?"), ("peter", "Answer to: what is henna?"),
        ("user", "and its history?"), ("peter", "Answer to: and its history?")]
    assert msgs[1]["turn_id"] == "turn-1" and msgs[1]["task_id"]


def test_history_is_private_and_can_be_cleared(client):
    c, hdr = client
    c.post("/api/chat", json={"message": "secret"}, headers=hdr("alice"))
    assert c.get("/api/chat/history", headers=hdr("bob")).json()["messages"] == []
    assert c.delete("/api/chat/history", headers=hdr("alice")).json()["cleared"] == 2
    assert c.get("/api/chat/history", headers=hdr("alice")).json()["messages"] == []
    assert c.get("/api/chat/history").status_code in (401, 403)


def test_history_survives_a_restart(client, monkeypatch, tmp_path):
    c, hdr = client
    c.post("/api/chat", json={"message": "remember this"}, headers=hdr("alice"))
    import server.chat_store as cs
    monkeypatch.setattr(cs, "_stores", {})                 # a new process: nothing cached
    msgs = c.get("/api/chat/history", headers=hdr("alice")).json()["messages"]
    assert msgs[0]["content"] == "remember this"


def test_recent_turns_feed_short_term_context(tmp_path):
    from server.chat_store import ChatStore
    st = ChatStore(tmp_path / "chats.db")
    st.add_turn("what is henna?", "Henna is a plant dye.")
    st.add_turn("broken", "I couldn't answer.", error=True)
    st.add_turn("and its history?", "It has been used for 5000 years.")
    assert st.recent_turns(6) == [("user", "what is henna?"), ("assistant", "Henna is a plant dye."),
                                  ("user", "broken"), ("user", "and its history?"),
                                  ("assistant", "It has been used for 5000 years.")]
    assert st.recent_turns(1) == [("user", "and its history?"), ("assistant", "It has been used for 5000 years.")]


def test_agent_puts_the_conversation_before_the_new_message():
    from agents.base import BaseAgent
    from unittest.mock import MagicMock
    seen = {}

    class Router:
        def complete(self, messages, **kw):
            seen["messages"] = messages
            return {"content": "ok", "tool_calls": None, "usage": {}}

    guard = MagicMock()
    guard.check_input.return_value = SimpleNamespace(allowed=True)
    guard.check_output.return_value = SimpleNamespace(allowed=True)
    agent = BaseAgent(agent_id="peter", name="Peter", system_prompt="sys", router=Router(), vector=MagicMock(),
                      graph=MagicMock(), guardrails=guard, tools=MagicMock(), tool_names=[], policy=["x"], max_steps=3)
    agent.record_turns = False
    agent.conversation_provider = lambda: [("user", "what is henna?"), ("assistant", "A plant dye.")]
    agent.run("and its history?")
    roles = [(m.role, m.content) for m in seen["messages"][:4]]
    assert roles == [("system", "sys"), ("user", "what is henna?"), ("assistant", "A plant dye."),
                     ("user", "and its history?")]
