"""QA fixes for the server routes: fan-out (Q-05), chat turn ids (Q-11), digest (Q-09),
event log (Q-26), insights validation and isolation (Q-29, Q-23), config, reaper (Q-33)."""
import json
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture()
def app_client(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    import server.ws as ws
    monkeypatch.setattr(ws, "_subscribers", {})
    from engine.proactivity import reset_registry
    reset_registry()
    from server.app import create_app
    from server.auth import create_access_token
    c = TestClient(create_app())
    hdr = lambda uid: {"Authorization": f"Bearer {create_access_token(uid, uid.title())}"}   # noqa: E731
    tok = lambda uid: create_access_token(uid, uid.title())                                  # noqa: E731
    yield c, hdr, tok
    reset_registry()


# ── Q-05: every tab gets every event ─────────────────────────────── #

def test_two_mind_sockets_both_receive_all_events(app_client):
    c, _hdr, tok = app_client
    import server.ws as ws
    from core.events import emit
    with c.websocket_connect(f"/ws/mind?token={tok('fan')}") as a, c.websocket_connect(f"/ws/mind?token={tok('fan')}") as b:
        for _ in range(50):
            if ws.subscriber_count("fan") == 2:
                break
            time.sleep(0.02)
        for i in range(5):
            emit("answer_delta", user_id="fan", turn_id="t", text=f"s{i}")
        got_a = [json.loads(a.receive_text())["text"] for _ in range(5)]
        got_b = [json.loads(b.receive_text())["text"] for _ in range(5)]
        assert got_a == got_b == [f"s{i}" for i in range(5)]
    with c.websocket_connect(f"/ws/mind?token={tok('fan')}") as a:
        with c.websocket_connect(f"/ws/mind?token={tok('fan')}"):
            pass                                   # one tab closes...
        for _ in range(50):
            if ws.subscriber_count("fan") == 1:
                break
            time.sleep(0.02)
        emit("answer_delta", user_id="fan", turn_id="t", text="after")
        assert json.loads(a.receive_text())["text"] == "after"   # ...the other still receives
    for _ in range(50):
        if ws.subscriber_count("fan") == 0:
            break
        time.sleep(0.02)
    assert ws.subscriber_count("fan") == 0


def test_no_socket_means_no_backlog():
    import server.ws as ws
    ws.push_event("nobody_here", {"type": "x"})
    assert ws.subscriber_count("nobody_here") == 0 and "nobody_here" not in ws._subscribers


# ── Q-11 / Q-26: chat route ──────────────────────────────────────── #

class _FakePeter:
    """Streams one sentence; the async path does not set last_turn_id (as before the fix)."""
    def __init__(self):
        self.last_turn_id = None
        self.n = 0

    def run(self, user_input, on_sentence=None, **kw):
        from core.events import emit
        self.n += 1
        if user_input.startswith("plan"):
            return "Queued a plan."             # a path that sets no turn id
        tid = f"turn-{self.n}"
        self.last_turn_id = tid
        emit("turn_start", user_id=self._uid, turn_id=tid, agent="peter")
        if on_sentence:
            on_sentence("Hello there friend.\n", tid)
        emit("turn_end", user_id=self._uid, turn_id=tid, agent="peter")
        return "Hello there friend."


@pytest.fixture()
def fake_peter(monkeypatch):
    peter = _FakePeter()
    peter._uid = "chatter"
    learning = SimpleNamespace(on_turn=lambda *a: None)
    from server.routes import chat_routes
    monkeypatch.setattr(chat_routes.pool, "get_or_create", lambda user: (peter, None, None, learning))
    return peter


def test_chat_turn_id_is_never_the_previous_turns(app_client, fake_peter):
    c, hdr, _tok = app_client
    r1 = c.post("/api/chat", json={"message": "hi"}, headers=hdr("chatter")).json()
    assert r1["turn_id"] == "turn-1"
    r2 = c.post("/api/chat", json={"message": "plan a trip"}, headers=hdr("chatter")).json()
    assert r2["turn_id"] is None


def test_answer_delta_streams_live_but_is_not_logged(app_client, fake_peter):
    c, hdr, tok = app_client
    import server.ws as ws
    with c.websocket_connect(f"/ws/mind?token={tok('chatter')}") as sock:
        for _ in range(50):
            if ws.subscriber_count("chatter"):
                break
            time.sleep(0.02)
        r = c.post("/api/chat", json={"message": "hi"}, headers=hdr("chatter")).json()
        seen = []
        while "answer_delta" not in seen:
            seen.append(json.loads(sock.receive_text())["type"])
    from core.paths import data_path
    log = data_path("users", "chatter", "events.jsonl").read_text().splitlines()
    types = [json.loads(line)["type"] for line in log]
    assert "answer_delta" not in types and "turn_start" in types
    turn = c.get(f"/api/mind/turn/{r['turn_id']}", headers=hdr("chatter")).json()
    assert [e["type"] for e in turn["events"]] == ["turn_start", "turn_end"]
    # Q-13: the delta keeps its newline (layout survives streaming)
    assert r["response"] == "Hello there friend."


def test_turn_events_read_backwards_and_are_per_user(app_client):
    c, hdr, _tok = app_client
    from core.events import emit
    for i in range(3000):
        emit("node_touched", user_id="reader", turn_id=f"old{i % 7}", node_id="n")
    emit("turn_start", user_id="reader", turn_id="T", agent="peter")
    emit("traverse", user_id="reader", turn_id="T", path=["a"])
    emit("turn_end", user_id="reader", turn_id="T", agent="peter")
    got = c.get("/api/mind/turn/T", headers=hdr("reader")).json()["events"]
    assert [e["type"] for e in got] == ["turn_start", "traverse", "turn_end"]
    assert c.get("/api/mind/turn/T", headers=hdr("someone_else")).json()["events"] == []


def test_replay_types_filter_before_the_cut(app_client):
    c, hdr, _tok = app_client
    from core.events import emit
    emit("node_spawned", user_id="tl", node_id="n1")
    for _ in range(50):
        emit("llm_call", user_id="tl", step=1)
    body = c.get("/api/mind/replay?last_n=10&types=node_spawned,edge_drawn", headers=hdr("tl")).json()
    assert [e["type"] for e in body["events"]] == ["node_spawned"]
    assert len(c.get("/api/mind/replay?last_n=10", headers=hdr("tl")).json()["events"]) == 10


def test_event_log_rotates(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    import core.events as ev
    monkeypatch.setattr(ev, "MAX_LOG_BYTES", 2000)
    for i in range(100):
        ev.emit("llm_call", user_id="rot", step=i)
    from core.paths import data_path
    d = data_path("users", "rot")
    assert (d / "events.1.jsonl").exists() and (d / "events.jsonl").stat().st_size <= 2000 + 400


# ── Q-09: the digest is pull-based ───────────────────────────────── #

def test_digest_is_kept_until_taken_once(app_client, monkeypatch):
    c, hdr, _tok = app_client
    monkeypatch.setenv("PROACTIVITY_MODE", "on")
    from core.user_context import web_context
    from engine.proactivity import engine_for, Insight, AWAY_FOR_DIGEST_S
    eng = engine_for(web_context("away"))
    now = time.time()
    eng.store.put("last_active", now - AWAY_FOR_DIGEST_S - 3600)
    eng.store.add(Insight(kind="research_done", severity="useful", title="Found it", body="b", dedupe_key="d1",
                          created_at=now - 60))
    sent = []
    eng._emit = lambda t, **kw: sent.append(t)
    assert eng.mark_active() is not None and sent == ["digest"]
    d = c.get("/api/insights/digest", headers=hdr("away")).json()["digest"]
    assert d["count"] == 1 and d["titles"] == ["Found it"]
    assert c.get("/api/insights/digest", headers=hdr("away")).json()["digest"] is None
    assert c.get("/api/insights/digest", headers=hdr("other")).json()["digest"] is None


# ── Q-29 / Q-23: insights routes ─────────────────────────────────── #

@pytest.mark.parametrize("patch", [
    {"quiet_start": "25:99"}, {"quiet_end": "7:00"}, {"interrupt_gap_min": -5}, {"interrupt_gap_min": 99999},
    {"kinds": {"evil": True}}, {"kinds": {"task": True}}, {"tz": "Mars/Olympus"},
])
def test_invalid_settings_are_rejected_and_nothing_changes(app_client, patch):
    c, hdr, _tok = app_client
    before = c.get("/api/insights/settings", headers=hdr("val")).json()
    r = c.put("/api/insights/settings", json=patch, headers=hdr("val"))
    assert r.status_code == 422
    assert c.get("/api/insights/settings", headers=hdr("val")).json() == before


def test_valid_settings_round_trip_with_timezone(app_client):
    c, hdr, _tok = app_client
    r = c.put("/api/insights/settings", json={"quiet_start": "23:30", "interrupt_gap_min": 0, "tz": "Asia/Colombo"},
              headers=hdr("val2"))
    assert r.status_code == 200 and r.json()["tz"] == "Asia/Colombo" and r.json()["interrupt_gap_min"] == 0
    assert "task" not in c.get("/api/insights/settings", headers=hdr("val2")).json()["kind_names"]


def test_insight_routes_are_per_user(app_client):
    c, hdr, _tok = app_client
    from core.user_context import web_context
    from engine.proactivity import engine_for, Insight
    ins = engine_for(web_context("owner")).store.add(Insight(kind="curiosity", severity="info", title="Mine", body="b"))
    assert [i["id"] for i in c.get("/api/insights", headers=hdr("owner")).json()["insights"]] == [ins.id]
    assert c.get("/api/insights", headers=hdr("intruder")).json()["insights"] == []
    assert c.post(f"/api/insights/{ins.id}/read", headers=hdr("intruder")).status_code == 404
    assert c.post(f"/api/insights/{ins.id}/feedback", json={"useful": False}, headers=hdr("intruder")).status_code == 404
    assert c.get("/api/insights").status_code == 401


def test_config_route_shape_and_auth(app_client, monkeypatch):
    c, hdr, _tok = app_client
    assert c.get("/api/config").status_code == 401
    monkeypatch.setenv("VOICE_MODE", "off")
    cfg = c.get("/api/config", headers=hdr("cfg")).json()
    assert cfg["voice_mode"] == "off" and cfg["voice"]["stt"] is False and cfg["display_name"] == "Cfg"


# ── Q-33: reaper ─────────────────────────────────────────────────── #

def test_reaper_shuts_down_evicted_and_prunes_bookkeeping():
    from server.peter_pool import PeterPool, _Entry
    import engine.proactivity as pro
    p = PeterPool.__new__(PeterPool)
    p._pool, p._lock, p._idle_timeout, p._turn_locks = {}, threading.Lock(), 10, {}
    stopped = []
    stop = SimpleNamespace(stop=lambda: stopped.append(1))
    p._pool["idle"] = _Entry(peter=None, tts=None, guardrails=None, eviction=stop, worker_pool=stop, router=None,
                             learning=None, last_used=0.0)
    p._pool["busy"] = _Entry(peter=None, tts=None, guardrails=None, eviction=stop, worker_pool=stop, router=None,
                             learning=None, last_used=100.0)
    p.turn_lock("idle"), p.turn_lock("busy"), p.turn_lock("gone")
    held = p.turn_lock("holding")
    held.acquire()
    pro._engines["idle"] = object()
    pro._engines["busy"] = object()
    assert p.reap_once(now=105.0) == ["idle"]
    assert stopped == [1, 1]
    assert set(p._turn_locks) == {"busy", "holding"}
    assert "idle" not in pro._engines and "busy" in pro._engines
    held.release()
    pro.reset_registry()


# ── Q-01: the frontend modules are tracked by git ────────────────── #

def test_web_lib_is_not_git_ignored():
    if not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    for f in ("web/src/lib/app.ts", "web/src/lib/config.ts"):
        r = subprocess.run(["git", "check-ignore", "-q", f], cwd=REPO)
        assert r.returncode == 1, f"{f} is ignored by .gitignore"
