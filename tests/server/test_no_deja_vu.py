"""No deja vu: after 'forget everything', nothing of the old memory comes back.

A real Peter is bootstrapped for a user and given memories in every place a user's memory
lives (knowledge graph + vectors, conversation episodes, curiosity, skills, the learning
ledger, chat history, insights, the event log, snapshots, pending second-chance research).
After the reset:
  * the fresh Peter finds nothing - recall, chat context, questions, insights, replay
  * work still running on the OLD Peter (a research thread, the end of a turn, curiosity)
    cannot write the forgotten topics back
  * a restart (new process) still finds nothing
"""
import json
import time

import pytest

pytest.importorskip("fastapi")


@pytest.fixture()
def user(monkeypatch, tmp_path):
    monkeypatch.setenv("PETER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("EVOLUTION_MODE", "off")
    monkeypatch.setenv("PROACTIVITY_MODE", "off")
    import server.chat_store as cs
    monkeypatch.setattr(cs, "_stores", {})
    from core.user_context import web_context
    from server.peter_pool import pool
    ctx = web_context("u_dejavu", "udeshi")
    yield ctx
    pool.evict(ctx.user_id)


def _fill_every_store(ctx):
    from engine.proactivity import InsightStore, insights_db_path
    from memory.snapshot import snapshot_manager_for
    from server.chat_store import store_for
    from server.peter_pool import pool
    peter = pool.get_or_create(ctx)[0]
    cog = peter.cognition
    k = cog.knowledge
    node, _ = k.ensure_node("Sri Lanka")
    k.add_record(node, "Sri Lanka is known for Ceylon tea and the rock fortress of Sigiriya.")
    cog.connect()
    peter.vector.store("peter", "User asked: what is Sri Lanka known for? / Peter replied: Sir Anton, tea.",
                       kind="episode")
    cog.curiosity.add("What is the history of Sigiriya in Sri Lanka?", node["id"], 0.5)
    peter.graph.upsert_node("skill_tea", kind="skill", label="explain Sri Lanka tea")
    store_for(ctx).add_turn("what is sri lanka known for?", "Sri Lanka is known for tea.", turn_id="t1")
    ins = InsightStore(insights_db_path(ctx))
    with ins._conn() as c:
        cols = [r[1] for r in c.execute("PRAGMA table_info(insights)")]
    vals = {c: ("Sri Lanka tea insight" if c in ("title", "body", "text") else 0) for c in cols if c != "id"}
    with ins._conn() as c:
        c.execute(f"INSERT INTO insights ({', '.join(vals)}) VALUES ({', '.join('?' * len(vals))})", list(vals.values()))
    events = ctx.graph_db_path.parent / "events.jsonl"
    events.write_text(json.dumps({"type": "node_spawned", "label": "Sri Lanka"}) + "\n")
    snapshot_manager_for(peter.vector, peter.graph).take_snapshot()
    with cog._lock:
        cog._failed_gaps["what is sri lanka known for?"] = [("Sri Lanka", "", 0.0)]
    return peter


def _everything_about(ctx, peter, needle="sri lanka"):
    """Every place a trace of the old memory could be."""
    from engine.proactivity import insights_db_path
    from server.chat_store import store_for
    found = []
    g, v = peter.graph, peter.vector
    for n in g.all_nodes():
        if needle in (n.get("label") or "").lower():
            found.append(("node", n["label"]))
    with g._get_connection() as c:
        for (q,) in c.execute("SELECT question FROM curiosity_queue"):
            if needle in q.lower():
                found.append(("curiosity", q))
        for (key,) in c.execute("SELECT key FROM graph_meta"):
            if needle.replace(" ", "_") in key.lower() or needle in key.lower():
                found.append(("meta", key))
    for ns in v.list_namespaces():
        for r in v.get_all_records(ns):
            if needle in (r.get("document") or "").lower():
                found.append(("record", ns))
    result, _ = peter.cognition.recall("what is sri lanka known for?", touch=False)
    if result.hits:
        found.append(("recall", len(result.hits)))
    if any(needle in t.lower() for _, t in store_for(ctx).recent_turns(6)):
        found.append(("chat context", 1))
    import sqlite3
    db = insights_db_path(ctx)
    if db.exists():
        with sqlite3.connect(str(db)) as c:
            if c.execute("SELECT COUNT(*) FROM insights").fetchone()[0]:
                found.append(("insights", 1))
    folder = ctx.graph_db_path.parent
    if (folder / "events.jsonl").exists():
        for line in (folder / "events.jsonl").read_text().splitlines():
            ev = json.loads(line)
            # this check's own recall logs the question it asked; anything else is old memory
            if needle in line.lower() and ev.get("type") not in ("traverse", "recall", "gap_detected",
                                                                     "turn_start"):
                found.append(("event log", ev.get("type")))
    if (folder / "snapshots").exists() and any((folder / "snapshots").iterdir()):
        found.append(("snapshots", 1))
    if peter.cognition._failed_gaps:
        found.append(("pending research", 1))
    return found


def test_forget_everything_leaves_no_trace(user):
    from server.memory_reset import reset_everything
    from server.peter_pool import pool
    old = _fill_every_store(user)
    assert len(_everything_about(user, old)) >= 8               # the fixture really filled them
    out = reset_everything(user)
    assert out["topics"] >= 1 and out["chat_messages"] == 2 and out["snapshots"] == 1
    fresh = pool.get_or_create(user)[0]
    assert fresh is not old
    assert _everything_about(user, fresh) == []
    assert fresh.conversation_provider() == []


def test_work_still_running_on_the_old_peter_cannot_bring_it_back(user):
    from memory.knowledge import MemoryRetired
    from server.memory_reset import reset_everything
    from server.peter_pool import pool
    old = _fill_every_store(user)
    reset_everything(user)
    # a research thread, the end of a turn and curiosity, all still holding the old Peter
    with pytest.raises(MemoryRetired):
        old.cognition.knowledge.ensure_node("Sri Lanka")
    old.cognition.learn_from_research("what is sri lanka known for?",
                                      "Sri Lanka is known for tea. https://en.wikipedia.org/wiki/Sri_Lanka",
                                      background=False)
    assert old.vector.store("peter", "User asked: about Sri Lanka again") == ""
    assert old.cognition.curiosity.add("Why is Sri Lanka tea famous?", None, 0.5) == {}
    old.graph.upsert_node("ent_sri_lanka", kind="entity", label="Sri Lanka")
    old.cognition.retry_failed_gaps("what is sri lanka known for?", "See https://en.wikipedia.org/wiki/Sri_Lanka")
    fresh = pool.get_or_create(user)[0]
    assert _everything_about(user, fresh) == []


def test_after_a_restart_it_is_still_gone(user, monkeypatch):
    import server.chat_store as cs
    from server.memory_reset import reset_everything
    from server.peter_pool import pool
    _fill_every_store(user)
    reset_everything(user)
    pool.evict(user.user_id)
    monkeypatch.setattr(cs, "_stores", {})                       # a new process
    time.sleep(0.2)
    fresh = pool.get_or_create(user)[0]
    assert _everything_about(user, fresh) == []


def test_a_new_account_never_sees_another_users_memory(user):
    from core.user_context import web_context
    from server.peter_pool import pool
    _fill_every_store(user)
    other = web_context("u_someone_else", "Lecturer")
    try:
        peter = pool.get_or_create(other)[0]
        assert _everything_about(other, peter) == []
    finally:
        pool.evict(other.user_id)
