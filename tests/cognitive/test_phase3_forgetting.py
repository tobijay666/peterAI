"""Phase 3 - Peter forgets: on his own over time, and when asked."""
from __future__ import annotations

import time

import pytest

from memory.eviction import EvictionScheduler, retention
from memory.knowledge import KnowledgeStore
from tests.cognitive.conftest import DAY


def _evict(vector, graph, clock):
    return EvictionScheduler(vector, graph, clock=clock, half_life_days=30, importance_threshold=0.3,
                             min_idle_days=7).run_eviction()


def _ids(vector, ns="peter"):
    return {r["id"] for r in vector.get_all_records(ns)}


# ------------------------------------------------------------------ decay eviction

def test_ordinary_memories_fade_important_and_pinned_ones_stay(stores, clock):
    vector, graph = stores
    ordinary = vector.store("peter", "We talked about the weather in Kandy.")             # importance 0.5
    important = vector.store("peter", "Sir Anton's daughter is called Nila.", importance=0.9)
    pinned = vector.store("peter", "Sir Anton is allergic to peanuts.", importance=0.2, pinned=True)

    clock.advance(days=20)
    _evict(vector, graph, clock)
    assert _ids(vector) == {ordinary, important, pinned}                 # nothing goes too early

    clock.advance(days=15)                                               # 35 days unused
    _evict(vector, graph, clock)
    assert _ids(vector) == {important, pinned}                           # the old rule kept all three

    clock.advance(days=40)                                               # 75 days unused
    _evict(vector, graph, clock)
    assert _ids(vector) == {pinned}


def test_recently_used_memories_are_never_evicted(stores, clock):
    vector, graph = stores
    rid = vector.store("peter", "a low-value remark", importance=0.05)
    clock.advance(days=5)                                                # below the minimum idle time
    _evict(vector, graph, clock)
    assert rid in _ids(vector)


def test_use_extends_a_memorys_life():
    now = 100 * DAY
    once = {"importance": 0.5, "access_count": 1, "last_accessed": now - 35 * DAY}
    often = dict(once, access_count=12)
    assert retention(once, now, 30) < 0.3 < retention(often, now, 30)


def test_topic_collections_are_left_to_the_sleep_cycle(stores, clock):
    vector, graph = stores
    k = KnowledgeStore(vector, graph)
    node, _ = k.ensure_node("Henna")
    rid = k.add_record(node, "Henna dye comes from the Lawsonia plant.", importance=0.1)
    clock.advance(days=200)
    _evict(vector, graph, clock)
    assert rid in _ids(vector, node["collection"])


def test_settings_come_from_the_environment(monkeypatch, stores):
    vector, graph = stores
    monkeypatch.setenv("MEMORY_HALF_LIFE_DAYS", "12")
    monkeypatch.setenv("MEMORY_MIN_IDLE_DAYS", "3")
    monkeypatch.setenv("MEMORY_IMPORTANCE_THRESHOLD", "0.2")
    ev = EvictionScheduler(vector, graph)
    assert (ev.half_life_days, ev.min_idle_days, ev.importance_threshold) == (12.0, 3.0, 0.2)
    monkeypatch.delenv("MEMORY_HALF_LIFE_DAYS")
    monkeypatch.setenv("MEMORY_MAX_AGE_DAYS", "45")                      # older setting still honoured
    assert EvictionScheduler(vector, graph).half_life_days == 45.0


def test_scheduler_does_not_evict_at_startup(stores, monkeypatch):
    vector, graph = stores
    calls = []
    ev = EvictionScheduler(vector, graph, interval_hours=0.3 / 3600)      # 0.3 s
    monkeypatch.setattr(ev, "run_eviction", lambda: calls.append(time.monotonic()))
    t0 = time.monotonic()
    ev.start()
    time.sleep(0.1)
    assert calls == []                                                   # used to run immediately
    time.sleep(0.4)
    ev.stop()
    assert calls and calls[0] - t0 >= 0.25


# ------------------------------------------------------------------ recall only counts what it used

def test_recall_counts_only_the_memories_it_puts_in_the_prompt(stores, clock):
    from memory.recall import ContextBuilder
    vector, graph = stores
    used = vector.store("peter", "Sir Anton drinks Ceylon tea every morning", extra_metadata={"trust": "user"})
    other = vector.store("peter", "The invoice template lives in the finance folder", extra_metadata={"trust": "user"})
    before = {r["id"]: r["metadata"]["access_count"] for r in vector.get_all_records("peter")}
    clock.advance(days=1)
    ctx = ContextBuilder(vector, graph, min_similarity=0.3).build("what tea does Sir Anton drink in the morning")
    after = {r["id"]: r["metadata"] for r in vector.get_all_records("peter")}
    assert used in ctx.memory_ids and other not in ctx.memory_ids
    assert after[used]["access_count"] == before[used] + 1
    assert after[other]["access_count"] == before[other]                 # a candidate, not used: untouched


# ------------------------------------------------------------------ consolidated sources are removed later

def test_consolidated_sources_are_evicted_and_the_summary_stays(stores, clock, guardrails):
    from memory.consolidation import ConsolidationPass

    class Router:
        def complete(self, messages, **kw):
            return {"content": "Sir Anton takes Ceylon tea without sugar every morning."}

    vector, graph = stores
    srcs = [vector.store("peter", f"Sir Anton had Ceylon tea without sugar this morning, day {i}.",
                         extra_metadata={"trust": "user"}) for i in range(4)]
    clock.advance(days=2)
    report = ConsolidationPass(vector, graph, Router(), guardrails, {"similarity_threshold": 0.5},
                               clock=clock).run()
    assert report.semantic_records_written == 1 and report.sources_decayed == 4
    clock.advance(days=10)
    _evict(vector, graph, clock)
    left = vector.get_all_records("peter")
    assert not set(srcs) & {r["id"] for r in left}
    assert [r["metadata"]["kind"] for r in left] == ["semantic"]


# ------------------------------------------------------------------ sleep pruning

def test_an_unused_node_linking_live_topics_is_kept(stores, clock):
    from engine.sleep_cycle import SleepCycle
    from memory.cognition import CognitiveMemory
    vector, graph = stores
    cog = CognitiveMemory(vector, graph, router=None, async_research=False)
    k = cog.knowledge
    a, _ = k.ensure_node("Tea estates")
    bridge, _ = k.ensure_node("Nuwara Eliya")
    b, _ = k.ensure_node("Hill railways")
    k.link(a["id"], bridge["id"], "related_to")
    k.link(bridge["id"], b["id"], "related_to")
    clock.advance(days=400)
    for n in (a, b):
        for _ in range(5):
            k.usage.touch(n["id"])
    cands = {n["id"] for n in SleepCycle(cog)._prune_candidates()[0]}
    assert bridge["id"] not in cands                                     # would split two live topics
    for n in (a, b):                                                     # once they go quiet too...
        graph.set_node_fields(n["id"], last_accessed=clock.now() - 400 * DAY, access_count=1)
    cands = {n["id"] for n in SleepCycle(cog)._prune_candidates()[0]}
    assert {a["id"], bridge["id"], b["id"]} <= cands                     # ...the whole chain may fade


# ------------------------------------------------------------------ forget on request

def test_forget_removes_the_topic_and_matching_memories_but_keeps_pinned(stores):
    from tools.memory_tools import MemoryTools
    vector, graph = stores
    tools = MemoryTools(vector, graph)
    node, _ = tools.knowledge.ensure_node("Old address")
    tools.knowledge.add_record(node, "Sir Anton used to live at 12 Galle Road.")
    m1 = vector.store("peter", "User asked: my old address was 12 Galle Road\nPeter replied: Noted.")
    pinned = vector.store("peter", "Old address for the tax office: 12 Galle Road", pinned=True)
    keep = vector.store("peter", "Sir Anton likes Ceylon tea")

    res = tools.memory_forget("old address")
    assert res.success and "Old address" in res.output and "pinned" in res.output
    assert tools.knowledge.find_node("Old address") is None
    assert not vector.has_collection(node["collection"])
    left = _ids(vector)
    assert m1 not in left and pinned in left and keep in left


def test_reset_forgets_everything_unpinned_and_sleep_does_not_refill(stores, clock):
    from engine.sleep_cycle import SleepCycle
    from memory.cognition import CognitiveMemory
    from memory.forget import reset_memory
    vector, graph = stores
    cog = CognitiveMemory(vector, graph, router=None, async_research=False)
    k = cog.knowledge
    hub, _ = k.ensure_node("Weddings", kind="abstraction")
    henna, _ = k.ensure_node("Henna")
    k.link(hub["id"], henna["id"], "abstracts")
    k.add_record(henna, "Henna is applied before weddings.")
    vector.store("peter", "a chat turn")
    vector.store("librarian", "a finding")
    keep = vector.store("peter", "pinned fact", pinned=True)
    with graph._get_connection() as conn:
        conn.execute("INSERT INTO curiosity_queue (id, question, topic_node_id, status, priority, created_at, updated_at) "
                     "VALUES ('q1', 'why henna?', ?, 'pending', 0.5, 0, 0)", (henna["id"],))
        conn.commit()

    out = reset_memory(vector, graph, knowledge=k)
    assert out["topics"] == 2 and out["records"] == 2
    assert graph.all_nodes(["entity", "abstraction"]) == []
    assert vector.list_knowledge_namespaces() == []
    assert _ids(vector) == {keep} and _ids(vector, "librarian") == set()
    with graph._get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM curiosity_queue").fetchone()[0] == 0
    s = SleepCycle(cog)
    s.fill()
    assert s.report.filled == []                                         # nothing left to research again


# ------------------------------------------------------------------ namespaces

def test_memory_store_refuses_unknown_namespaces_and_strays_are_visible(stores):
    from tools.memory_tools import MemoryTools
    vector, graph = stores
    res = MemoryTools(vector, graph).memory_store("email_templates", "Dear Sir...")
    assert not res.success and not vector.has_collection("email_templates")
    vector._get_or_create_collection("email_templates")                  # what older code created
    assert "email_templates" in vector.list_namespaces()
