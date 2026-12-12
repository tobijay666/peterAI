"""Phase 2 - nothing Peter learns is stored twice."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from core.user_context import web_context
from memory.graph_store import GraphMemory
from memory.knowledge import KnowledgeStore
from memory.skills import SkillStore
from memory.vector_store import VectorMemory
from tests.fakes.word_embedder import WordHashEmbedder


# ------------------------------------------------------------------ one chat turn, one record

def test_learning_service_switches_off_the_agents_own_turn_record(stores):
    from server.learning import LearningService
    vector, graph = stores
    peter = SimpleNamespace(vector=vector, graph=graph, record_turns=True, cognition=None)
    svc = LearningService(web_context("u-test", "Tester"), peter)
    assert peter.record_turns is False
    svc._process("what is henna?", "A plant dye.", "task-1")
    turns = [r for r in vector.get_all_records("peter") if "henna" in r["document"]]
    assert len(turns) == 1 and turns[0]["metadata"]["trust"] == "user"


def test_agent_records_its_turn_once_when_no_learning_service(stores, guardrails):
    from agents.base import BaseAgent
    from tools.registry import ToolRegistry
    from tests.fakes.fake_llm import FakeLLMRouter
    vector, graph = stores

    class Echo(BaseAgent):
        pass

    agent = Echo(agent_id="peter", name="Peter", system_prompt="be brief", policy=["fake"], tool_names=[],
                 max_steps=2, router=FakeLLMRouter(), vector=vector, graph=graph,
                 guardrails=guardrails, tools=ToolRegistry(guardrails=guardrails))
    agent.run("hello there")
    recs = vector.get_all_records("peter")
    assert len(recs) == 1
    assert recs[0]["document"].startswith("User asked: hello there\nPeter replied:")
    assert recs[0]["metadata"]["kind"] == "episode"


# ------------------------------------------------------------------ store() dedupe

def test_store_returns_the_existing_record_for_the_same_text(stores):
    vector, _ = stores
    a = vector.store("peter", "Sir Anton likes tea", importance=0.4)
    b = vector.store("peter", "  sir anton LIKES tea ", importance=0.8, pinned=True)
    assert a == b
    recs = vector.get_all_records("peter")
    assert len(recs) == 1
    assert recs[0]["metadata"]["importance"] == 0.8 and recs[0]["metadata"]["pinned"] is True
    # a different namespace is a different memory
    assert vector.store("librarian", "Sir Anton likes tea") != a
    # explicit opt-out still works
    assert vector.store("peter", "Sir Anton likes tea", dedupe=False) != a


def test_concurrent_writers_store_one_copy(stores):
    vector, _ = stores
    ids = []

    def write():
        ids.append(vector.store("peter", "The deadline is November 15th."))

    threads = [threading.Thread(target=write) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(ids)) == 1
    assert len(vector.get_all_records("peter")) == 1


# ------------------------------------------------------------------ graph edges

def test_link_twice_returns_the_same_edge(stores):
    _, graph = stores
    graph.upsert_node("a", kind="entity", label="A")
    graph.upsert_node("b", kind="entity", label="B")
    e1 = graph.link("a", "b", "related_to")
    e2 = graph.link("a", "b", "related_to")
    assert e1 == e2
    assert graph.link_many([("a", "b", "related_to", None), ("b", "a", "related_to", None)])[0] == e1
    assert len(graph.list_edges()) == 2          # a->b once, plus b->a


def test_opening_an_old_graph_removes_duplicate_edges(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    g = GraphMemory(str(path))
    g.upsert_node("a", kind="entity", label="A")
    g.upsert_node("b", kind="entity", label="B")
    g.close()
    with sqlite3.connect(str(path)) as c:       # recreate an old graph: no unique index, 3 copies
        c.execute("DROP INDEX ux_edges_triple")
        for i in range(3):
            c.execute("INSERT INTO edges (id, src, dst, relation, data, created_at) VALUES (?, 'a', 'b', 'abstracts', '{}', ?)",
                      (f"e{i}", float(i)))
        c.commit()
    g = GraphMemory(str(path))
    assert [e["id"] for e in g.list_edges()] == ["e0"]
    g.close()


# ------------------------------------------------------------------ skills

def test_same_trigger_reuses_the_skill(stores):
    _, graph = stores
    s = SkillStore(graph)
    a = s.create_candidate("help with henna", [{"step": "answer"}], ["t1"], created_by="test")
    b = s.create_candidate("Help with  henna", [{"step": "answer"}], ["t2"], created_by="test")
    assert a == b
    assert len(graph.get_nodes_by_kind("skill")) == 1
    assert set(s.graph.get_skill_source_tasks(a)) >= {"t1", "t2"}


def test_topic_counts_survive_a_restart_and_create_one_skill(stores):
    from server.learning import CLUSTER_MIN, LearningService
    vector, graph = stores
    ctx = web_context("u-test", "Tester")
    for i in range(CLUSTER_MIN + 2):
        peter = SimpleNamespace(vector=vector, graph=graph, record_turns=True, cognition=None)
        LearningService(ctx, peter)._maybe_extract_skill("tell me about kandyan dancing", "...", f"t{i}")
    skills = graph.get_nodes_by_kind("skill")
    assert len(skills) == 1 and "dancing" in skills[0]["label"]


# ------------------------------------------------------------------ misc

def test_legacy_db_is_migrated_once(tmp_path, monkeypatch):
    import sqlite3
    legacy = tmp_path / "emma.db"
    with sqlite3.connect(str(legacy)) as c:
        c.execute("CREATE TABLE findings (content TEXT, file_path TEXT)")
        c.execute("INSERT INTO findings VALUES ('old finding', 'a.txt')")
    path = str(tmp_path / "chroma")
    for _ in range(3):
        v = VectorMemory(path, user_id="t", embedding_function=WordHashEmbedder())
        v.migrate_legacy_db(str(legacy))
        n = len(v.get_all_records("librarian"))
        v.close()
    assert n == 1


def test_removed_alias_stops_matching(stores):
    vector, graph = stores
    vector.index_entity("ent_cse", "Colombo Stock Exchange", aliases=["CSE", "bourse"])
    vector.index_entity("ent_cse", "Colombo Stock Exchange", aliases=["CSE"])
    left = vector.get_where(vector.INDEX_NAMESPACE, {"node_id": "ent_cse"})
    assert sorted(r["document"] for r in left) == ["CSE", "Colombo Stock Exchange"]


def test_knowledge_writes_share_one_lock_per_store(stores):
    vector, graph = stores
    k = KnowledgeStore(vector, graph)
    created = []

    def make():
        created.append(k.ensure_node("Henna")[1])

    threads = [threading.Thread(target=make) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert created.count(True) == 1
    assert len([n for n in graph.all_nodes(["entity"]) if n["label"] == "Henna"]) == 1


def test_pool_bootstraps_each_user_once(monkeypatch):
    import server.peter_pool as pp
    calls = []

    def slow_bootstrap(self, ctx):
        calls.append(ctx.user_id)
        time.sleep(0.3)
        entry = pp._Entry(peter=object(), tts=None, guardrails=None, eviction=None, worker_pool=None,
                          router=None, learning=None)
        with self._lock:
            self._pool[ctx.user_id] = entry
        return entry.peter, None, None, None

    monkeypatch.setattr(pp.PeterPool, "_bootstrap", slow_bootstrap)
    pool = pp.PeterPool.__new__(pp.PeterPool)
    pool._pool, pool._lock, pool._idle_timeout, pool._turn_locks, pool._boot_locks = {}, threading.Lock(), 60, {}, {}
    got = []
    ctx = web_context("same-user", "Same")
    threads = [threading.Thread(target=lambda: got.append(pool.get_or_create(ctx)[0])) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls == ["same-user"]
    assert len({id(p) for p in got}) == 1


def test_dedupe_script_cleans_old_duplicates(tmp_path):
    from scripts.dedupe_memory import dedupe_store
    path = tmp_path / "users" / "u1" / "chroma"
    v = VectorMemory(str(path), user_id="t", embedding_function=WordHashEmbedder())
    v.store("peter", "User Query: what is henna?\nResponse: A plant dye.", kind="task", dedupe=False)
    v.store("peter", "User asked: what is henna?\nPeter replied: A plant dye.", kind="episode", dedupe=False)
    v.store("peter", "Sir Anton likes tea", dedupe=False)
    v.store("peter", "sir anton  likes TEA", dedupe=False, importance=0.9)
    v.close()
    dry = dedupe_store(path, tmp_path / "none.db", apply=False, embedding_function=WordHashEmbedder())
    assert dry["deleted"] == 2
    rep = dedupe_store(path, tmp_path / "none.db", apply=True, embedding_function=WordHashEmbedder())
    assert rep["deleted"] == 2
    v = VectorMemory(str(path), user_id="t", embedding_function=WordHashEmbedder())
    docs = sorted((r["document"], r["metadata"].get("importance")) for r in v.get_all_records("peter"))
    v.close()
    assert docs == [("User asked: what is henna?\nPeter replied: A plant dye.", 0.5), ("sir anton  likes TEA", 0.9)]
