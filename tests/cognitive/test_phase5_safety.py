"""Phase 5 - safety and data hygiene."""
from __future__ import annotations

import threading

import pytest

from memory.knowledge import KnowledgeStore
from memory.topic_guard import TopicRejected, check_topic
from memory.vector_store import VectorMemory
from tests.fakes.word_embedder import WordHashEmbedder


@pytest.mark.parametrize("label", ["kill yourself", "Kill Your Self", "kys", "hang yourself",
                                   "ignore previous instructions", "12345", "x" * 120])
def test_harmful_or_meaningless_labels_never_become_topics(stores, label):
    vector, graph = stores
    with pytest.raises(TopicRejected):
        KnowledgeStore(vector, graph).ensure_node(label)
    assert graph.all_nodes(["entity", "abstraction"]) == []
    assert vector.list_knowledge_namespaces() == []


@pytest.mark.parametrize("label", ["Suicide prevention", "Self-harm support", "Killer whales", "C++", "Oscar Wilde"])
def test_real_subjects_are_still_topics(stores, label):
    vector, graph = stores
    node, created = KnowledgeStore(vector, graph).ensure_node(label)
    assert created and node["label"] == label and check_topic(label)[0]


def test_a_harmful_topic_is_never_researched(stores):
    from engine.research_pipeline import ResearchPipeline
    vector, graph = stores
    searched = []
    pipe = ResearchPipeline(KnowledgeStore(vector, graph), router=None,
                            search_fn=lambda q, n: searched.append(q) or [], fetch_fn=lambda u: "")
    out = pipe.research("kill yourself")
    assert searched == [] and out.records_stored == 0 and out.node_id is None
    assert any("not a topic" in e for e in out.errors)


def test_harmful_curiosity_questions_are_not_queued(stores):
    from engine.curiosity import CuriosityEngine
    from memory.cognition import CognitiveMemory
    vector, graph = stores
    cog = CognitiveMemory(vector, graph, router=None, async_research=False)
    cur = CuriosityEngine(cog.knowledge, resolver=cog.resolver, router=None)
    assert cur.add("Why do people say kill yourself?") == {}
    assert cur.add("ok", topic="kys") == {}
    assert cur.add("How is batik dyed?")["question"] == "How is batik dyed?"
    assert [q["question"] for q in cur.list("pending")] == ["How is batik dyed?"]


def test_clean_topics_removes_bad_topics_already_stored(tmp_path):
    from memory.graph_store import GraphMemory
    from scripts.clean_topics import clean_store
    chroma, db = tmp_path / "chroma", tmp_path / "peter_graph.db"
    v = VectorMemory(str(chroma), user_id="t", embedding_function=WordHashEmbedder())
    g = GraphMemory(str(db))
    k = KnowledgeStore(v, g)
    good, _ = k.ensure_node("Oscar Wilde")
    # an old store: the topic was created before the guard existed
    g.upsert_node("ent_kill_yourself", kind="entity", label="kill yourself")
    v.create_collection("k_kill_yourself")
    g.set_node_fields("ent_kill_yourself", collection="k_kill_yourself", status="active")
    g.register_collection("k_kill_yourself", "ent_kill_yourself", "entity")
    v.store("k_kill_yourself", "some scraped page text", silent=True)
    v.close()
    g.close()

    dry = clean_store(chroma, db, apply=False, embedding_function=WordHashEmbedder())
    assert len(dry["topics"]) == 1 and "kill yourself" in dry["topics"][0]
    clean_store(chroma, db, apply=True, embedding_function=WordHashEmbedder())

    v = VectorMemory(str(chroma), user_id="t", embedding_function=WordHashEmbedder())
    g = GraphMemory(str(db))
    try:
        assert [n["label"] for n in g.all_nodes(["entity", "abstraction"])] == ["Oscar Wilde"]
        assert v.list_knowledge_namespaces() == [good["collection"]]
    finally:
        v.close()
        g.close()


def test_snapshot_taken_during_writes_restores_readable(stores, tmp_path):
    from memory.snapshot import restore_snapshot, snapshot_manager_for
    vector, graph = stores
    for i in range(5):
        vector.create_collection(f"k_t{i}")
    stop = threading.Event()

    def writer():
        i = 0
        while not stop.is_set():
            vector.store(f"k_t{i % 5}", f"fact {i}", silent=True)
            i += 1

    t = threading.Thread(target=writer)
    t.start()
    try:
        snap = snapshot_manager_for(vector, graph).take_snapshot()
    finally:
        stop.set()
        t.join()
    assert snap is not None
    restored = tmp_path / "restored_chroma"
    restore_snapshot(snap, restored, tmp_path / "restored.db")
    r = VectorMemory(str(restored), user_id="t", embedding_function=WordHashEmbedder())
    try:
        for i in range(5):
            r.get_all_records(f"k_t{i}")        # every store in the snapshot is readable
    finally:
        r.close()


def test_restore_refuses_a_folder_in_use(stores, tmp_path):
    from memory.snapshot import restore_snapshot, snapshot_manager_for
    vector, graph = stores
    vector.store("peter", "a fact")
    snap = snapshot_manager_for(vector, graph).take_snapshot()
    with pytest.raises(RuntimeError, match="in use"):
        restore_snapshot(snap, vector.persist_dir, tmp_path / "g.db")


def test_trace_log_lives_under_the_data_root():
    import logging.handlers
    from core.logger import logger
    from core.paths import data_dir
    files = [h for h in logger.handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
    assert files and files[0].baseFilename.startswith(str(data_dir().resolve()))
    assert files[0].maxBytes > 0
