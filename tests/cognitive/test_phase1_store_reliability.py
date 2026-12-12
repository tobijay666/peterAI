"""Phase 1 - the vector store never silently loses or duplicates knowledge.

Background: on Windows, ChromaDB's in-process HNSW reader cache is small (102 indexes)
and Peter keeps one collection per topic. When the cache evicts a collection, its reader
goes stale and every read fails with "Error creating hnsw segment reader: Nothing found
on disk" until the process restarts, although the data on disk is intact. Reads used to
return [] on any error, so dedupe checks saw "nothing stored" and wrote everything again.
"""
from __future__ import annotations

import pytest
from chromadb.api.rust import RustBindingsAPI

from memory.knowledge import KnowledgeStore
from memory.vector_store import MemoryReadError, VectorMemory
from tests.fakes.word_embedder import WordHashEmbedder


@pytest.fixture
def tiny_cache(monkeypatch):
    """Reproduce the Windows failure on any OS: an HNSW reader cache of 2 collections."""
    orig = RustBindingsAPI.start

    def start(self):
        self.hnsw_cache_size = 2
        return orig(self)

    monkeypatch.setattr(RustBindingsAPI, "start", start)


def test_stale_hnsw_reader_is_recovered_and_no_data_is_lost(tiny_cache, tmp_path):
    """Grow topics the way Peter does - write one, read the others - with a 2-reader cache.
    Without recovery a collection goes stale within ~15 topics (checked when this test was
    written); with it every read returns the stored record."""
    v = VectorMemory(str(tmp_path / "chroma"), user_id="t", embedding_function=WordHashEmbedder())
    try:
        names = []
        for i in range(25):
            ns = f"k_topic_{i}"
            v.create_collection(ns)
            v.store(ns, f"fact number {i} about topic {i}", silent=True)
            names.append(ns)
            for j, n in enumerate(names):
                recs = v.get_all_records(n)
                assert [r["document"] for r in recs] == [f"fact number {j} about topic {j}"]
        for j, n in enumerate(names):
            assert v.recall(n, f"topic {j}", n_results=1, touch=False)
    finally:
        v.close()


def test_failed_read_raises_instead_of_returning_empty(stores, monkeypatch):
    vector, _ = stores
    vector.store("peter", "something worth keeping")
    from chromadb.api.models.Collection import Collection

    def broken_get(*a, **kw):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(Collection, "get", broken_get)
    with pytest.raises(MemoryReadError):
        vector.get_all_records("peter")
    with pytest.raises(MemoryReadError):
        vector.get_where("peter", {"kind": "finding"})


def test_copy_records_writes_nothing_when_the_hub_cannot_be_read(stores, monkeypatch):
    vector, graph = stores
    k = KnowledgeStore(vector, graph)
    hub, _ = k.ensure_node("Weddings", kind="abstraction")
    member, _ = k.ensure_node("Henna")
    k.add_record(member, "Bridal henna is applied before weddings", embedding=vector.embed(["henna"])[0])
    recs = vector.get_all_records(member["collection"])

    real = vector.get_all_records

    def flaky(ns):
        if ns == hub["collection"]:
            raise MemoryReadError("unreadable right now")
        return real(ns)

    monkeypatch.setattr(vector, "get_all_records", flaky)
    with pytest.raises(MemoryReadError):
        k.copy_records(hub, member, recs)
    monkeypatch.undo()
    assert vector.count(hub["collection"]) == 0          # nothing written from a failed read


def test_refresh_copies_removes_duplicate_copies_instead_of_crashing(stores):
    vector, graph = stores
    k = KnowledgeStore(vector, graph)
    hub, _ = k.ensure_node("Weddings", kind="abstraction")
    member, _ = k.ensure_node("Henna")
    k.link(hub["id"], member["id"], "abstracts")
    k.add_record(member, "Bridal henna is applied before weddings", embedding=vector.embed(["henna"])[0])
    original = vector.get_all_records(member["collection"])[0]
    meta = {"origin_id": original["id"], "origin_node": member["id"],
            "origin_collection": member["collection"], "kind": "migrated"}
    # Two copies of the same original: what earlier failed reads left behind (written before
    # store() refused identical text, so bypass that check to recreate old data)
    for _ in range(2):
        vector.store(hub["collection"], original["document"], kind="migrated", extra_metadata=dict(meta, node_id=hub["id"]),
                     embedding=original["embedding"], silent=True, dedupe=False)
    assert vector.count(hub["collection"]) == 2

    out = k.refresh_copies(graph.get_node(hub["id"]))          # used to raise "Expected IDs to be unique"
    assert out["removed"] == 1
    left = vector.get_all_records(hub["collection"])
    assert len(left) == 1 and left[0]["metadata"]["origin_id"] == original["id"]


def test_get_records_accepts_repeated_ids(stores):
    vector, _ = stores
    rid = vector.store("peter", "one record")
    got = vector.get_records("peter", [rid, rid, rid])
    assert [r["id"] for r in got] == [rid]


def test_close_releases_the_folder_and_a_new_store_reads_it(tmp_path):
    path = str(tmp_path / "chroma")
    a = VectorMemory(path, user_id="t", embedding_function=WordHashEmbedder())
    rid = a.store("peter", "persisted fact")
    a.close()
    b = VectorMemory(path, user_id="t", embedding_function=WordHashEmbedder())
    try:
        assert [r["id"] for r in b.get_all_records("peter")] == [rid]
    finally:
        b.close()


def test_reopen_waits_for_calls_in_flight_on_other_threads(tmp_path):
    """A reopen (after a stale reader) must not stop the client under another thread's call."""
    import threading
    import time

    v = VectorMemory(str(tmp_path / "chroma"), user_id="t", embedding_function=WordHashEmbedder())
    try:
        v.store("peter", "a fact")
        h = v._handle
        started, finished = threading.Event(), []

        def slow_call():
            with h.active():
                started.set()
                time.sleep(0.5)
                finished.append(time.monotonic())

        t = threading.Thread(target=slow_call)
        t.start()
        started.wait(2)
        h.reopen(h.generation)
        reopened_at = time.monotonic()
        t.join()
        assert finished and finished[0] <= reopened_at      # the reopen waited for the call
        assert [r["document"] for r in v.get_all_records("peter")] == ["a fact"]
    finally:
        v.close()
