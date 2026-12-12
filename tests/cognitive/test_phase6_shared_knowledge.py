"""Phase 6 - all topic knowledge lives in one Chroma collection.

ChromaDB keeps an in-process HNSW reader per collection in a cache sized from the OS
file-handle limit (102 on Windows). With one collection per topic, a growing memory
evicted readers and topics became unreadable. Topics are now views on one shared
collection, so the number of Chroma collections stays fixed however many topics exist.
"""
from __future__ import annotations

import pytest
from chromadb.api.rust import RustBindingsAPI

from memory.knowledge import KnowledgeStore
from memory.vector_store import VectorMemory, _ChromaHandle
from tests.fakes.word_embedder import WordHashEmbedder


@pytest.fixture
def windows_sized_cache(monkeypatch):
    """A 12-reader cache: smaller than Windows' real one, so this is the harder case."""
    orig = RustBindingsAPI.start

    def start(self):
        self.hnsw_cache_size = 12
        return orig(self)

    monkeypatch.setattr(RustBindingsAPI, "start", start)


def test_250_topics_never_need_a_reader_recovery(windows_sized_cache, tmp_path, monkeypatch):
    reopens = []
    orig = _ChromaHandle.reopen
    monkeypatch.setattr(_ChromaHandle, "reopen", lambda self, gen: (reopens.append(gen), orig(self, gen)))
    v = VectorMemory(str(tmp_path / "chroma"), user_id="t", embedding_function=WordHashEmbedder())
    try:
        names = []
        for i in range(250):
            ns = f"k_topic_{i}"
            v.create_collection(ns)
            v.store(ns, f"fact {i} about topic number {i}", silent=True)
            names.append(ns)
            for j in names[-15:] + names[:: max(1, len(names) // 10)]:   # recent topics + a spread of old ones
                assert v.get_all_records(j)
        for j, ns in enumerate(names):
            recs = v.get_all_records(ns)
            assert [r["document"] for r in recs] == [f"fact {j} about topic number {j}"]
            assert v.recall(ns, f"topic number {j}", n_results=1, touch=False)
        assert reopens == []                                           # no stale reader at all
        physical = v._chroma_names()
        assert len(physical) <= len(VectorMemory.DEFAULT_NAMESPACES) + 2   # agents + index + shared
        assert len(v.list_knowledge_namespaces()) == 250
    finally:
        v.close()


def test_topics_are_isolated_inside_the_shared_collection(stores):
    vector, graph = stores
    k = KnowledgeStore(vector, graph)
    a, _ = k.ensure_node("Henna")
    b, _ = k.ensure_node("Saree")
    ra = k.add_record(a, "Henna dye comes from the Lawsonia plant.")
    k.add_record(b, "The Kandyan saree is the bridal dress.")
    k.add_record(b, "Henna dye comes from the Lawsonia plant.")      # same text, other topic: kept
    assert [r["id"] for r in vector.get_all_records(a["collection"])] == [ra]
    assert vector.count(b["collection"]) == 2
    assert vector.recall(a["collection"], "bridal dress", n_results=5, touch=False)[0]["id"] == ra
    assert vector.get_where(a["collection"], {"kind": "claim"})[0]["id"] == ra
    assert vector.get_records(a["collection"], [r["id"] for r in vector.get_all_records(b["collection"])]) == []
    k.remove_node(a["id"])                                             # dropping one topic...
    assert not vector.has_collection(a["collection"])
    assert vector.count(b["collection"]) == 2                          # ...leaves the other alone


def test_old_per_topic_collections_are_moved_in_once_with_a_backup(tmp_path):
    import chromadb
    from chromadb.api.shared_system_client import SharedSystemClient
    path = tmp_path / "chroma"
    emb = WordHashEmbedder()
    # An old store: one physical collection per topic
    c = chromadb.PersistentClient(path=str(path))
    for ns, docs in {"k_henna": ["Henna is a dye.", "Henna is used at weddings."], "k_saree": ["A saree is a drape."]}.items():
        coll = c.get_or_create_collection(f"peter_{ns}", embedding_function=emb, metadata={"hnsw:space": "cosine"})
        coll.add(ids=[f"{ns}-{i}" for i in range(len(docs))], documents=docs,
                 metadatas=[{"kind": "claim", "node_id": f"ent_{ns[2:]}"} for _ in docs])
    SharedSystemClient._identifier_to_system.pop(str(path.resolve()), None)
    SharedSystemClient._identifier_to_refcount.pop(str(path.resolve()), None)

    v = VectorMemory(str(path), user_id="t", embedding_function=emb)
    try:
        assert sorted(v.list_knowledge_namespaces()) == ["k_henna", "k_saree"]
        assert not [n for n in v._chroma_names() if n.startswith("peter_k_")]   # old collections gone
        henna = v.get_all_records("k_henna")
        assert sorted(r["id"] for r in henna) == ["k_henna-0", "k_henna-1"]      # ids kept (links stay valid)
        assert all(r["embedding"] for r in henna)
        assert v.recall("k_saree", "drape", n_results=1, touch=False)[0]["document"] == "A saree is a drape."
        assert list((tmp_path / "backups").glob("chroma_before_shared_knowledge_*"))
    finally:
        v.close()
    v2 = VectorMemory(str(path), user_id="t", embedding_function=emb)       # second start: nothing to move
    try:
        assert v2.count("k_henna") == 2 and len(list((tmp_path / "backups").iterdir())) == 1
    finally:
        v2.close()


def test_registry_is_rebuilt_if_lost(tmp_path):
    path = tmp_path / "chroma"
    v = VectorMemory(str(path), user_id="t", embedding_function=WordHashEmbedder())
    v.create_collection("k_batik")
    v.store("k_batik", "Batik is wax-resist dyeing.")
    v.close()
    (path / VectorMemory._REGISTRY_FILE).write_text("{not json", encoding="utf-8")
    v = VectorMemory(str(path), user_id="t", embedding_function=WordHashEmbedder())
    try:
        assert v.list_knowledge_namespaces() == ["k_batik"]
        assert v.count("k_batik") == 1
    finally:
        v.close()
