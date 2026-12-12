"""Forgetting on request: one subject, or everything.

``forget_about`` removes what Peter knows about one thing the user named: the matching topic
(its knowledge collection, aliases, entity-index vectors, hub copies and curiosity items, via
KnowledgeStore.remove_node) and conversation memories that are clearly about it. Pinned
memories are never removed, and one call removes at most ``max_records`` records.

``reset_memory`` forgets everything that is not pinned: conversation memories in every
namespace, every topic and hub, the curiosity queue, learned skills and their counters.
Clearing records alone used to leave the topics in place, and the next sleep cycle's fill
step researched them again ("clear memory" came back).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from core.logger import logger
from memory.graph_store import GraphMemory
from memory.vector_store import MemoryReadError, VectorMemory

_WORD = re.compile(r"[a-z0-9][a-z0-9+#'-]{2,}")
_STOP = {"the", "and", "for", "about", "with", "that", "this", "what", "you", "your", "know",
         "anything", "everything", "please", "forget", "remember", "all", "from", "have"}


def _keywords(text: str) -> List[str]:
    return [w for w in _WORD.findall((text or "").lower()) if w not in _STOP]


def _knowledge(vector: VectorMemory, graph: GraphMemory, knowledge: Any = None) -> Any:
    if knowledge is not None:
        return knowledge
    from memory.knowledge import KnowledgeStore
    return KnowledgeStore(vector, graph)


def forget_about(vector: VectorMemory, graph: GraphMemory, about: str, knowledge: Any = None,
                 max_records: int = 25, min_score: float = 0.6) -> Dict[str, Any]:
    """Forget one subject. Returns {"topics": [labels], "records": n, "kept_pinned": n}."""
    about = (about or "").strip()
    out: Dict[str, Any] = {"topics": [], "records": 0, "kept_pinned": 0}
    if not about:
        return out
    k = _knowledge(vector, graph, knowledge)

    # 1. The topic itself: by exact name/alias, else by meaning (a close match only)
    node = k.find_node(about)
    if node is None:
        hits = vector.search_entities(about, n_results=1)
        if hits and hits[0]["score"] >= 0.75:
            node = graph.get_node(hits[0]["node_id"])
    if node is not None and node.get("kind") in ("entity", "abstraction"):
        if node.get("pinned"):
            out["kept_pinned"] += 1
        elif k.remove_node(node["id"]):
            out["topics"].append(node.get("label") or node["id"])

    # 2. Conversation memories clearly about it: every keyword of the request appears in it,
    #    or it is very close in meaning and shares at least one keyword
    words = _keywords(about)
    budget = max_records
    for ns in vector.list_namespaces():
        if budget <= 0:
            break
        if vector.is_knowledge_namespace(ns) or ns == vector.INDEX_NAMESPACE:
            continue
        hits = vector.recall(ns, about, n_results=min(budget * 2, 50), touch=False, silent=True)
        drop = []
        for h in hits:
            doc = (h.get("document") or "").lower()
            has_all = bool(words) and all(w in doc for w in words)
            close = h.get("score", 0.0) >= min_score and (not words or any(w in doc for w in words))
            if not (has_all or close):
                continue
            if (h.get("metadata") or {}).get("pinned"):
                out["kept_pinned"] += 1
                continue
            drop.append(h["id"])
        drop = drop[:budget]
        if drop:
            n = vector.prune(ns, drop)
            out["records"] += n
            budget -= n
    logger.info(f"forget_about({about!r}): topics={out['topics']} records={out['records']}")
    return out


def reset_memory(vector: VectorMemory, graph: GraphMemory, knowledge: Any = None) -> Dict[str, int]:
    """Forget everything that is not pinned. Returns counts of what was removed."""
    k = _knowledge(vector, graph, knowledge)
    out = {"records": 0, "topics": 0, "curiosity": 0, "skills": 0, "other_nodes": 0, "collections": 0}

    # Topics and hubs first (each takes its collection, aliases, index vectors, copies, questions)
    topics = graph.all_nodes(["entity", "abstraction"])
    topics.sort(key=lambda n: (n.get("kind") == "abstraction", n["id"]))     # members before hubs
    for n in topics:
        if not n.get("pinned") and k.remove_node(n["id"]):
            out["topics"] += 1

    # Conversation memories in every namespace that is left
    for ns in vector.list_namespaces():
        if ns == vector.INDEX_NAMESPACE or not vector.has_collection(ns):
            continue
        try:
            ids = [r["id"] for r in vector.get_all_records(ns) if not (r.get("metadata") or {}).get("pinned")]
        except MemoryReadError as e:
            logger.warning(f"reset_memory: could not read '{ns}': {e}")
            continue
        if ids:
            out["records"] += vector.prune(ns, ids)

    # Topic collections nothing points at any more
    registered = {c["name"] for c in graph.list_collections()}
    for ns in vector.list_knowledge_namespaces():
        if ns not in registered and vector.drop_collection(ns):
            out["collections"] += 1

    with graph._get_connection() as conn:
        out["curiosity"] = conn.execute("DELETE FROM curiosity_queue;").rowcount
        conn.execute("DELETE FROM graph_meta WHERE key LIKE 'topic_count:%';")
        conn.commit()
    for kind, key in (("curiosity", "other_nodes"), ("source", "other_nodes"), ("skill", "skills"),
                      ("task", "other_nodes")):
        for n in graph.get_nodes_by_kind(kind):
            if graph.delete_node(n["id"]):         # pinned nodes are refused by delete_node
                out[key] += 1
    logger.info(f"reset_memory: {out}")
    return out
