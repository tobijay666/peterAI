"""One connected memory: every node Peter knows is reachable from Peter.

Peter's knowledge is a graph of vector stores. Recall enters at a topic and spreads along
stored edges, so a node nothing links to is knowledge Peter can never reach by traversal,
and the mind view shows it floating. The rule this module checks and restores:

    self_peter --has_subject--> subject --abstracts--> hub --abstracts--> topic
    topic <--curious_about-- question          topic --cites--> source
    self_peter --has_skill--> skill

  * unreachable(graph)     - drawn nodes with no path to Peter (edges in either direction)
  * repair(cognition, ...) - put them back: topics under a subject (attach_orphans),
                             questions under their topic, skills under Peter, and remove
                             what cannot be placed and holds nothing (an empty topic whose
                             research gave up, a source no topic cites, a question about
                             nothing)

repair() runs after every learning step (gap research, after-turn curiosity), in every
sleep and once when a user's memory is opened, so old memories are mended too.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Set

from core.events import emit
from core.logger import logger
from memory.hierarchy import SELF_ID, ensure_self, is_subject

# What the mind view draws (sources only on request) and what must reach Peter
CONNECTED_KINDS = ["entity", "abstraction", "curiosity", "skill", "source"]
TOPIC_KINDS = ("entity", "abstraction")
# Plumbing edges do not count as a path (helper agents and tasks are not knowledge)
_PLUMBING = {"helper_of", "spawned_by"}


def _live(graph: Any, kinds: List[str]) -> List[Dict[str, Any]]:
    return [n for n in graph.all_nodes(kinds) if n.get("status") != "pruned"]


def reachable_from_self(graph: Any) -> Set[str]:
    """Ids reachable from Peter over stored knowledge edges, ignoring direction."""
    adj: Dict[str, Set[str]] = {}
    for e in graph.list_edges():
        if e["relation"] in _PLUMBING:
            continue
        adj.setdefault(e["src"], set()).add(e["dst"])
        adj.setdefault(e["dst"], set()).add(e["src"])
    seen = {SELF_ID}
    q = deque([SELF_ID])
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return seen


def unreachable(graph: Any, kinds: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Live nodes of ``kinds`` (default: everything the view can draw) with no path to Peter."""
    from memory.mind_view import _AGENT_NAMES
    ok = reachable_from_self(graph)
    return [n for n in _live(graph, kinds or CONNECTED_KINDS)
            if n["id"] not in ok and (n.get("label") or "").strip().lower() not in _AGENT_NAMES]


def reaches_self(graph: Any, node_id: str) -> bool:
    return node_id in reachable_from_self(graph)


def _topic_for_question(cognition: Any, node: Dict[str, Any]) -> Optional[str]:
    """The topic a floating question is about: the one its queue row names, else the
    closest topic by meaning (labels and aliases in the entity index)."""
    graph = cognition.graph
    cur_id = (node.get("data") or {}).get("curiosity_id") if isinstance(node.get("data"), dict) else None
    curiosity = getattr(cognition, "curiosity", None)
    if cur_id and curiosity is not None:
        try:
            item = curiosity.get(cur_id) or {}
            tid = item.get("topic_node_id")
            if tid and graph.get_node(tid) is not None:
                return tid
            if item.get("topic"):
                for nid in graph.resolve_alias(item["topic"]):
                    if graph.get_node(nid) is not None:
                        return nid
        except Exception as e:
            logger.debug(f"connectivity: queue lookup for {node['id']} failed: {e}")
    return best_topic(cognition, node.get("label") or "")


def best_topic(cognition: Any, text: str, min_score: float = 0.3) -> Optional[str]:
    """The live topic closest in meaning to ``text`` (None below ``min_score``)."""
    if not text.strip():
        return None
    try:
        for hit in cognition.vector.search_entities(text, n_results=3):
            node = cognition.graph.get_node(hit["node_id"])
            if node is not None and node.get("status") != "pruned" and hit["score"] >= min_score:
                return hit["node_id"]
    except Exception as e:
        logger.debug(f"connectivity: entity search failed: {e}")
    return None


def _empty_and_given_up(cognition: Any, node: Dict[str, Any]) -> bool:
    """A leaf topic with no knowledge whose research has run out of attempts."""
    if node.get("pinned") or is_subject(node) or node["kind"] not in TOPIC_KINDS:
        return False
    graph = cognition.graph
    if any(e["relation"] == "abstracts" and e["src"] == node["id"] for e in graph.edges_of(node["id"])):
        return False                                   # a hub over other topics stays
    try:
        if cognition.record_count(node) > 0:
            return False
        from core.cognition_config import cognition_config
        attempts = int(cognition_config()["fill"].get("max_attempts", 3))
        return int(cognition._fill_state(node).get("misses", 0)) >= attempts   # research gave up
    except Exception:
        return False


def repair(cognition: Any, turn_id: str = "", budget: Any = None) -> Dict[str, int]:
    """Restore 'everything reaches Peter'. Returns counts of what was done."""
    graph = cognition.graph
    stats = {"topics_attached": 0, "questions_attached": 0, "skills_attached": 0,
             "empty_removed": 0, "questions_dropped": 0, "sources_dropped": 0, "still_unreachable": 0}
    ensure_self(graph)

    # 1) empty topics that research gave up on: nothing to keep, nothing to attach
    for n in _live(graph, list(TOPIC_KINDS)):
        if _empty_and_given_up(cognition, n):
            try:
                cognition.knowledge.remove_node(n["id"], turn_id=turn_id)
                stats["empty_removed"] += 1
            except Exception as e:
                logger.debug(f"connectivity: removing empty {n['id']} failed: {e}")

    # 2) topic trees under a subject that hangs off Peter
    try:
        stats["topics_attached"] = int(cognition.attach_orphans(turn_id=turn_id, budget=budget) or 0)
    except Exception as e:
        logger.debug(f"connectivity: attach_orphans failed: {e}")

    floating = {n["id"]: n for n in unreachable(graph)}

    # 3) skills hang directly under Peter (procedural memory)
    for n in [n for n in floating.values() if n["kind"] == "skill"]:
        eid, _ = cognition.knowledge.link(SELF_ID, n["id"], "has_skill", turn_id=turn_id)
        if eid:
            stats["skills_attached"] += 1

    # 4) questions under the topic they are about; a question about nothing is dropped
    curiosity = getattr(cognition, "curiosity", None)
    for n in [n for n in floating.values() if n["kind"] == "curiosity"]:
        tid = _topic_for_question(cognition, n)
        if tid and reaches_self(graph, tid):
            eid, _ = graph.link_once(n["id"], tid, "curious_about")
            emit("edge_drawn", user_id=cognition.user_id, turn_id=turn_id, edge_id=eid, src=n["id"],
                 dst=tid, relation="curious_about", weight=None, primary=False)
            stats["questions_attached"] += 1
            cid = (n.get("data") or {}).get("curiosity_id")
            if cid and curiosity is not None:
                try:
                    curiosity._set(cid, topic_node_id=tid)
                except Exception:
                    pass
        else:
            graph.delete_node(n["id"])              # the queue keeps the question itself
            emit("node_pruned", user_id=cognition.user_id, turn_id=turn_id, node_id=n["id"],
                 reason="question not about any known topic")
            stats["questions_dropped"] += 1

    # 5) a source no topic cites any more
    for n in [n for n in floating.values() if n["kind"] == "source"]:
        if not any(e["relation"] == "cites" for e in graph.edges_of(n["id"])):
            graph.delete_node(n["id"])
            stats["sources_dropped"] += 1

    stats["still_unreachable"] = len(unreachable(graph))
    if any(v for k, v in stats.items() if k != "still_unreachable"):
        logger.info(f"connectivity: repaired memory for {cognition.user_id}: {stats}")
        emit("layout_updated", user_id=cognition.user_id, turn_id=turn_id, moves=[])
    return stats
