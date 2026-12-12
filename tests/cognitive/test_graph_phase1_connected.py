"""Knowledge-graph plan, Phase 1: nodes are connected from birth; the memory is one graph.

  * a gap topic is created wired in (Peter -> subject -> topic) before research reads a page,
    so the mind shows it in place while it fills
  * failed research keeps the topic (connected, waiting) and counts an attempt; once research
    gives up, repair removes the empty topic
  * a question always hangs under a topic (by name or meaning) or is queued without a node
  * repair() mends old memories: floating topics, questions and skills reach Peter again
"""
from __future__ import annotations

import pytest

from core.cognition_config import set_cognition_config
from engine.curiosity import CuriosityEngine
from engine.research_pipeline import ResearchPipeline
from memory.cognition import FALLBACK_SUBJECT, CognitiveMemory
from memory.connectivity import repair, unreachable
from memory.hierarchy import SELF_ID
from tests.cognitive.conftest import of_type
from tests.cognitive.fake_web import FakeWeb
from tests.fakes.fake_llm import FakeLLMRouter


def reply(text):
    return {"content": text, "tool_calls": [], "usage": {}, "provider": "fake", "model": "f"}


class SubjectLLM(FakeLLMRouter):
    """Names 'Culture' as the subject of anything; no other LLM work."""

    def __init__(self):
        super().__init__([reply('{"subject": "Culture"}')], loop=True)


@pytest.fixture
def cog(stores):
    vector, graph = stores
    set_cognition_config({"resolver": {"use_llm": False}, "sufficiency": {"use_llm_judge": False}})
    c = CognitiveMemory(vector, graph, async_research=False)
    web = FakeWeb()
    c.research = ResearchPipeline(c.knowledge, router=None, search_fn=web.search, fetch_fn=web.fetch)
    c.curiosity = CuriosityEngine(c.knowledge, resolver=c.resolver, router=None)
    c.web = web
    return c


def _ask(cog, q):
    result, verdict = cog.recall(q)
    return cog.handle_gap(q, result, verdict)


def test_gap_topic_is_born_connected_before_research_reads_a_page(cog, events):
    out = _ask(cog, "what is henna?")
    assert out.records > 0
    g = cog.graph
    assert unreachable(g) == []
    # the topic's path to Peter was drawn before research started reading pages
    seq = [e["type"] for e in events]
    first_step = seq.index("research_step")
    spawned = [i for i, e in enumerate(events) if e["type"] == "node_spawned" and e.get("node_id") == "ent_henna"]
    assert spawned and spawned[0] < first_step
    linked = [i for i, e in enumerate(events) if e["type"] == "edge_drawn" and e.get("dst") == "ent_henna"]
    assert linked and linked[0] < first_step
    subject = next(n for n in g.all_nodes(["abstraction"]) if (n.get("data") or {}).get("role") == "subject")
    assert subject["label"] == FALLBACK_SUBJECT                     # no LLM in this test
    assert g.find_edge(SELF_ID, subject["id"], "has_subject")


def test_the_llm_names_the_subject_when_it_can(stores):
    vector, graph = stores
    # use_llm: the subject is asked of the LLM (its extraction reply has no entities, so the
    # heuristic picks the topic)
    set_cognition_config({"resolver": {"use_llm": True}, "sufficiency": {"use_llm_judge": False}})
    c = CognitiveMemory(vector, graph, router=SubjectLLM(), async_research=False)
    web = FakeWeb()
    c.research = ResearchPipeline(c.knowledge, router=None, search_fn=web.search, fetch_fn=web.fetch)
    _ask(c, "what is henna?")
    culture = c.knowledge.find_node("Culture")
    assert culture is not None and graph.find_edge(SELF_ID, culture["id"], "has_subject")
    assert unreachable(graph) == []


def test_failed_research_keeps_a_waiting_connected_topic(cog, events):
    cog.web.search = lambda q, n: []                                # the search engine is down
    out = _ask(cog, "what is a kolam?")
    assert out.records == 0
    node = cog.knowledge.find_node("kolam")
    assert node is not None                                          # kept, not deleted
    assert unreachable(cog.graph) == []
    assert cog._fill_state(node)["misses"] == 1                      # one attempt counted
    assert not [e for e in of_type(events, "node_pruned") if e.get("node_id") == node["id"]]


def test_an_empty_topic_is_removed_once_research_gives_up(cog):
    cog.web.search = lambda q, n: []
    _ask(cog, "what is a kolam?")
    node = cog.knowledge.find_node("kolam")
    for _ in range(2):                                               # max_attempts = 3
        cog._note_fill(node, 0)
    stats = repair(cog)
    assert stats["empty_removed"] == 1
    assert cog.knowledge.find_node("kolam") is None
    assert unreachable(cog.graph) == []


def test_questions_hang_under_their_topic_or_are_not_drawn(cog):
    henna, _ = cog.knowledge.ensure_node("henna")
    cog.knowledge.add_record(henna, "Henna is a plant dye used at weddings.")
    cog.connect()
    by_meaning = cog.curiosity.add("Which weddings use henna dye designs?", None, 0.5)
    assert cog.graph.find_edge(f"cur_{by_meaning['id']}", "ent_henna", "curious_about")
    about_nothing = cog.curiosity.add("Who won the zqx vrb tournament?", None, 0.5, topic="zqx vrb")
    assert cog.graph.get_node(f"cur_{about_nothing['id']}") is None    # queued only
    assert cog.curiosity.get(about_nothing["id"])["status"] == "pending"
    assert unreachable(cog.graph) == []


def test_repair_mends_an_old_disconnected_memory(cog):
    g = cog.graph
    # what an old memory looks like: a topic, a question and a skill nobody links to Peter
    saree, _ = cog.knowledge.ensure_node("saree")
    cog.knowledge.add_record(saree, "A saree is a draped garment worn in South Asia.")
    g.upsert_node("cur_old1", kind="curiosity", label="How is a saree draped for weddings?",
                  data={"curiosity_id": "old1"})
    g.upsert_node("cur_old2", kind="curiosity", label="Who is zqx vrb?", data={"curiosity_id": "old2"})
    g.upsert_node("skill_x", kind="skill", label="summarise a paper")
    assert {n["id"] for n in unreachable(g)} >= {"ent_saree", "cur_old1", "cur_old2", "skill_x"}
    stats = repair(cog)
    assert unreachable(g) == []
    assert stats["questions_attached"] == 1 and stats["questions_dropped"] == 1
    assert stats["skills_attached"] == 1 and stats["topics_attached"] == 1
    assert g.find_edge("cur_old1", "ent_saree", "curious_about")
    assert g.find_edge(SELF_ID, "skill_x", "has_skill")
    assert repair(cog)["questions_attached"] == 0                   # idempotent


def test_sleep_keeps_the_memory_connected(cog, tmp_path, monkeypatch):
    import engine.evolution as evolution
    from unittest.mock import MagicMock
    from engine.evolution import EvolutionCoordinator
    from memory.snapshot import snapshot_manager_for
    monkeypatch.setattr(evolution, "JOURNAL_PATH", tmp_path / "j.jsonl")
    for label, text in (("henna", "Henna is a plant dye."), ("saree", "A saree is a draped garment.")):
        n, _ = cog.knowledge.ensure_node(label)
        cog.knowledge.add_record(n, text)
    ledger = MagicMock()
    ledger._conn.side_effect = Exception("no ledger")
    skills = MagicMock()
    skills.list_skills.return_value = []
    EvolutionCoordinator(vector=cog.vector, graph=cog.graph, router=None, guardrails=MagicMock(), ledger=ledger,
                         skill_store=skills, consolidation_config={"min_age_hours": 1e9}, mode="active",
                         clock=cog._clock, cognition=cog,
                         snapshot_manager=snapshot_manager_for(cog.vector, cog.graph, clock=cog._clock)).run_cycle()
    assert unreachable(cog.graph) == []
