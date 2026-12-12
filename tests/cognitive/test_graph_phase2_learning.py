"""Knowledge-graph plan, Phase 2: every search teaches Peter something.

  * a general subject ('hobbies') is a topic even when the model says "no topic";
    small talk and questions about Peter / the user still have none
  * the Researcher agent's pages become facts with sources in the topic's vector store,
    born connected, with the task linked to the topic it researched
  * the topic counter ignores 'whats', 'into', 'known'
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from core.cognition_config import set_cognition_config
from engine.research_pipeline import ResearchPipeline
from memory.cognition import CognitiveMemory
from memory.connectivity import unreachable
from memory.entity_resolver import EntityResolver
from tests.cognitive.fake_web import FakeWeb
from tests.fakes.fake_llm import FakeLLMRouter

EMPTY = {"content": json.dumps({"entities": [], "aspect": "", "category": "", "subject": ""}),
         "tool_calls": [], "usage": {}, "provider": "fake", "model": "f"}


@pytest.mark.parametrize("query,expected", [
    ("whats are some easy to get into hobbies that i can invest little time into", "hobbies"),
    ("what is sri lanka known for", "sri lanka"),
])
def test_general_subject_is_a_topic_even_when_the_model_sees_none(stores, query, expected):
    vector, graph = stores
    set_cognition_config({"resolver": {"use_llm": True}})
    r = EntityResolver(vector, graph, router=FakeLLMRouter([EMPTY], loop=True))
    d = r.extract_details(query)
    assert d["entities"][0].lower() == expected and d["via"] == "llm+heuristic"


@pytest.mark.parametrize("query", ["hi", "good morning", "what do you remember about me?",
                                   "what did you learn while i was away?", "ok cool", "how are you today"])
def test_small_talk_and_questions_about_peter_have_no_topic(stores, query):
    vector, graph = stores
    set_cognition_config({"resolver": {"use_llm": True}})
    r = EntityResolver(vector, graph, router=FakeLLMRouter([EMPTY], loop=True))
    assert r.extract_details(query)["entities"] == []


@pytest.fixture
def cog(stores):
    vector, graph = stores
    set_cognition_config({"resolver": {"use_llm": False}, "sufficiency": {"use_llm_judge": False}})
    c = CognitiveMemory(vector, graph, async_research=False)
    web = FakeWeb()
    web.search = lambda q, n: []           # the search engine finds nothing: only the researcher's pages
    c.research = ResearchPipeline(c.knowledge, router=None, search_fn=web.search, fetch_fn=web.fetch)
    c.web = web
    return c


ANSWER = ("Henna is a plant dye. Sources:\n1. https://www.plants.example/henna\n"
          "2. https://health.example/black-henna")


def test_researcher_pages_become_connected_knowledge(cog, events):
    g = cog.graph
    task = g.upsert_node("task_abc", kind="task", label="Research henna for the user")
    cog.learn_from_research("what is henna?", ANSWER, urls=["https://culture.example/mehndi"],
                            turn_id="t1", task_id=task, background=False)
    node = cog.knowledge.find_node("henna")
    assert node is not None
    recs = cog.vector.get_all_records(node["collection"])
    assert len(recs) >= 3
    assert {r["metadata"]["source_url"] for r in recs} >= {"https://www.plants.example/henna"}
    stored = " ".join(r["document"] for r in recs)
    assert "Sources:" not in stored
    assert g.find_edge("task_abc", node["id"], "researched")
    assert any(e["relation"] == "cites" for e in g.edges_of(node["id"]))
    assert unreachable(g) == []
    assert set(cog.web.fetches) >= {"https://www.plants.example/henna", "https://culture.example/mehndi"}


def test_researcher_answer_text_is_never_stored_as_fact(cog):
    answer = "Henna was invented on the moon in 1999. See https://www.plants.example/henna"
    cog.learn_from_research("what is henna?", answer, background=False)
    node = cog.knowledge.find_node("henna")
    docs = " ".join(r["document"] for r in cog.vector.get_all_records(node["collection"]))
    assert "moon" not in docs


def test_a_question_with_no_topic_stores_nothing(cog):
    cog.learn_from_research("hi", "Hello! https://www.plants.example/henna", background=False)
    assert cog.graph.get_nodes_by_kind("entity") == []


def test_peter_hands_the_researchers_pages_to_memory():
    from agents.peter import PeterAgent
    peter = PeterAgent.__new__(PeterAgent)
    peter.cognition = MagicMock()
    peter.last_turn_id = "t9"
    researcher = SimpleNamespace(last_tool_calls=[
        {"tool": "web_search", "args": {"query": "henna"}, "success": True},
        {"tool": "fetch_url", "args": {"url": "https://a.example/x"}, "success": True},
        {"tool": "fetch_url", "args": {"url": "https://b.example/y"}, "success": False},
    ])
    peter._learn_from_researcher("what is henna?", "answer", researcher, "task_1")
    kw = peter.cognition.learn_from_research.call_args.kwargs
    assert kw["urls"] == ["https://a.example/x"] and kw["task_id"] == "task_1" and kw["turn_id"] == "t9"


def test_topic_counter_ignores_filler_words():
    from memory.topics import _extract_topic
    assert "whats" not in _extract_topic("whats are some easy to get into hobbies") \
        and "into" not in _extract_topic("whats are some easy to get into hobbies")
    assert "known" not in _extract_topic("what is sri lanka known for")
