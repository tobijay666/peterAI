"""Knowledge-graph plan, Phase 5: the mind view shows what happens, as it happens, truthfully.

  * near-equal usage shares one rank: a just-learned topic is not drawn as fading next to
    its hub (Sri Lanka at percentile 0 beside Geography at 1)
  * new nodes are drawn at least moderate for their first days
  * research reports every stored fact live (fact_stored), recall reports how strongly each
    topic was activated, and strengthened edges are reported after the traversal
"""
from __future__ import annotations

import pytest

from core.cognition_config import set_cognition_config
from engine.research_pipeline import ResearchPipeline
from memory.cognition import CognitiveMemory
from memory.mind_view import graph_snapshot
from memory.visual_style import display_percentile, tolerant_percentiles
from tests.cognitive.conftest import of_type
from tests.cognitive.fake_web import FakeWeb


def test_near_equal_usage_shares_a_rank():
    p = tolerant_percentiles({"ent_sri_lanka": 0.6929, "abs_geography": 0.693})
    assert p == {"ent_sri_lanka": 0.5, "abs_geography": 0.5}
    p = tolerant_percentiles({"a": 0.1, "b": 0.5, "c": 1.9})
    assert p["a"] < p["b"] < p["c"]


def test_new_nodes_are_drawn_at_least_moderate():
    assert display_percentile(0.0, 10, age_days=0.5) == 0.5
    assert display_percentile(0.0, 10, age_days=30) == 0.0
    assert display_percentile(0.9, 1) == 0.5


@pytest.fixture
def cog(stores):
    vector, graph = stores
    set_cognition_config({"resolver": {"use_llm": False}, "sufficiency": {"use_llm_judge": False}})
    c = CognitiveMemory(vector, graph, async_research=False)
    web = FakeWeb()
    c.research = ResearchPipeline(c.knowledge, router=None, search_fn=web.search, fetch_fn=web.fetch)
    return c


def test_a_freshly_learned_topic_is_visible(cog):
    result, verdict = cog.recall("what is henna?")
    cog.handle_gap("what is henna?", result, verdict)
    snap = graph_snapshot(cog, layout_mode="graph")
    henna = next(n for n in snap["nodes"] if n["id"] == "ent_henna")
    assert henna["tier"] in ("moderate", "high") and henna["style"]["opacity"] >= 0.9
    assert henna["record_count"] > 0
    assert "ent_henna" not in {n["id"] for n in snap["nodes"] if n.get("empty")}


def test_research_reports_each_fact_as_it_is_stored(cog, events):
    result, verdict = cog.recall("what is henna?")
    cog.handle_gap("what is henna?", result, verdict)
    facts = of_type(events, "fact_stored")
    done = of_type(events, "research_done")[-1]
    assert facts and [f["n"] for f in facts] == list(range(1, done["records"] + 1))
    assert all(f["node_id"] == "ent_henna" and f["source"].startswith("https://") for f in facts)
    # every fact event comes after the node exists and before research reports done
    seq = [e["type"] for e in events]
    assert seq.index("node_spawned") < seq.index("fact_stored") < seq.index("research_done")


def test_recall_reports_activation_then_the_edges_it_strengthened(cog, events):
    henna, _ = cog.knowledge.ensure_node("henna")
    cog.knowledge.add_record(henna, "Henna is a plant dye.")
    mehndi, _ = cog.knowledge.ensure_node("mehndi night")
    cog.knowledge.add_record(mehndi, "Henna designs are drawn on the bride at the mehndi night.")
    eid, _ = cog.knowledge.link("ent_henna", "ent_mehndi_night", "related_to")
    cog.recall("henna designs bride")
    trav = of_type(events, "traverse")[-1]
    assert trav["activation"]["ent_henna"] == 1.0 and 0 < trav["activation"]["ent_mehndi_night"] < 1
    seq = [e["type"] for e in events]
    assert seq.index("edges_reinforced") > len(seq) - 1 - seq[::-1].index("traverse")
    assert of_type(events, "edges_reinforced")[-1]["edges"] == [eid]
