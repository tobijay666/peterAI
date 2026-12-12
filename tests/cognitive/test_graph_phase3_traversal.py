"""Knowledge-graph plan, Phase 3: Peter traverses his graph.

  * spreading activation: from the matched topic over stored edges for two hops, the
    activation falling per hop and with weaker edges; each reached topic's vectors searched
  * strongest edges are followed first
  * edges that carried useful activation get stronger; the boost fades without use
  * no topic by name: recall walks down from Peter (subject -> topic) by meaning
  * memory_explore lets Peter walk the graph himself
"""
from __future__ import annotations

import pytest

from core.cognition_config import set_cognition_config
from memory.cognition import CognitiveMemory
from memory.hierarchy import SELF_ID
from tests.cognitive.conftest import of_type


@pytest.fixture
def cog(stores):
    vector, graph = stores
    set_cognition_config({"resolver": {"use_llm": False}, "sufficiency": {"use_llm_judge": False}})
    return CognitiveMemory(vector, graph, async_research=False)


def topic(cog, label, *facts, kind="entity"):
    n, _ = cog.knowledge.ensure_node(label, kind=kind)
    for f in facts:
        cog.knowledge.add_record(n, f)
    return cog.graph.get_node(n["id"])


def test_activation_spreads_two_hops_and_fades(cog):
    topic(cog, "henna", "Henna is a plant dye used at weddings.")
    topic(cog, "mehndi night", "A mehndi night is held before the wedding with henna designs.")
    topic(cog, "poruwa", "The poruwa ceremony is a Sinhalese wedding ritual on a wooden platform.")
    cog.knowledge.link("ent_henna", "ent_mehndi_night", "related_to")
    cog.knowledge.link("ent_mehndi_night", "ent_poruwa", "related_to")
    result, _ = cog.recall("henna")
    act = result.activation
    assert act["ent_henna"] == 1.0
    assert 0 < act["ent_poruwa"] < act["ent_mehndi_night"] < 1.0          # two hops, fading
    assert any(h["node_id"] == "ent_poruwa" for h in result.hits)           # its facts were reached
    assert result.path.index("ent_mehndi_night") < result.path.index("ent_poruwa")


def test_strongest_edge_is_followed_first(cog):
    set_cognition_config({"resolver": {"use_llm": False}, "sufficiency": {"use_llm_judge": False},
                          "recall": {"max_neighbours": 1}})
    topic(cog, "henna", "Henna is a plant dye.")
    topic(cog, "weak peer", "Something else entirely.")
    topic(cog, "strong peer", "Henna dye designs at weddings.")
    e_weak, _ = cog.knowledge.link("ent_henna", "ent_weak_peer", "related_to")
    e_strong, _ = cog.knowledge.link("ent_henna", "ent_strong_peer", "related_to")
    cog.graph.update_edge_data(e_weak, weight=0.1)
    cog.graph.update_edge_data(e_strong, weight=0.9)
    result, _ = cog.recall("henna")
    assert "ent_strong_peer" in result.activation and "ent_weak_peer" not in result.activation


def test_used_edges_get_stronger_and_fade_without_use(cog, clock, events):
    topic(cog, "henna", "Henna is a plant dye.")
    topic(cog, "mehndi night", "Henna designs are drawn on the bride at the mehndi night.")
    eid, _ = cog.knowledge.link("ent_henna", "ent_mehndi_night", "related_to")
    gr = cog.graph_recall
    before = gr.edge_strength(cog.graph.get_edge(eid))
    for _ in range(3):
        result, _ = cog.recall("henna designs bride")
        assert eid in result.reinforced
    e = cog.graph.get_edge(eid)
    assert e["data"]["uses"] == 3
    strong = gr.edge_strength(e)
    assert strong > before
    assert of_type(events, "edges_reinforced")
    clock.advance(days=90)                                                   # three half-lives unused
    assert before < gr.edge_strength(cog.graph.get_edge(eid)) < strong


def test_recall_does_not_reinforce_when_only_looking(cog):
    topic(cog, "henna", "Henna is a plant dye.")
    topic(cog, "mehndi night", "Henna designs are drawn on the bride at the mehndi night.")
    eid, _ = cog.knowledge.link("ent_henna", "ent_mehndi_night", "related_to")
    cog.recall("henna designs bride", touch=False)
    assert not (cog.graph.get_edge(eid)["data"] or {}).get("uses")


def test_no_topic_by_name_walks_down_from_peter(cog):
    culture = topic(cog, "Culture", kind="abstraction")
    cog.hierarchy.mark_subject(culture)
    t = topic(cog, "poruwa ceremony", "The poruwa ceremony is a Sinhalese wedding ritual on a wooden platform.")
    cog.knowledge.link(culture["id"], t["id"], "abstracts")
    result, _ = cog.recall("sinhalese wedding ritual platform")
    assert result.matched_nodes and result.matched_nodes[0]["id"] == t["id"]
    assert result.route[0] == culture["id"] and result.route[-1] == t["id"]
    assert cog.graph.find_edge(SELF_ID, culture["id"], "has_subject")


def test_memory_explore_tool_walks_the_graph(cog):
    from tools.memory_tools import MemoryTools
    culture = topic(cog, "Culture", kind="abstraction")
    cog.hierarchy.mark_subject(culture)
    henna = topic(cog, "henna", "Henna is a plant dye used at weddings.")
    cog.knowledge.link(culture["id"], henna["id"], "abstracts")
    tools = MemoryTools(cog.vector, cog.graph, knowledge=cog.knowledge)
    tools.cognition = cog
    out = tools.memory_explore("what is henna?").output
    assert "Route: Peter -> Culture -> henna" in out
    assert "Henna is a plant dye" in out
    gap = tools.memory_explore("who is basil hallward?").output
    assert "Not in memory yet" in gap
