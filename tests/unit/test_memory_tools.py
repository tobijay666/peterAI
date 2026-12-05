"""Unit tests for MemoryTools (vector, graph, and skill tools)."""

import json
import pytest
from core.clock import FakeClock
from core.guardrails import GuardrailManager
from memory.graph_store import GraphMemory
from memory.skills import SkillStore
from memory.vector_store import VectorMemory
from tests.fakes.word_embedder import WordHashEmbedder
from tools.memory_tools import AGENT_LINKABLE, TOOL_SCHEMAS, MemoryTools, init_memory_tools, register_memory_tools


@pytest.fixture
def mem_env(tmp_path):
    clock = FakeClock(start=1_000_000.0)
    vector = VectorMemory(
        persist_directory=str(tmp_path / "chroma"),
        clock=clock,
        user_id="test_user",
        embedding_function=WordHashEmbedder(),
    )
    graph = GraphMemory(database_path=str(tmp_path / "graph.db"), clock=clock, user_id="test_user")
    skills = SkillStore(graph=graph, clock=clock)
    tools = init_memory_tools(vector, graph, skill_store=skills)
    yield tools, vector, graph, skills
    graph.close()


def test_memory_store_recall_pin_and_prune(mem_env):
    tools, vector, _, _ = mem_env

    # Empty recall
    empty = tools.memory_recall("peter", "anything")
    assert empty.success is True
    assert "No matching memories found" in empty.output

    # Rejects direct writes to entity index
    idx_err = tools.memory_store(VectorMemory.INDEX_NAMESPACE, "blocked")
    assert idx_err.success is False
    assert "entity index" in idx_err.error

    # Store and recall
    res1 = tools.memory_store("peter", "FastAPI server runs on port 8000", importance=0.8, kind="finding", tags="api")
    res2 = tools.memory_store("peter", "Temporary debug note", importance=0.3)
    assert res1.success is True
    assert res2.success is True

    recalled = tools.memory_recall("peter", "FastAPI port", n_results=5)
    assert recalled.success is True
    assert "FastAPI server runs on port 8000" in recalled.output

    records = vector.get_all_records("peter")
    id_fastapi = next(r["id"] for r in records if "FastAPI" in r["document"])
    id_temp = next(r["id"] for r in records if "Temporary" in r["document"])

    # Pin FastAPI record, prune both -> only unpinned record is pruned
    pin_ok = tools.memory_pin("peter", id_fastapi, pinned=True)
    assert pin_ok.success is True
    assert "pinned" in pin_ok.output

    prune_res = tools.memory_prune("peter", [id_fastapi, id_temp])
    assert prune_res.success is True
    assert "Pruned 1 unpinned" in prune_res.output
    assert vector.count("peter") == 1

    # Unpin and missing pin
    assert tools.memory_pin("peter", id_fastapi, pinned=False).success is True
    assert tools.memory_pin("peter", "nonexistent-id", pinned=True).success is False


def test_graph_link_and_graph_query(mem_env):
    tools, _, graph, _ = mem_env

    n1 = graph.upsert_node("task_1", kind="task", label="Build API")
    n2 = graph.upsert_node("art_1", kind="artifact", label="api.py")

    # Validation checks
    assert tools.graph_link(n1, n1, "produced").success is False
    assert tools.graph_link(n1, "missing_node", "produced").success is False
    assert tools.graph_link(n1, n2, "has_subject").success is False
    assert tools.graph_link(n1, n2, "not_a_relation").success is False

    # Valid link using an AGENT_LINKABLE relation
    rel = "produced" if "produced" in AGENT_LINKABLE else next(iter(AGENT_LINKABLE))
    linked = tools.graph_link(n1, n2, rel)
    assert linked.success is True
    assert "Linked graph nodes" in linked.output

    # Duplicate link reports Already linked
    linked_again = tools.graph_link(n1, n2, rel)
    assert linked_again.success is True
    assert "Already linked" in linked_again.output

    # Query connected neighbors and isolated node
    q_res = tools.graph_query(n1, max_depth=2)
    assert q_res.success is True
    assert "api.py" in q_res.output

    n_iso = graph.upsert_node("task_iso", kind="task", label="Isolated")
    q_iso = tools.graph_query(n_iso)
    assert q_iso.success is True
    assert "No connected graph nodes found" in q_iso.output


def test_skill_tools_and_librarian_permission(mem_env):
    tools, _, _, skills = mem_env

    assert "No active skills found" in tools.skill_list("active").output
    assert tools.skill_get("skill_missing").success is False

    skill_id = skills.create_candidate(
        trigger="research python asyncio",
        plan_template=[{"agent": "researcher", "tool": "web_search"}],
        source_task_ids=["task_src_1"],
    )
    assert skills.evaluate_promotion(skill_id, {"uses": 5, "successes": 5}) is True

    listed = tools.skill_list("active")
    assert listed.success is True
    assert skill_id in listed.output

    got = tools.skill_get(skill_id)
    assert got.success is True
    assert json.loads(got.output)["skill_id"] == skill_id

    # Only librarian may deprecate skills
    denied = tools.skill_deprecate(skill_id, reason="outdated", _caller_agent="peter")
    assert denied.success is False
    assert "Permission denied" in denied.error

    allowed = tools.skill_deprecate(skill_id, reason="outdated", _caller_agent="librarian")
    assert allowed.success is True
    assert "deprecated successfully" in allowed.output


def test_register_memory_tools_binds_to_registry(mem_env, guardrails):
    from tools.registry import ToolRegistry

    tools, _, _, _ = mem_env
    reg = ToolRegistry(guardrails=guardrails)
    register_memory_tools(reg, tools, names=["memory_store", "memory_recall"])

    assert set(reg.tools.keys()) == {"memory_store", "memory_recall"}
    assert len(reg.get_schemas(list(TOOL_SCHEMAS.keys()))) == 2
    assert reg.dispatch("memory_store", {"namespace": "peter", "text": "Registry bound check"}).success is True
    assert "Registry bound check" in reg.dispatch(
        "memory_recall", {"namespace": "peter", "query": "Registry bound"}
    ).output
