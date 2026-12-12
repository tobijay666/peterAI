"""Phase 4 - the learning loop closes: skills are offered, used, judged on real outcomes,
promoted or retired; failed turns teach nothing; sleep stops re-researching dead ends."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from agents.base import MSG_ROUTING_ERROR, MSG_STEP_LIMIT, is_canned_reply
from core.user_context import web_context
from memory.outcomes import OutcomeLedger
from memory.skills import SkillStore
from tests.cognitive.conftest import DAY


# ------------------------------------------------------------------ failed turns teach nothing

def test_canned_replies_are_recognised():
    assert is_canned_reply(MSG_ROUTING_ERROR) and is_canned_reply("  " + MSG_STEP_LIMIT + "\n")
    assert not is_canned_reply("Henna is a plant dye.")


def test_learning_ignores_a_failed_turns_reply(stores):
    from server.learning import LearningService
    vector, graph = stores
    peter = SimpleNamespace(vector=vector, graph=graph, record_turns=True, cognition=None)
    LearningService(web_context("u-test", "T"), peter).on_turn("what is henna?", MSG_ROUTING_ERROR, "t1")
    assert vector.get_all_records("peter") == []


def test_chat_records_the_real_outcome_with_skill_and_memories(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from memory.graph_store import GraphMemory
    from server.app import create_app
    from server.auth import create_access_token
    from server.routes import chat_routes

    learned = []
    replies = iter(["Henna is a plant dye.", MSG_ROUTING_ERROR])

    class FakePeter:
        last_turn_id = None
        last_recall = SimpleNamespace(skill_id="skill-1", memory_ids=["m1", "m2"])

        def run(self, user_input, **kw):
            return next(replies)

    learning = SimpleNamespace(on_turn=lambda *a: learned.append(a))
    monkeypatch.setattr(chat_routes.pool, "get_or_create", lambda user: (FakePeter(), None, None, learning))
    client = TestClient(create_app())
    hdr = {"Authorization": f"Bearer {create_access_token('loop-user', 'Loop')}"}
    ok = client.post("/api/chat", json={"message": "what is henna?"}, headers=hdr).json()
    bad = client.post("/api/chat", json={"message": "and saree?"}, headers=hdr).json()

    db = web_context("loop-user", "Loop").graph_db_path
    GraphMemory(str(db)).close()                          # make sure the schema exists
    ledger = OutcomeLedger(str(db))
    good, failed = ledger.get_task_outcomes(ok["task_id"])[0], ledger.get_task_outcomes(bad["task_id"])[0]
    assert (good["status"], good["skill_id"]) == ("success", "skill-1")
    assert sorted(ledger.get_cited_memory_ids(ok["task_id"])) == ["m1", "m2"]
    assert failed["status"] == "failure"                  # every turn used to be logged "success"
    assert len(learned) == 1                              # the failed reply was not learned


# ------------------------------------------------------------------ skills are offered, judged, promoted, retired

def _record(ledger, skill_id, status):
    ledger.record(task_id=str(uuid.uuid4()), level="task", agent="peter", status=status, skill_id=skill_id)


def test_skill_is_offered_used_promoted_and_retired(stores, guardrails, clock):
    from engine.evolution import EvolutionCoordinator
    from memory.recall import ContextBuilder
    vector, graph = stores
    skills = SkillStore(graph)
    sid = skills.create_candidate("help with kandyan dancing", [{"step": "answer"}], ["t0"], created_by="test")
    skills.sync_trigger_records(vector)

    # 1. Offered: recall finds the candidate's trigger and puts it in the prompt
    ctx = ContextBuilder(vector, graph, skill_min_similarity=0.3).build("can you help with kandyan dancing steps")
    assert ctx.skill_id == sid and "[SKILL HINTS]" in ctx.memory_text

    ledger = OutcomeLedger(str(graph.db_path), clock=clock)
    coord = EvolutionCoordinator(vector=vector, graph=graph, router=None, guardrails=guardrails, ledger=ledger,
                                 skill_store=skills, mode="active", clock=clock)

    # 2. Used successfully three times -> promoted, hint kept
    for _ in range(3):
        _record(ledger, sid, "success")
    act = coord._run_skill_maintenance(is_shadow=False)
    assert act["promoted"] == [sid] and skills.get_skill(sid)["status"] == "active"
    hints = vector.get_where("peter", {"kind": "skill_trigger"})
    assert [h["metadata"]["skill_id"] for h in hints] == [sid]

    # 3. Then it keeps failing -> retired, and its hint is removed
    for _ in range(6):
        _record(ledger, sid, "failure")
    act = coord._run_skill_maintenance(is_shadow=False)
    assert act["deprecated"] == [sid]
    assert vector.get_where("peter", {"kind": "skill_trigger"}) == []


def test_skill_hints_are_not_evicted(stores, clock):
    from memory.eviction import EvictionScheduler
    vector, graph = stores
    skills = SkillStore(graph)
    skills.create_candidate("help with batik", [{"step": "answer"}], ["t0"], created_by="test")
    skills.sync_trigger_records(vector)
    clock.advance(days=365)
    EvictionScheduler(vector, graph, clock=clock).run_eviction()
    assert len(vector.get_where("peter", {"kind": "skill_trigger"})) == 1


def test_consolidation_proposes_a_skill_from_repeated_successful_tasks(stores, clock, guardrails):
    from memory.consolidation import ConsolidationPass

    class Router:
        def complete(self, messages, **kw):
            return {"content": "Sir Anton often asks for Kandyan dancing practice routines."}

    vector, graph = stores
    ledger = OutcomeLedger(str(graph.db_path), clock=clock)
    for i in range(3):
        tid = f"task-{i}"
        vector.store("peter", f"User asked: kandyan dancing practice routine number {i}\nPeter replied: Step one ...",
                     extra_metadata={"trust": "user", "task_id": tid})
        ledger.record(task_id=tid, level="task", agent="peter", status="success")
    clock.advance(days=2)
    report = ConsolidationPass(vector, graph, Router(), guardrails, {"similarity_threshold": 0.5}, clock=clock).run()
    assert report.skill_candidates_created == 1          # the counter was never incremented before
    skill = SkillStore(graph).list_skills()[0]
    assert "dancing" in skill["trigger"] and skill["created_by"] == "consolidation"
    assert len(vector.get_where("peter", {"kind": "skill_trigger"})) == 1


# ------------------------------------------------------------------ no handler leak per sleep cycle

def test_building_coordinators_does_not_leak_event_handlers(stores, guardrails):
    from core.events import event_bus
    from engine.evolution import EvolutionCoordinator
    vector, graph = stores
    before = len(event_bus._subscribers.get("task.compiled", []))
    for _ in range(5):
        EvolutionCoordinator(vector=vector, graph=graph, router=None, guardrails=guardrails,
                             ledger=OutcomeLedger(str(graph.db_path)), skill_store=SkillStore(graph), mode="active")
    assert len(event_bus._subscribers.get("task.compiled", [])) == before
    c = EvolutionCoordinator(vector=vector, graph=graph, router=None, guardrails=guardrails,
                             ledger=OutcomeLedger(str(graph.db_path)), skill_store=SkillStore(graph), mode="off",
                             interval_hours=1000)
    c.start()
    assert len(event_bus._subscribers.get("task.compiled", [])) == before + 1
    c.stop()
    assert len(event_bus._subscribers.get("task.compiled", [])) == before


# ------------------------------------------------------------------ sleep stops re-researching dead ends

def test_thin_topics_are_researched_weekly_at_most_and_given_up_after_three_misses(stores, clock):
    from memory.cognition import CognitiveMemory
    vector, graph = stores
    cog = CognitiveMemory(vector, graph, router=None, async_research=False)
    calls = []

    class NoFacts:
        def research(self, topic, **kw):
            calls.append(topic)
            return SimpleNamespace(records_stored=0, deferred=False)

    cog.research = NoFacts()
    node, _ = cog.knowledge.ensure_node("Obscure topic")
    for day in range(40):                                  # one sleep a day for 40 days
        cog.fill_node(graph.get_node(node["id"]))
        clock.advance(days=1)
    assert len(calls) == 3                                 # day 0, 7, 14 - then given up (was 40)


def test_old_open_questions_expire(stores, clock):
    from engine.curiosity import CuriosityEngine
    from memory.cognition import CognitiveMemory
    vector, graph = stores
    cog = CognitiveMemory(vector, graph, router=None, async_research=False)
    cur = CuriosityEngine(cog.knowledge, resolver=cog.resolver, router=None)
    cur.add("why is the sky blue?")
    clock.advance(days=31)
    cur.add("what is batik?")
    cur.expire_old()
    assert [it["question"] for it in cur.list("pending")] == ["what is batik?"]
