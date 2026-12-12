"""Phase P: insight sources, attention budget, quiet hours, digest, feedback, isolation."""
from datetime import datetime, timezone

import pytest
from hypothesis import given, settings, strategies as st

from core.clock import FakeClock
from engine.proactivity import (Insight, InsightStore, ProactivityEngine, from_research_answer, from_sleep_end,
                                AWAY_FOR_DIGEST_S)

NOON = datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc).timestamp()


def make(tmp_path, mode="on", start=NOON, name="u1"):
    clock = FakeClock(start=start)
    store = InsightStore(tmp_path / f"{name}.db", clock=clock)
    sent = []
    eng = ProactivityEngine(name, store, lambda t, **kw: sent.append((t, kw)), lambda: mode, clock=clock,
                            local_time_fn=lambda ts: datetime.fromtimestamp(ts, tz=timezone.utc))
    return eng, clock, sent


def important(i=0):
    return Insight(kind="research_done", severity="important", title=f"Research {i}", body="done",
                   dedupe_key=f"k{i}")


SLEEP = {"type": "sleep_end", "cycle_id": "c1", "report": {
    "cycle_id": "c1", "dry_run": False, "merged": [{"a": 1}], "abstractions": [{"node_id": "abs_1"}],
    "migrated": 6, "pruned": ["x", "y", "z"], "faded": ["ent_old"],
    "researched": [{"topic": "wedding henna", "records": 3, "node_id": "ent_h"}]}}


def test_sleep_report_produces_report_curiosity_and_health():
    kinds = sorted(i.kind for i in from_sleep_end(SLEEP))
    assert kinds == ["curiosity", "memory_health", "sleep_report"]
    rep = [i for i in from_sleep_end(SLEEP) if i.kind == "sleep_report"][0]
    assert "2 groups" in rep.body and "6 memories" in rep.body and "abs_1" in rep.node_ids


def test_dry_run_sleep_is_silent():
    ev = {**SLEEP, "report": {**SLEEP["report"], "dry_run": True}}
    assert from_sleep_end(ev) == []


def test_research_answer_needs_text():
    assert from_research_answer({"type": "research_answer", "question": "", "answer": "x"}) == []
    out = from_research_answer({"type": "research_answer", "question": "q?", "answer": "a", "turn_id": "t"})
    assert out[0].severity == "important"


def test_shadow_mode_stores_nothing(tmp_path):
    eng, _c, sent = make(tmp_path, mode="shadow")
    assert eng.handle_event(SLEEP) == []
    assert eng.store.list() == [] and sent == []


def test_off_mode_does_nothing(tmp_path):
    eng, _c, sent = make(tmp_path, mode="off")
    assert eng.offer(important()) is None and sent == []


def test_dedupe(tmp_path):
    eng, _c, _s = make(tmp_path)
    assert len(eng.handle_event(SLEEP)) == 3
    assert eng.handle_event(SLEEP) == []


def test_budget_one_interruption_per_gap(tmp_path):
    eng, clock, sent = make(tmp_path)
    a, b = eng.offer(important(1)), eng.offer(important(2))
    assert a.delivered == "toast" and b.delivered == "inbox"
    clock.advance(seconds=46 * 60)
    assert eng.offer(important(3)).delivered == "toast"
    assert [kw["deliver"] for t, kw in sent if t == "insight"] == ["toast", "inbox", "toast"]


def test_useful_never_interrupts(tmp_path):
    eng, _c, _s = make(tmp_path)
    ins = Insight(kind="curiosity", severity="useful", title="t", body="b", dedupe_key="u")
    assert eng.offer(ins).delivered == "inbox"


def test_quiet_hours(tmp_path):
    late = datetime(2026, 11, 10, 23, 30, tzinfo=timezone.utc).timestamp()
    eng, _c, _s = make(tmp_path, start=late)
    assert eng.offer(important()).delivered == "inbox"


def test_no_interrupt_while_typing(tmp_path):
    eng, clock, _s = make(tmp_path)
    eng.note_message()
    clock.advance(seconds=60)
    assert eng.offer(important(1)).delivered == "inbox"
    clock.advance(seconds=90)
    assert eng.offer(important(2)).delivered == "toast"


def test_disabled_kind_is_dropped(tmp_path):
    eng, _c, _s = make(tmp_path)
    eng.store.update_settings({"kinds": {"research_done": False}})
    assert eng.offer(important()) is None


def test_feedback_lowers_weight_and_stops_interruptions(tmp_path):
    eng, clock, _s = make(tmp_path)
    for i in range(4):
        ins = eng.offer(important(i))
        eng.feedback(ins.id, useful=False)
        clock.advance(seconds=3600)
    w = eng.store.settings()["weights"]["research_done"]
    assert w == pytest.approx(0.8 ** 4, abs=1e-3)
    assert eng.offer(important(99)).delivered == "inbox"      # weight < 0.5: never interrupts
    for i in range(20):
        eng.feedback(eng.offer(important(100 + i)).id, useful=False)
    assert eng.store.settings()["weights"]["research_done"] >= 0.2


def test_digest_after_long_absence(tmp_path):
    eng, clock, sent = make(tmp_path)
    eng.mark_active()
    clock.advance(seconds=600)
    eng.handle_event(SLEEP)
    clock.advance(seconds=AWAY_FOR_DIGEST_S)
    d = eng.mark_active()
    assert d and d["count"] == 3
    assert any(t == "digest" for t, _ in sent)
    clock.advance(seconds=60)
    assert eng.mark_active() is None          # only once per return


def test_settings_validation(tmp_path):
    eng, _c, _s = make(tmp_path)
    s = eng.store.update_settings({"quiet_start": "25:99", "interrupt_gap_min": -5, "kinds": {"bogus": True}})
    assert s["quiet_start"] == "22:00" and s["interrupt_gap_min"] == 0 and "bogus" not in s["kinds"]


def test_users_are_isolated(tmp_path):
    a, _c, _s = make(tmp_path, name="alice")
    b, _c2, _s2 = make(tmp_path, name="bob")
    a.offer(important())
    assert len(a.store.list()) == 1 and b.store.list() == []


def test_expired_insights_are_hidden(tmp_path):
    eng, clock, _s = make(tmp_path)
    eng.offer(important())
    clock.advance(days=15)
    assert eng.store.list() == []
    assert eng.store.purge_expired() == 1


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.integers(min_value=0, max_value=7200), st.sampled_from(["important", "critical", "useful"])),
                min_size=1, max_size=40))
def test_property_budget_never_exceeded(tmp_path_factory, steps):
    """Whatever arrives, non-critical interruptions are at least gap minutes apart and never in quiet hours."""
    eng, clock, _s = make(tmp_path_factory.mktemp("p"))
    last_toast = None
    for i, (dt, sev) in enumerate(steps):
        clock.advance(seconds=dt)
        ins = eng.offer(Insight(kind="research_done", severity=sev, title=f"t{i}", body="b", dedupe_key=f"p{i}"))
        if ins.delivered == "toast":
            assert not eng.in_quiet_hours(clock.now())
            if sev != "critical" and last_toast is not None:
                assert clock.now() - last_toast >= 45 * 60
            last_toast = clock.now()
            assert sev in ("important", "critical")


# ───────────────────────────── QA fixes ───────────────────────────── #
import threading  # noqa: E402

from engine.proactivity import KINDS, SOURCES  # noqa: E402


def test_quiet_hours_use_the_users_time_zone(tmp_path):
    """Q-14: 17:00 UTC is 22:30 in Colombo (quiet) but not quiet in UTC."""
    clock = FakeClock(start=datetime(2026, 11, 10, 17, 0, tzinfo=timezone.utc).timestamp())
    store = InsightStore(tmp_path / "tz.db", clock=clock)
    eng = ProactivityEngine("tz", store, lambda *a, **k: None, lambda: "on", clock=clock)   # default local time fn
    store.update_settings({"tz": "Asia/Colombo"})
    assert eng.in_quiet_hours(clock.now()) is True
    store.update_settings({"tz": "UTC"})
    assert eng.in_quiet_hours(clock.now()) is False
    store.update_settings({"tz": "Not/AZone"})          # ignored, stays UTC
    assert store.settings()["tz"] == "UTC"


def test_deferred_research_is_not_claimed():
    """Q-28: a deferred (only queued) item produces no 'I researched' claim."""
    ev = {**SLEEP, "report": {**SLEEP["report"], "researched": [
        {"topic": "later topic", "records": 0, "deferred": True},
        {"topic": "wedding henna", "records": 3, "node_id": "ent_h"}]}}
    out = from_sleep_end(ev)
    cur = [i for i in out if i.kind == "curiosity"]
    assert [i.title for i in cur] == ["I looked into “wedding henna”"]
    rep = [i for i in out if i.kind == "sleep_report"][0]
    assert "researched 1 open question" in rep.body and "queued 1 question" in rep.body


def test_every_kind_has_a_source():
    """Q-28: no settings toggle for a kind nothing produces."""
    produced = set()
    for ev in (SLEEP, {"type": "research_answer", "question": "q?", "answer": "a", "turn_id": "t"}):
        produced |= {i.kind for i in SOURCES[ev["type"]](ev)}
    assert set(KINDS) == produced


def test_concurrent_mark_active_gives_one_digest(tmp_path, monkeypatch):
    """Q-33: a socket connect and a chat at the same moment produce exactly one digest."""
    eng, clock, sent = make(tmp_path)
    eng.mark_active()
    eng.store.add(important(1))
    clock.advance(seconds=AWAY_FOR_DIGEST_S + 10)
    real_get = eng.store.get

    def slow_get(k, default=None):
        v = real_get(k, default)
        if k == "last_active":
            import time
            time.sleep(0.05)
        return v
    monkeypatch.setattr(eng.store, "get", slow_get)
    ts = [threading.Thread(target=eng.mark_active) for _ in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert [t for t, _ in sent].count("digest") == 1


def test_concurrent_feedback_and_settings_do_not_lose_updates(tmp_path):
    """Q-33: weight updates and settings patches are atomic read-modify-writes."""
    eng, _c, _s = make(tmp_path)
    ids = [eng.store.add(Insight(kind="curiosity", severity="info", title=f"c{i}", body="b")).id for i in range(5)]
    ts = [threading.Thread(target=eng.feedback, args=(i, False)) for i in ids]
    ts += [threading.Thread(target=eng.store.update_settings, args=({"quiet_start": "21:00"},)) for _ in range(5)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    s = eng.store.settings()
    assert s["weights"]["curiosity"] == round(0.8 ** 5, 4) and s["quiet_start"] == "21:00"


def test_pending_digest_taken_once(tmp_path):
    """Q-09: the digest survives until a client takes it."""
    eng, clock, _sent = make(tmp_path)
    eng.mark_active()
    eng.store.add(important(2))
    clock.advance(seconds=AWAY_FOR_DIGEST_S + 1)
    assert eng.mark_active()["count"] == 1
    assert eng.take_digest()["count"] == 1 and eng.take_digest() is None
