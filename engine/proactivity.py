"""Proactivity (phase P): Peter notices things in his own data and offers them.

Design rules (docs: "PeterAI: Voice, Proactivity & 3D Mind Plan"):

* Suggest, never act. An insight carries suggested chat prompts; acting on one
  sends an ordinary chat message through the normal loop and guardrails.
* Only Peter's own data: sleep reports, research follow-ups, curiosity results,
  fading topics. Nothing on the user's machine.
* Everything lands in the Insights inbox. Only important/critical insights may
  interrupt (a toast), and only within the attention budget: one interruption
  per ``interrupt_gap_min`` minutes, never in quiet hours, never within two
  minutes of the user's last message.
* After a long absence the user gets ONE "while you were away" digest instead of
  a stack of toasts.
* ``PROACTIVITY_MODE``: ``off`` does nothing, ``shadow`` only logs what it would
  do, ``on`` stores and delivers.
* "Not useful" feedback multiplies that kind's weight by 0.8 (floor 0.2); a
  kind whose weight drops below 0.5 never interrupts.

Storage: ``insights.db`` (SQLite) next to the user's graph DB. Time comes from
an injectable clock so tests can fast-forward days.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sqlite3
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional
from zoneinfo import ZoneInfo

from core.clock import Clock, SystemClock
from core.logger import logger

# Every kind has a source below (a kind without one would be a dead settings toggle)
KINDS = ("sleep_report", "curiosity", "research_done", "memory_health")
SEVERITIES = ("info", "useful", "important", "critical")
INTERRUPTING = ("important", "critical")

DEFAULT_SETTINGS: Dict[str, Any] = {
    "quiet_start": "22:00",
    "quiet_end": "07:00",
    "interrupt_gap_min": 45,           # 0 = never interrupt
    "tz": "",                          # the user's IANA time zone for quiet hours ("" = server time)
    "kinds": {k: True for k in KINDS},
    "weights": {k: 1.0 for k in KINDS},
}
TYPING_GRACE_S = 120                   # no interruption within 2 min of the last message
AWAY_FOR_DIGEST_S = 4 * 3600           # 4 h away earns a digest on return
INSIGHT_TTL_S = 14 * 86400             # insights expire after two weeks
WEIGHT_FLOOR = 0.2
WEIGHT_STEP = 0.8
INTERRUPT_WEIGHT = 0.5
MAX_TEXT = 600


@dataclass
class Insight:
    kind: str
    severity: str
    title: str
    body: str
    node_ids: List[str] = field(default_factory=list)
    actions: List[Dict[str, str]] = field(default_factory=list)   # [{"label", "prompt"}]
    dedupe_key: str = ""
    id: str = ""
    created_at: float = 0.0
    expires_at: float = 0.0
    read: bool = False
    dismissed: bool = False
    delivered: str = "inbox"            # inbox | toast | digest
    feedback: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _clip(s: Any, n: int = MAX_TEXT) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _parse_hm(v: str, default: str) -> int:
    try:
        h, m = str(v).split(":")
        h, m = int(h), int(m)
        if 0 <= h < 24 and 0 <= m < 60:
            return h * 60 + m
    except Exception:
        pass
    return _parse_hm(default, "00:00") if v != default else 0


class InsightStore:
    """SQLite store for one user's insights, settings and bookkeeping."""

    def __init__(self, db_path: str | Path, clock: Optional[Clock] = None) -> None:
        self.path = Path(db_path).resolve()     # immune to later chdir
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock or SystemClock()
        self._lock = threading.Lock()
        self.rmw_lock = threading.RLock()      # read-modify-write sequences (settings, weights)
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS insights (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, severity TEXT NOT NULL, title TEXT NOT NULL,
                body TEXT NOT NULL, node_ids TEXT NOT NULL DEFAULT '[]', actions TEXT NOT NULL DEFAULT '[]',
                dedupe_key TEXT NOT NULL UNIQUE, created_at REAL NOT NULL, expires_at REAL NOT NULL,
                read INTEGER NOT NULL DEFAULT 0, dismissed INTEGER NOT NULL DEFAULT 0,
                delivered TEXT NOT NULL DEFAULT 'inbox', feedback TEXT)""")
            c.execute("CREATE INDEX IF NOT EXISTS ix_insights_created ON insights(created_at)")
            c.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL)")

    @contextlib.contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        """One short-lived connection: committed on success, rolled back on error, always closed."""
        c = sqlite3.connect(str(self.path), timeout=10)
        c.row_factory = sqlite3.Row
        try:
            with c:
                yield c
        finally:
            c.close()

    # ── key/value ───────────────────────────────────────────── #
    def get(self, k: str, default: Any = None) -> Any:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(row["v"]) if row else default

    def put(self, k: str, v: Any) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO kv(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, json.dumps(v)))

    def settings(self) -> Dict[str, Any]:
        s = self.get("settings", {}) or {}
        out = json.loads(json.dumps(DEFAULT_SETTINGS))
        for k, v in s.items():
            if k in ("kinds", "weights") and isinstance(v, dict):
                out[k].update({kk: vv for kk, vv in v.items() if kk in KINDS})
            elif k in out:
                out[k] = v
        return out

    def update_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self.rmw_lock:
            return self._update_settings(patch)

    def _update_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        cur = self.settings()
        if "tz" in patch and valid_tz(patch["tz"]):
            cur["tz"] = str(patch["tz"])
        if "quiet_start" in patch:
            cur["quiet_start"] = str(patch["quiet_start"])[:5] if _valid_hm(patch["quiet_start"]) else cur["quiet_start"]
        if "quiet_end" in patch:
            cur["quiet_end"] = str(patch["quiet_end"])[:5] if _valid_hm(patch["quiet_end"]) else cur["quiet_end"]
        if "interrupt_gap_min" in patch:
            try:
                cur["interrupt_gap_min"] = max(0, min(24 * 60, int(patch["interrupt_gap_min"])))
            except (TypeError, ValueError):
                pass
        if isinstance(patch.get("kinds"), dict):
            for k, v in patch["kinds"].items():
                if k in KINDS:
                    cur["kinds"][k] = bool(v)
        self.put("settings", cur)
        return cur

    # ── insights ───────────────────────────────────────────── #
    def add(self, ins: Insight) -> Optional[Insight]:
        """Insert; returns None if an insight with the same dedupe key exists."""
        now = self.clock.now()
        ins.created_at = ins.created_at or now
        ins.expires_at = ins.expires_at or now + INSIGHT_TTL_S
        ins.dedupe_key = ins.dedupe_key or hashlib.sha1(f"{ins.kind}|{ins.title}|{ins.body}".encode()).hexdigest()
        ins.id = ins.id or hashlib.sha1(f"{ins.dedupe_key}|{now}".encode()).hexdigest()[:16]
        try:
            with self._lock, self._conn() as c:
                c.execute("""INSERT INTO insights (id, kind, severity, title, body, node_ids, actions, dedupe_key,
                    created_at, expires_at, delivered) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                          (ins.id, ins.kind, ins.severity, ins.title, ins.body, json.dumps(ins.node_ids),
                           json.dumps(ins.actions), ins.dedupe_key, ins.created_at, ins.expires_at, ins.delivered))
        except sqlite3.IntegrityError:
            return None
        return ins

    def set_delivered(self, insight_id: str, how: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE insights SET delivered=? WHERE id=?", (how, insight_id))

    @staticmethod
    def _row(r: sqlite3.Row) -> Insight:
        return Insight(kind=r["kind"], severity=r["severity"], title=r["title"], body=r["body"],
                       node_ids=json.loads(r["node_ids"]), actions=json.loads(r["actions"]), dedupe_key=r["dedupe_key"],
                       id=r["id"], created_at=r["created_at"], expires_at=r["expires_at"], read=bool(r["read"]),
                       dismissed=bool(r["dismissed"]), delivered=r["delivered"], feedback=r["feedback"])

    def list(self, unread_only: bool = False, limit: int = 50, since: Optional[float] = None) -> List[Insight]:
        q = "SELECT * FROM insights WHERE dismissed=0 AND expires_at>?"
        args: List[Any] = [self.clock.now()]
        if unread_only:
            q += " AND read=0"
        if since is not None:
            q += " AND created_at>=?"
            args.append(since)
        q += " ORDER BY created_at DESC LIMIT ?"
        args.append(max(1, min(int(limit), 200)))
        with self._lock, self._conn() as c:
            return [self._row(r) for r in c.execute(q, args).fetchall()]

    def get_insight(self, insight_id: str) -> Optional[Insight]:
        with self._lock, self._conn() as c:
            r = c.execute("SELECT * FROM insights WHERE id=?", (insight_id,)).fetchone()
        return self._row(r) if r else None

    def mark(self, insight_id: str, *, read: Optional[bool] = None, dismissed: Optional[bool] = None,
             feedback: Optional[str] = None) -> bool:
        sets, args = [], []
        if read is not None:
            sets.append("read=?"); args.append(int(read))
        if dismissed is not None:
            sets.append("dismissed=?"); args.append(int(dismissed))
        if feedback is not None:
            sets.append("feedback=?"); args.append(feedback)
        if not sets:
            return False
        args.append(insight_id)
        with self._lock, self._conn() as c:
            return c.execute(f"UPDATE insights SET {', '.join(sets)} WHERE id=?", args).rowcount > 0

    def mark_all_read(self) -> int:
        with self._lock, self._conn() as c:
            return c.execute("UPDATE insights SET read=1 WHERE read=0").rowcount

    def purge_expired(self) -> int:
        with self._lock, self._conn() as c:
            return c.execute("DELETE FROM insights WHERE expires_at<=?", (self.clock.now(),)).rowcount


HM_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _valid_hm(v: Any) -> bool:
    return isinstance(v, str) and bool(HM_RE.match(v))


def valid_tz(v: Any) -> bool:
    """An IANA zone name the server knows ("" means server time)."""
    if v == "":
        return True
    if not isinstance(v, str) or len(v) > 64:
        return False
    try:
        ZoneInfo(v)
        return True
    except Exception:
        return False


# ───────────────────────────────────────────────────────────────── sources #
# Each source turns one mind event into zero or more insights (pure functions,
# so they are easy to test). Text is templated: no LLM call, no cost, no drift.

def from_sleep_end(ev: Dict[str, Any]) -> List[Insight]:
    r = ev.get("report") or {}
    if r.get("dry_run"):
        return []
    out: List[Insight] = []
    merged = len(r.get("merged") or []) + len(r.get("abstractions") or [])
    migrated = int(r.get("migrated") or 0)
    pruned = len(r.get("pruned") or [])
    all_researched = [i for i in (r.get("researched") or []) if isinstance(i, dict)]
    # a deferred item was only queued (no research happened yet): never claim it was researched
    researched = [i for i in all_researched if not i.get("deferred")]
    queued = len(all_researched) - len(researched)
    parts = []
    if merged:
        parts.append(f"organised {merged} group{'s' if merged != 1 else ''} of related notes into topics")
    if migrated:
        parts.append(f"moved {migrated} memories into them")
    if researched:
        parts.append(f"researched {len(researched)} open question{'s' if len(researched) != 1 else ''}")
    if queued:
        parts.append(f"queued {queued} question{'s' if queued != 1 else ''} to research later")
    if pruned:
        parts.append(f"let {pruned} unused topic{'s' if pruned != 1 else ''} fade out")
    if parts:
        body = "While sleeping I " + ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1] + "."
        node_ids = [a.get("node_id") for a in (r.get("abstractions") or []) if isinstance(a, dict) and a.get("node_id")]
        out.append(Insight(kind="sleep_report", severity="useful", title="What I did while sleeping", body=body,
                           node_ids=node_ids[:12],
                           actions=[{"label": "Summarise in chat", "prompt": "What did you learn in your last sleep?"}],
                           dedupe_key=f"sleep:{r.get('cycle_id') or ev.get('cycle_id')}"))
    for item in researched[:3]:
        topic = _clip(item.get("topic") or item.get("question") or "", 120)
        if not topic:
            continue
        n = int(item.get("records") or 0)
        out.append(Insight(kind="curiosity", severity="useful", title=f"I looked into “{topic}”",
                           body=f"Curiosity led me to research this during sleep"
                                + (f" and I stored {n} new fact{'s' if n != 1 else ''}." if n else "."),
                           node_ids=[i for i in [item.get("node_id")] if i],
                           actions=[{"label": "Tell me about it", "prompt": f"What did you find out about {topic}?"}],
                           dedupe_key=f"cur:{r.get('cycle_id')}:{topic.lower()}"))
    faded = r.get("faded") or []
    if faded:
        n = len(faded)
        out.append(Insight(kind="memory_health", severity="info",
                           title=f"{n} topic{'s are' if n != 1 else ' is'} fading",
                           body="These haven't been used in a while and may be forgotten after the grace period. "
                                "Pin anything you want to keep from the mind view.",
                           node_ids=[str(x) for x in faded[:20]],
                           dedupe_key=f"fade:{r.get('cycle_id')}"))
    return out


def from_research_answer(ev: Dict[str, Any]) -> List[Insight]:
    q = _clip(ev.get("question"), 160)
    a = _clip(ev.get("answer"), 400)
    if not q or not a:
        return []
    return [Insight(kind="research_done", severity="important", title="I finished researching your question",
                    body=f"“{q}”: {a}",
                    actions=[{"label": "Discuss in chat", "prompt": f"Tell me more about: {q}"}],
                    dedupe_key=f"ra:{ev.get('turn_id')}:{hashlib.sha1(q.encode()).hexdigest()[:8]}")]


SOURCES: Dict[str, Callable[[Dict[str, Any]], List[Insight]]] = {
    "sleep_end": from_sleep_end,
    "research_answer": from_research_answer,
}


# ───────────────────────────────────────────────────────────────── engine #

class ProactivityEngine:
    """Per-user decision maker: store, budget, deliver."""

    def __init__(self, user_id: str, store: InsightStore, emit_fn: Callable[..., None],
                 mode_fn: Callable[[], str], clock: Optional[Clock] = None,
                 local_time_fn: Optional[Callable[[float], datetime]] = None) -> None:
        self.user_id = user_id
        self.store = store
        self._emit = emit_fn
        self._mode = mode_fn
        self.clock = clock or store.clock
        self._local = local_time_fn or self._user_local_time
        self._lock = threading.Lock()

    def _user_local_time(self, ts: float) -> datetime:
        """Wall-clock time in the user's own zone (settings.tz), else server time."""
        tz = str(self.store.settings().get("tz") or "")
        if tz:
            try:
                return datetime.fromtimestamp(ts, ZoneInfo(tz))
            except Exception:
                pass
        return datetime.fromtimestamp(ts)

    # bookkeeping kept in the store so it survives restarts
    def mark_active(self) -> Optional[Dict[str, Any]]:
        """The user did something. Returns the digest if they were away long enough.

        Atomic (a socket connect and a chat at the same moment produce ONE digest).
        The digest is also kept as ``pending_digest`` until the client takes it
        (GET /api/insights/digest), so it is not lost if no view was listening.
        """
        with self._lock:
            now = self.clock.now()
            last = self.store.get("last_active")
            self.store.put("last_active", now)
            if last is None or now - float(last) < AWAY_FOR_DIGEST_S or self._mode() != "on":
                return None
            items = [i for i in self.store.list(unread_only=True, limit=50, since=float(last))]
            if not items:
                return None
            digest = {"since": float(last), "count": len(items),
                      "titles": [i.title for i in items[:5]], "ids": [i.id for i in items]}
            self.store.put("pending_digest", digest)
        self._emit("digest", user_id=self.user_id, **digest)
        return digest

    def take_digest(self) -> Optional[Dict[str, Any]]:
        """The pending digest, once (cleared when taken)."""
        with self._lock:
            d = self.store.get("pending_digest")
            if d:
                self.store.put("pending_digest", None)
            return d or None

    def in_quiet_hours(self, ts: float) -> bool:
        s = self.store.settings()
        start, end = _parse_hm(s["quiet_start"], "22:00"), _parse_hm(s["quiet_end"], "07:00")
        lt = self._local(ts)
        m = lt.hour * 60 + lt.minute
        if start == end:
            return False
        return start <= m < end if start < end else (m >= start or m < end)

    def may_interrupt(self, ins: Insight) -> bool:
        s = self.store.settings()
        now = self.clock.now()
        gap = int(s.get("interrupt_gap_min", 45))
        if ins.severity not in INTERRUPTING or gap <= 0:
            return False
        if float(s["weights"].get(ins.kind, 1.0)) < INTERRUPT_WEIGHT:
            return False
        if self.in_quiet_hours(now):
            return False
        last_msg = self.store.get("last_message")
        if last_msg is not None and now - float(last_msg) < TYPING_GRACE_S:
            return False
        last_int = self.store.get("last_interrupt")
        if ins.severity != "critical" and last_int is not None and now - float(last_int) < gap * 60:
            return False
        return True

    def note_message(self) -> None:
        self.store.put("last_message", self.clock.now())

    def handle_event(self, ev: Dict[str, Any]) -> List[Insight]:
        src = SOURCES.get(str(ev.get("type")))
        if src is None:
            return []
        try:
            candidates = src(ev)
        except Exception as e:
            logger.warning(f"[proactivity] source {ev.get('type')} failed: {e}")
            return []
        return [i for i in (self.offer(c) for c in candidates) if i is not None]

    def offer(self, ins: Insight) -> Optional[Insight]:
        mode = self._mode()
        if mode == "off":
            return None
        settings = self.store.settings()
        if not settings["kinds"].get(ins.kind, True):
            return None
        if ins.severity not in SEVERITIES:
            ins.severity = "info"
        ins.title, ins.body = _clip(ins.title, 140), _clip(ins.body)
        if mode == "shadow":
            logger.info(f"[proactivity:shadow] user={self.user_id} would offer {ins.kind}/{ins.severity}: {ins.title}")
            return None
        with self._lock:
            stored = self.store.add(ins)
            if stored is None:
                return None
            how = "toast" if self.may_interrupt(stored) else "inbox"
            if how == "toast":
                self.store.put("last_interrupt", self.clock.now())
                self.store.set_delivered(stored.id, how)
            stored.delivered = how
        self._emit("insight", user_id=self.user_id, deliver=how, **{k: v for k, v in stored.to_dict().items()
                                                                     if k not in ("dedupe_key", "delivered")})
        return stored

    def feedback(self, insight_id: str, useful: bool) -> bool:
        ins = self.store.get_insight(insight_id)
        if ins is None:
            return False
        self.store.mark(insight_id, feedback="useful" if useful else "not_useful", read=True)
        if not useful:
            with self.store.rmw_lock:
                s = self.store.settings()
                w = max(WEIGHT_FLOOR, float(s["weights"].get(ins.kind, 1.0)) * WEIGHT_STEP)
                s["weights"][ins.kind] = round(w, 4)
                self.store.put("settings", s)
        return True


# ───────────────────────────────────────────────────────────── registry #

_engines: Dict[str, ProactivityEngine] = {}
_reg_lock = threading.Lock()
_subscribed = False


def _default_emit(event_type: str, **kw: Any) -> None:
    from core.events import emit
    emit(event_type, **kw)


def insights_db_path(user_ctx: Any) -> Path:
    return Path(user_ctx.graph_db_path).parent / "insights.db"


def engine_for(user_ctx: Any) -> ProactivityEngine:
    """The user's engine (created on first use)."""
    from core import features
    uid = user_ctx.user_id
    with _reg_lock:
        eng = _engines.get(uid)
        if eng is None:
            eng = ProactivityEngine(uid, InsightStore(insights_db_path(user_ctx)), _default_emit,
                                    features.proactivity_mode)
            _engines[uid] = eng
        return eng


def subscribe_to_events() -> None:
    """Route mind events to the right user's engine (called once at server start)."""
    global _subscribed
    if _subscribed:
        return
    from core.events import event_bus
    from core.user_context import web_context

    def handler(_topic: str, payload: Dict[str, Any]) -> None:
        uid = payload.get("user_id")
        if not uid or uid == "local":
            return
        try:
            engine_for(web_context(uid)).handle_event(payload)
        except Exception as e:
            logger.warning(f"[proactivity] event handling failed: {e}")

    for t in SOURCES:
        event_bus.subscribe(f"mind.{t}", handler)
    _subscribed = True


def prune_engines(keep: Any) -> int:
    """Drop cached engines of users not in ``keep`` (state lives in SQLite; an engine
    is recreated on demand). Called by the Peter pool's reaper."""
    keep = set(keep)
    with _reg_lock:
        gone = [uid for uid in _engines if uid not in keep]
        for uid in gone:
            _engines.pop(uid, None)
    return len(gone)


def reset_registry() -> None:
    """Tests only."""
    with _reg_lock:
        _engines.clear()
