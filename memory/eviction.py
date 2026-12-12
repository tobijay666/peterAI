"""Decay-based eviction of conversation memories.

A record's retention fades with time since it was last used and grows with how much it
matters and how often it has been used:

    retention = importance x 0.5 ** (idle_days / half_life_days) x (1 + 0.25 x ln(1 + access_count))

An unpinned record is evicted once it has been idle for at least ``min_idle_days`` and its
retention is below ``threshold``. With the defaults (half-life 30 days, threshold 0.3,
minimum idle 7 days) an ordinary memory (importance 0.5, used once) goes after about four
weeks unused, an important one (0.9) after about eight, a memory used ten times lasts about
six weeks longer than one used once, and a pinned memory never goes.

The old rule needed ALL of: idle > 30 days, used fewer than 2 times and importance < 0.3.
New records start at importance 0.5 with one access, so it matched almost nothing.

Scope: the agent namespaces (Peter's conversation memory, librarian, researcher, ...).
Topic knowledge collections (k_*) and hub copies are pruned per topic by the sleep cycle,
and the entity index follows its topics, so neither is evicted record by record here.

Settings (.env): MEMORY_HALF_LIFE_DAYS (falls back to MEMORY_MAX_AGE_DAYS),
MEMORY_IMPORTANCE_THRESHOLD, MEMORY_MIN_IDLE_DAYS, MEMORY_EVICTION_INTERVAL_HOURS.
"""

import math
import os
import threading
from typing import Any, Dict, Optional

from core.clock import Clock, SystemClock
from core.logger import logger
from memory.graph_store import GraphMemory
from memory.vector_store import MemoryReadError, VectorMemory

_DAY = 86400.0


def _env_float(name: str, default: float, fallback: Optional[str] = None) -> float:
    raw = os.environ.get(name) or (os.environ.get(fallback) if fallback else None)
    try:
        return float(raw) if raw not in (None, "") else default
    except ValueError:
        logger.warning(f"EvictionScheduler: ignoring non-numeric {name}={raw!r}")
        return default


def retention(meta: Dict[str, Any], now: float, half_life_days: float) -> float:
    """How strongly a record should be kept right now (see module docstring)."""
    importance = float(meta.get("importance", 0.5) or 0.0)
    last = float(meta.get("last_accessed") or meta.get("created_at") or now)
    idle_days = max(0.0, (now - last) / _DAY)
    uses = max(0, int(meta.get("access_count", 0) or 0))
    return importance * 0.5 ** (idle_days / max(half_life_days, 1e-6)) * (1.0 + 0.25 * math.log1p(uses))


class EvictionScheduler:
    """Applies the decay eviction policy (by default every 24 hours)."""

    def __init__(
        self,
        vector_store: VectorMemory,
        graph_store: GraphMemory,
        interval_hours: Optional[float] = None,
        max_age_days: Optional[float] = None,
        min_access_count: Optional[int] = None,     # kept for callers; no longer part of the rule
        importance_threshold: Optional[float] = None,
        clock: Optional[Clock] = None,
        min_idle_days: Optional[float] = None,
        half_life_days: Optional[float] = None,
    ):
        self._clock = clock or SystemClock()
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.interval_sec = (interval_hours if interval_hours is not None
                             else _env_float("MEMORY_EVICTION_INTERVAL_HOURS", 24.0)) * 3600.0
        self.half_life_days = (half_life_days if half_life_days is not None
                               else max_age_days if max_age_days is not None
                               else _env_float("MEMORY_HALF_LIFE_DAYS", 30.0, fallback="MEMORY_MAX_AGE_DAYS"))
        self.max_age_days = self.half_life_days     # graph-node prune window (legacy name)
        self.importance_threshold = (importance_threshold if importance_threshold is not None
                                     else _env_float("MEMORY_IMPORTANCE_THRESHOLD", 0.3))
        self.min_idle_days = (min_idle_days if min_idle_days is not None
                              else _env_float("MEMORY_MIN_IDLE_DAYS", 7.0))
        self.min_access_count = min_access_count
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Background loop for the CLI. The first pass waits one interval: eviction must not
        run at start-up, before the nightly cycle has consolidated (FR-14.5)."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="EvictionThread")
        self._thread.start()
        logger.info("EvictionScheduler started.")

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_sec):
            try:
                self.run_eviction()
            except Exception as e:
                logger.error(f"EvictionScheduler: eviction pass failed: {e}")

    def should_evict(self, meta: Dict[str, Any], now: float) -> bool:
        if meta.get("pinned", False) or meta.get("kind") == "skill_trigger":
            return False             # skill hints live and die with their skill
        last = float(meta.get("last_accessed") or meta.get("created_at") or now)
        if (now - last) < self.min_idle_days * _DAY:
            return False
        return retention(meta, now, self.half_life_days) < self.importance_threshold

    def run_eviction(self) -> Dict[str, int]:
        """One pass over the agent namespaces and the legacy graph nodes."""
        logger.info("EvictionScheduler: Running decay eviction cycle...")
        now = self._clock.now()
        total_evicted_vectors = 0
        for ns in self.vector_store.list_namespaces():
            if self.vector_store.is_knowledge_namespace(ns) or ns == self.vector_store.INDEX_NAMESPACE:
                continue
            try:
                records = self.vector_store.get_all_records(ns)
            except MemoryReadError:
                logger.warning(f"EvictionScheduler: skipped unreadable namespace '{ns}'")
                continue
            evict_ids = [r["id"] for r in records if self.should_evict(r.get("metadata") or {}, now)]
            if evict_ids:
                total_evicted_vectors += self.vector_store.prune(ns, evict_ids)

        evicted_graph_nodes = self.graph_store.prune(
            max_age_days=self.max_age_days, min_importance=self.importance_threshold
        )
        logger.info(
            f"EvictionScheduler: Eviction completed. Removed {total_evicted_vectors} vector documents and {evicted_graph_nodes} graph nodes."
        )
        return {"vectors": total_evicted_vectors, "graph_nodes": evicted_graph_nodes}
