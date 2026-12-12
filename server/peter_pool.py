"""
Per-user PeterAgent cache.

Keeps one bootstrapped Peter per active user so the heavy bootstrap
(Chroma, SQLite, embedder load) only runs once per session.

Idle entries are evicted after IDLE_TIMEOUT_S seconds (default 30 min).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

from core.logger import logger
from core.user_context import UserContext

IDLE_TIMEOUT_S: int = 1800  # 30 minutes


@dataclass
class _Entry:
    peter: Any
    tts: Any
    guardrails: Any
    eviction: Any
    worker_pool: Any
    router: Any
    learning: Any  # LearningService
    last_used: float = field(default_factory=time.monotonic)

    def touch(self) -> None:
        self.last_used = time.monotonic()


class PeterPool:
    """Thread-safe cache of one Peter instance per user_id."""

    def __init__(self, idle_timeout_s: int = IDLE_TIMEOUT_S) -> None:
        self._pool: Dict[str, _Entry] = {}
        self._lock = threading.Lock()
        self._idle_timeout = idle_timeout_s
        self._turn_locks: Dict[str, threading.Lock] = {}
        # One bootstrap per user at a time: two requests arriving together for a new user
        # used to start two Peters (two clients, schedulers and listeners on one memory).
        self._boot_locks: Dict[str, threading.Lock] = {}
        self._reaper = threading.Thread(target=self._reap_loop, daemon=True)
        self._reaper.start()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_or_create(self, ctx: UserContext) -> Tuple[Any, Any, Any, Any]:
        """Returns (peter, guardrails, router, learning) for the given user context.

        Creates a new Peter instance on the first call for each user_id.
        Subsequent calls return the cached instance and reset the idle timer.
        """
        uid = ctx.user_id
        with self._lock:
            entry = self._pool.get(uid)
            if entry is not None:
                entry.touch()
                logger.debug(f"PeterPool: Cache hit for user '{uid}'.")
                return entry.peter, entry.guardrails, entry.router, entry.learning
            boot_lock = self._boot_locks.setdefault(uid, threading.Lock())

        with boot_lock:
            with self._lock:                       # another request may have finished it meanwhile
                entry = self._pool.get(uid)
                if entry is not None:
                    entry.touch()
                    return entry.peter, entry.guardrails, entry.router, entry.learning
            return self._bootstrap(ctx)

    def _bootstrap(self, ctx: UserContext) -> Tuple[Any, Any, Any, Any]:
        uid = ctx.user_id
        # Bootstrap outside the pool lock (it can take a few seconds)
        logger.info(f"PeterPool: Creating Peter for user '{uid}'.")
        from peter import bootstrap_for_user  # import here to avoid circular
        peter, tts, guardrails, eviction, worker_pool, router = bootstrap_for_user(ctx)
        from server.learning import LearningService
        learning = LearningService(ctx, peter)
        # Short-term context: the last few exchanges (from the saved history, so a restart
        # or a new sign-in does not lose the thread of the conversation)
        try:
            from server.chat_store import store_for
            chats = store_for(ctx)
            peter.conversation_provider = lambda: chats.recent_turns(6)
        except Exception as e:
            logger.warning(f"PeterPool: chat history unavailable for '{uid}': {e}")

        entry = _Entry(
            peter=peter, tts=tts, guardrails=guardrails,
            eviction=eviction, worker_pool=worker_pool, router=router,
            learning=learning,
        )
        with self._lock:
            # Another thread might have created an entry while we were outside
            existing = self._pool.get(uid)
            if existing:
                # Shut down the one we just created and use the existing one
                try:
                    worker_pool.stop()
                    eviction.stop()
                except Exception:
                    pass
                existing.touch()
                return existing.peter, existing.guardrails, existing.router, existing.learning
            self._pool[uid] = entry

        return peter, guardrails, router, learning

    def turn_lock(self, user_id: str) -> threading.Lock:
        """One conversational turn at a time per user (chat and voice share it)."""
        with self._lock:
            lk = self._turn_locks.get(user_id)
            if lk is None:
                lk = self._turn_locks[user_id] = threading.Lock()
            return lk

    def peek(self, user_id: str) -> Any:
        """The user's Peter if already bootstrapped, else None (never bootstraps)."""
        with self._lock:
            e = self._pool.get(user_id)
            return e.peter if e else None

    def active_user_ids(self) -> list:
        with self._lock:
            return list(self._pool.keys())

    def evict(self, user_id: str) -> None:
        """Immediately evicts and shuts down a user's Peter instance."""
        with self._lock:
            entry = self._pool.pop(user_id, None)
        if entry:
            self._shutdown(user_id, entry)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _reap_loop(self) -> None:
        while True:
            time.sleep(60)
            try:
                self.reap_once()
            except Exception as e:
                logger.warning(f"PeterPool: reaper error: {e}")

    def reap_once(self, now: float | None = None) -> list:
        """Evict idle users and prune per-user bookkeeping. Returns evicted user ids."""
        now = time.monotonic() if now is None else now
        evicted = []
        with self._lock:
            for uid, entry in list(self._pool.items()):
                if now - entry.last_used > self._idle_timeout:
                    evicted.append((uid, self._pool.pop(uid)))
            # turn locks of users without a Peter that nobody holds
            for uid in [u for u, lk in self._turn_locks.items() if u not in self._pool and not lk.locked()]:
                self._turn_locks.pop(uid, None)
            boot_locks = getattr(self, "_boot_locks", {})
            for uid in [u for u, lk in boot_locks.items() if u not in self._pool and not lk.locked()]:
                boot_locks.pop(uid, None)
            active = set(self._pool)
        for uid, entry in evicted:
            # stop its worker threads and eviction scheduler, or they leak per evicted user
            self._shutdown(uid, entry)
            logger.info(f"PeterPool: Evicted idle session for user '{uid}'.")
        try:
            from engine.proactivity import prune_engines
            from server.ws import _subscribers
            prune_engines(active | set(_subscribers))
        except Exception:
            pass
        return [uid for uid, _ in evicted]

    def _shutdown(self, uid: str, entry: _Entry) -> None:
        try:
            entry.worker_pool.stop()
        except Exception as e:
            logger.warning(f"PeterPool: worker_pool.stop() error for '{uid}': {e}")
        try:
            entry.eviction.stop()
        except Exception as e:
            logger.warning(f"PeterPool: eviction.stop() error for '{uid}': {e}")


# ---------------------------------------------------------------------------
# Module-level singleton (imported by server.app and server.routes.*)
# ---------------------------------------------------------------------------
pool = PeterPool()
