"""Per-user conversation history (data/users/<id>/chats.db).

Every chat and voice turn is saved here as it finishes: the user's message and Peter's
reply (with the task and turn ids the feedback and "show how Peter thought" buttons use).
The web chat reloads it after a page reload, a new sign-in or a server restart, and Peter
reads the last few turns as short-term context, so a follow-up question ("and what about
its history?") keeps its meaning across restarts.

Long-term knowledge is not kept here: that is the memory graph. Peter's thinking is never
stored (it is streamed to the open chat only).
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MAX_CONTENT = 20000


class ChatStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL CHECK (role IN ('user', 'peter')),
                content TEXT NOT NULL,
                task_id TEXT, turn_id TEXT,
                source TEXT NOT NULL DEFAULT 'text',
                error INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL)""")
            c.execute("CREATE INDEX IF NOT EXISTS ix_messages_created ON messages(created_at)")

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, role: str, content: str, task_id: Optional[str] = None, turn_id: Optional[str] = None,
            source: str = "text", error: bool = False) -> int:
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO messages (role, content, task_id, turn_id, source, error, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (role, (content or "")[:MAX_CONTENT], task_id, turn_id, source, 1 if error else 0, time.time()))
            return int(cur.lastrowid)

    def add_turn(self, user_text: str, reply: str, task_id: Optional[str] = None, turn_id: Optional[str] = None,
                 source: str = "text", error: bool = False) -> None:
        self.add("user", user_text, source=source)
        self.add("peter", reply, task_id=task_id, turn_id=turn_id, source=source, error=error)

    def history(self, limit: int = 200, before_id: Optional[int] = None) -> List[Dict[str, Any]]:
        """The newest ``limit`` messages (before ``before_id`` when given), oldest first."""
        limit = max(1, min(int(limit), 1000))
        q = "SELECT * FROM messages"
        args: Tuple[Any, ...] = ()
        if before_id is not None:
            q += " WHERE id < ?"
            args = (int(before_id),)
        q += " ORDER BY id DESC LIMIT ?"
        with self._conn() as c:
            rows = [dict(r) for r in c.execute(q, args + (limit,)).fetchall()]
        rows.reverse()
        for r in rows:
            r["error"] = bool(r["error"])
        return rows

    def recent_turns(self, n: int = 6, max_chars: int = 1500) -> List[Tuple[str, str]]:
        """The last ``n`` exchanges as (role, text) for the model: 'user' / 'assistant',
        failed replies left out, each message cut to ``max_chars``."""
        rows = [r for r in self.history(limit=n * 2 + 4) if not r["error"]]
        out = [("user" if r["role"] == "user" else "assistant", r["content"][:max_chars]) for r in rows]
        # start on a user message, at most n exchanges
        while out and out[0][0] != "user":
            out.pop(0)
        return out[-n * 2:]

    def clear(self) -> int:
        with self._lock, self._conn() as c:
            return c.execute("DELETE FROM messages").rowcount


_stores: Dict[str, ChatStore] = {}
_stores_lock = threading.Lock()


def store_for(ctx: Any) -> ChatStore:
    """The ChatStore of a user (one per user id per process)."""
    path = Path(ctx.graph_db_path).parent / "chats.db"
    key = str(path)
    with _stores_lock:
        st = _stores.get(key)
        if st is None:
            st = _stores[key] = ChatStore(path)
        return st
