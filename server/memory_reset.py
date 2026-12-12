"""Forget everything for one user - with no 'deja vu' afterwards.

memory.forget.reset_memory() empties the knowledge graph and the vector stores. A user's
memory also lives in places it does not touch, and each of them brought old memories back:

  * chats.db           - Peter reads the last exchanges as short-term context
  * insights.db        - the Insights page and proactive messages name old topics
  * events.jsonl       - the mind's timeline and "show how Peter thought" replay old turns
  * snapshots/         - full copies of the old memory (a restore brings it all back)
  * layout.json        - positions of old nodes
  * outcomes/feedback  - past questions in the learning ledger
  * graph_meta         - research back-off and layout bookkeeping of old topics
  * the running Peter  - pending second-chance research, a research thread or sleep step
                         still running, an answer still being written: each would store
                         a forgotten topic back after the reset

reset_everything() clears all of them: it retires the running Peter's stores first (they
refuse writes from then on), resets, removes the files, and evicts the user's Peter so the
next request builds a fresh one on the emptied folders. Pinned memories are kept.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict

from core.logger import logger


def reset_everything(user: Any) -> Dict[str, Any]:
    from server.peter_pool import pool
    peter, _, _, _ = pool.get_or_create(user)
    cognition = getattr(peter, "cognition", None)

    with pool.turn_lock(user.user_id):            # no turn of this user runs during the reset
        if cognition is not None:
            cognition.retire()                    # in-flight work stops adding knowledge
        from memory.forget import reset_memory
        out: Dict[str, Any] = dict(reset_memory(peter.vector, peter.graph,
                                                knowledge=getattr(cognition, "knowledge", None)))
        g = peter.graph
        with g._get_connection() as conn:
            for table in ("outcomes", "feedback", "graph_meta", "vector_links"):
                try:
                    conn.execute(f"DELETE FROM {table};")
                except Exception as e:
                    logger.debug(f"reset_everything: clearing {table}: {e}")
            conn.execute("DELETE FROM node_vectors WHERE node_id NOT IN (SELECT id FROM nodes);")
            conn.execute("DELETE FROM node_aliases WHERE node_id NOT IN (SELECT id FROM nodes);")
            conn.commit()
        if cognition is not None:
            cognition.retire_stores()             # the old Peter writes nothing more
        else:
            peter.vector.retired = True
            peter.graph.retired = True

        folder = Path(user.graph_db_path).parent
        try:
            from server.chat_store import store_for
            out["chat_messages"] = store_for(user).clear()
        except Exception as e:
            logger.warning(f"reset_everything: chat history: {e}")
        try:
            import sqlite3
            from engine.proactivity import insights_db_path, prune_engines
            db = insights_db_path(user)
            if db.exists():
                with sqlite3.connect(str(db)) as c:
                    out["insights"] = c.execute("DELETE FROM insights;").rowcount
                    # bookkeeping about old insights; the user's settings stay
                    c.execute("DELETE FROM kv WHERE k != 'settings';")
            prune_engines(set())                  # cached engines reload from the emptied store
        except Exception as e:
            logger.warning(f"reset_everything: insights: {e}")
        for name in ("events.jsonl", "layout.json"):
            p = folder / name
            try:
                if p.exists():
                    p.unlink()
            except Exception as e:
                logger.warning(f"reset_everything: {name}: {e}")
        snaps = folder / "snapshots"
        if snaps.exists():
            out["snapshots"] = sum(1 for _ in snaps.iterdir())
            shutil.rmtree(snaps, ignore_errors=True)

    pool.evict(user.user_id)                      # the next request builds a fresh Peter
    logger.info(f"reset_everything for {user.user_id}: {out}")
    return out
