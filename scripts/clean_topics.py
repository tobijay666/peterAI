"""Remove topics that should never have been created (abuse, instructions, non-names).

Older versions turned anything extracted from a message into a topic - including abuse
such as "kill yourself", which was then researched on the web. New topics are checked by
memory.topic_guard; this script finds the ones already stored and removes each with
everything bound to it (collection, aliases, index vectors, hub copies, curiosity items).
Harmful open curiosity questions are dropped too.

Usage (stop Peter first - ChromaDB must not be open in another process):
    python scripts/clean_topics.py                    # dry run: list what would go
    python scripts/clean_topics.py --apply            # back up, then remove
    python scripts/clean_topics.py --user u1 --apply
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.paths import data_dir  # noqa: E402
from scripts.dedupe_memory import _NoEmbedding, backup, find_stores  # noqa: E402


def clean_store(chroma: Path, graph_db: Path, apply: bool, embedding_function: Any = None) -> Dict[str, List[str]]:
    from memory.graph_store import GraphMemory
    from memory.knowledge import KnowledgeStore
    from memory.topic_guard import check_topic, harmful_reason
    from memory.vector_store import VectorMemory

    out: Dict[str, List[str]] = {"topics": [], "questions": []}
    if not graph_db.exists():
        return out
    graph = GraphMemory(database_path=str(graph_db))
    vector = VectorMemory(persist_directory=str(chroma), user_id="clean",
                          embedding_function=embedding_function or _NoEmbedding())
    try:
        k = KnowledgeStore(vector, graph)
        for n in graph.all_nodes(["entity", "abstraction"]):
            ok, why = check_topic(n.get("label") or "")
            if ok:
                continue
            out["topics"].append(f"{n['label']!r} ({why})")
            if apply:
                if n.get("pinned"):
                    graph.set_node_fields(n["id"], pinned=0)
                k.remove_node(n["id"])
        with graph._get_connection() as conn:
            rows = conn.execute("SELECT id, question, topic FROM curiosity_queue "
                                "WHERE status IN ('pending', 'researching');").fetchall()
        for r in rows:
            why = harmful_reason(r["question"] or "") or harmful_reason(r["topic"] or "")
            if not why:
                continue
            out["questions"].append(f"{r['question']!r} ({why})")
            if apply:
                with graph._get_connection() as conn:
                    conn.execute("UPDATE curiosity_queue SET status = 'dropped' WHERE id = ?;", (r["id"],))
                    conn.commit()
                cn = graph.get_node(f"cur_{r['id']}")
                if cn:
                    graph.delete_node(cn["id"])
    finally:
        vector.close()
        graph.close()
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="data root (default: PETER_DATA_DIR or ./data)")
    ap.add_argument("--user", default=None, help="only this user id ('local' for the CLI store)")
    ap.add_argument("--apply", action="store_true", help="actually remove (default: dry run)")
    ap.add_argument("--no-backup", action="store_true", help="skip the backup before --apply")
    args = ap.parse_args(argv)

    root = Path(args.data_dir) if args.data_dir else data_dir()
    stores = find_stores(root, args.user)
    if not stores:
        print(f"No memory stores found under {root.resolve()}")
        return 1
    print(f"{'APPLY' if args.apply else 'DRY RUN'} - data root {root.resolve()}")
    for label, chroma, graph_db in stores:
        rep = clean_store(chroma, graph_db, apply=False)
        if not rep["topics"] and not rep["questions"]:
            print(f"[{label}] nothing to remove")
            continue
        if args.apply:
            if not args.no_backup:
                print(f"[{label}] backup -> {backup(root, chroma, graph_db, label)}")
            rep = clean_store(chroma, graph_db, apply=True)
        verb = "removed" if args.apply else "would remove"
        for t in rep["topics"]:
            print(f"[{label}] {verb} topic {t}")
        for q in rep["questions"]:
            print(f"[{label}] {verb} question {q}")
    if not args.apply:
        print("Nothing was changed. Run again with --apply to remove (a backup is taken first).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
