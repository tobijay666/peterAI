"""Remove duplicate memories that older versions of Peter wrote.

What it cleans, per memory store (the CLI store and every web user's store):
  * records with the same text stored more than once in one namespace (keeps the pinned
    one, else the most important, else the oldest)
  * the old "User Query: ... / Response: ..." copy of a chat turn when the same turn is
    also stored as "User asked: ... / Peter replied: ..." (every web turn used to be
    stored twice in two formats)
  * extra copies of one original inside a hub collection (left by failed reads)
  * records without a text_hash get one, so new writes are de-duplicated against them
  * duplicate graph edges (done by opening the graph: the schema migration removes them)

Usage (stop Peter first - ChromaDB must not be open in another process):
    python scripts/dedupe_memory.py                 # dry run: report only
    python scripts/dedupe_memory.py --apply         # back up, then clean
    python scripts/dedupe_memory.py --user u1 --apply
    python scripts/dedupe_memory.py --data-dir D:/peter-data --apply
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.paths import data_dir  # noqa: E402

_OLD_TURN = re.compile(r"^User Query:\s*(?P<q>.*?)\nResponse:\s*(?P<a>.*)$", re.S)
_NEW_TURN = re.compile(r"^User asked:\s*(?P<q>.*?)\n[^\n:]{1,40} replied:\s*(?P<a>.*)$", re.S)


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())


def turn_key(text: str) -> Optional[Tuple[str, str]]:
    """(question, answer) of a stored chat turn in either format, normalised; else None."""
    for rx in (_NEW_TURN, _OLD_TURN):
        m = rx.match(text or "")
        if m:
            return _norm(m.group("q")), _norm(m.group("a"))
    return None


def _rank(rec: Dict[str, Any]) -> Tuple:
    m = rec.get("metadata") or {}
    return (not bool(m.get("pinned")), -float(m.get("importance") or 0.0),
            float(m.get("created_at") or 0.0), rec["id"])


def plan_namespace(records: List[Dict[str, Any]]) -> List[str]:
    """Ids to delete from one namespace."""
    drop: List[str] = []
    by_text: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_text.setdefault(_norm(r.get("document") or ""), []).append(r)
    survivors = []
    for group in by_text.values():
        group.sort(key=_rank)
        survivors.append(group[0])
        drop.extend(r["id"] for r in group[1:])
    # Same chat turn in the old and the new format: drop the old-format twin
    new_turns = {turn_key(r["document"]) for r in survivors if (r.get("document") or "").startswith("User asked:")}
    new_turns.discard(None)
    for r in survivors:
        if (r.get("document") or "").startswith("User Query:") and turn_key(r["document"]) in new_turns:
            drop.append(r["id"])
    # Several copies of one original in a hub
    by_origin: Dict[str, List[Dict[str, Any]]] = {}
    for r in survivors:
        oid = (r.get("metadata") or {}).get("origin_id")
        if oid and r["id"] not in drop:
            by_origin.setdefault(str(oid), []).append(r)
    for group in by_origin.values():
        group.sort(key=lambda x: (float((x.get("metadata") or {}).get("created_at") or 0.0), x["id"]))
        drop.extend(r["id"] for r in group[1:])
    return list(dict.fromkeys(drop))


class _NoEmbedding:
    """Stands in for Peter's embedding function without loading the model: this script only
    reads, deletes and updates metadata, it never embeds. Chroma checks the function's name
    against the one the collections were created with, so it reports Peter's."""

    def __new__(cls):
        from memory.embeddings import LocalEmbeddingFunction

        class NoEmbed(LocalEmbeddingFunction):
            def __init__(self) -> None:      # noqa: D401 - deliberately skips the model load
                self._model_name = "all-MiniLM-L6-v2"
                self.model = None

            def __call__(self, input):       # pragma: no cover - never called by this script
                raise RuntimeError("dedupe_memory does not embed text")

        return NoEmbed()


def find_stores(root: Path, user: Optional[str]) -> List[Tuple[str, Path, Path]]:
    """[(label, chroma_dir, graph_db)] under the data root."""
    out = []
    if user in (None, "local") and (root / "chroma").exists():
        out.append(("local (CLI)", root / "chroma", root / "peter_graph.db"))
    users = root / "users"
    if users.exists():
        for d in sorted(p for p in users.iterdir() if p.is_dir()):
            if user not in (None, d.name):
                continue
            if (d / "chroma").exists():
                out.append((d.name, d / "chroma", d / "peter_graph.db"))
    return out


def backup(root: Path, chroma: Path, graph_db: Path, label: str) -> Path:
    dest = root / "backups" / f"dedupe_{time.strftime('%Y%m%d_%H%M%S')}_{re.sub(r'[^A-Za-z0-9_-]', '_', label)}"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(chroma, dest / "chroma")
    if graph_db.exists():
        import sqlite3
        src, dst = sqlite3.connect(str(graph_db)), sqlite3.connect(str(dest / "peter_graph.db"))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
    return dest


def dedupe_store(chroma: Path, graph_db: Path, apply: bool, embedding_function: Any = None) -> Dict[str, Any]:
    from memory.vector_store import MemoryReadError, VectorMemory

    report: Dict[str, Any] = {"namespaces": {}, "deleted": 0, "hashed": 0, "unreadable": [], "edges_removed": 0}
    if graph_db.exists() and apply:
        import sqlite3
        with sqlite3.connect(str(graph_db)) as c:
            before = c.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        from memory.graph_store import GraphMemory      # opening it runs the unique-edge migration
        g = GraphMemory(database_path=str(graph_db))
        g.close()
        with sqlite3.connect(str(graph_db)) as c:
            report["edges_removed"] = before - c.execute("SELECT COUNT(*) FROM edges").fetchone()[0]

    if embedding_function is None:
        embedding_function = _NoEmbedding()
    v = VectorMemory(persist_directory=str(chroma), embedding_function=embedding_function, user_id="dedupe")
    try:
        for ns in v.list_namespaces():
            if not v.has_collection(ns):
                continue
            try:
                recs = v.get_all_records(ns)
            except MemoryReadError as e:
                report["unreadable"].append(f"{ns}: {e}")
                continue
            drop = plan_namespace(recs)
            missing_hash = [r for r in recs if r["id"] not in drop and not (r.get("metadata") or {}).get("text_hash")]
            if drop or missing_hash:
                report["namespaces"][ns] = {"records": len(recs), "duplicates": len(drop), "to_hash": len(missing_hash)}
            if apply:
                if drop:
                    report["deleted"] += v.delete_ids(ns, drop, notify=False)
                for r in missing_hash:
                    if v.update_metadata(ns, r["id"], text_hash=v.text_hash(r["document"] or "")):
                        report["hashed"] += 1
            else:
                report["deleted"] += len(drop)
                report["hashed"] += len(missing_hash)
    finally:
        v.close()
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="data root (default: PETER_DATA_DIR or ./data)")
    ap.add_argument("--user", default=None, help="only this user id ('local' for the CLI store)")
    ap.add_argument("--apply", action="store_true", help="actually delete (default: dry run)")
    ap.add_argument("--no-backup", action="store_true", help="skip the backup before --apply")
    args = ap.parse_args(argv)

    root = Path(args.data_dir) if args.data_dir else data_dir()
    stores = find_stores(root, args.user)
    if not stores:
        print(f"No memory stores found under {root.resolve()}")
        return 1
    print(f"{'APPLY' if args.apply else 'DRY RUN'} - data root {root.resolve()}")
    for label, chroma, graph_db in stores:
        if args.apply and not args.no_backup:
            print(f"[{label}] backup -> {backup(root, chroma, graph_db, label)}")
        rep = dedupe_store(chroma, graph_db, apply=args.apply)
        verb = "deleted" if args.apply else "would delete"
        print(f"[{label}] {verb} {rep['deleted']} duplicate records, "
              f"{'hashed' if args.apply else 'would hash'} {rep['hashed']} old records"
              + (f", removed {rep['edges_removed']} duplicate edges" if args.apply else ""))
        for ns, info in sorted(rep["namespaces"].items()):
            print(f"    {ns}: {info['duplicates']} duplicates of {info['records']} records, {info['to_hash']} to hash")
        for u in rep["unreadable"]:
            print(f"    UNREADABLE {u}")
    if not args.apply:
        print("Nothing was changed. Run again with --apply to clean (a backup is taken first).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
