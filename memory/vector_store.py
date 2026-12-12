"""ChromaDB namespaced vector store implementation."""

import hashlib
import os
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# Windows: ChromaDB sizes its in-process HNSW reader cache from the C runtime's stdio
# limit (512 by default -> 102 indexes). Peter keeps one collection per topic, so the cache
# fills and an evicted collection's reader goes stale ("Error creating hnsw segment reader:
# Nothing found on disk"). Raise the limit before chromadb starts any client.
if os.name == "nt":  # pragma: no cover - Windows only
    try:
        import ctypes
        for _n in (8192, 4096, 2048):
            if ctypes.windll.msvcrt._setmaxstdio(_n) == _n:
                break
    except Exception:
        pass

import chromadb
from chromadb.api.shared_system_client import SharedSystemClient
from core.events import emit
from core.logger import logger
from core.clock import Clock, SystemClock
from core.paths import data_path
from memory.embeddings import LocalEmbeddingFunction, is_semantic


class MemoryReadError(RuntimeError):
    """A collection could not be read (even after reopening the client).

    Raised instead of returning an empty list: callers that check for existing records
    before writing (dedupe, copies, merges, research) must not mistake a failed read for
    "nothing stored" and write the same records again."""


class BudgetExceeded(Exception):
    """Raised when a CollectionBudget has no new collections left."""


class CollectionBudget:
    """Caps how many NEW vector collections one sleep cycle may create (spec: max 5).

    Passed into VectorMemory.create_collection(); the store enforces the cap so
    callers cannot forget it. Re-opening an existing collection costs nothing.
    """

    def __init__(self, max_new: int = 5, cycle_id: str = "") -> None:
        self.max_new = int(max_new)
        self.cycle_id = cycle_id
        self.created: List[str] = []

    @property
    def remaining(self) -> int:
        return max(0, self.max_new - len(self.created))

    def can_create(self) -> bool:
        return self.remaining > 0

    def consume(self, namespace: str) -> None:
        if not self.can_create():
            raise BudgetExceeded(
                f"Collection budget exhausted ({self.max_new} new collections this cycle); "
                f"refused '{namespace}'."
            )
        self.created.append(namespace)


_SLUG_RE = re.compile(r"[^a-z0-9]+")
_SLUG_MAX = 40
# Characters that only separate words: dropping them from a slug loses nothing.
# Anything else ("+", "#", "%", "@", non-ASCII letters...) carries meaning ("C" / "C++" / "C#").
_SEPARATORS = set(" \t\r\n.,!?;:'\"-_()[]{}/&\u2019\u2018\u201c\u201d")


def slugify(label: str, max_len: int = _SLUG_MAX) -> str:
    """'Wedding Cultures!' -> 'wedding_cultures' (Chroma-safe, lower-case). Lossy: see topic_slug."""
    slug = _SLUG_RE.sub("_", (label or "").lower()).strip("_")
    slug = slug[:max_len].strip("_")
    return slug or "topic"


def label_key(label: str) -> str:
    """Canonical text of a label that keeps meaningful symbols: 'C++' -> 'c++', 'Investing.' -> 'investing'."""
    return " ".join(re.findall(r"[a-z0-9]+[+#]*|[+#]+", (label or "").lower()))


def slug_is_lossy(label: str) -> bool:
    """True when two different labels could share the plain slug: it was truncated, or the
    label has characters the slug drops that are not mere separators."""
    full = _SLUG_RE.sub("_", (label or "").lower()).strip("_")
    if len(full) > _SLUG_MAX:
        return True
    return any(not (ch.isascii() and ch.isalnum()) and ch not in _SEPARATORS for ch in (label or ""))


def topic_slug(label: str) -> str:
    """Unique, stable slug for a topic label, used for node ids and collection names.

    Plain labels keep the readable slug ('Henna' -> 'henna', unchanged from earlier
    versions). Lossy ones get a short hash of the canonical label appended
    ('C++' -> 'c_3a1f09b2', 'International Monetary Fund lending ... Asia' ->
    'international_monetary_fund_len_5c0e7d21'), so they never collide.
    """
    slug = slugify(label)
    if not slug_is_lossy(label):
        return slug
    digest = hashlib.sha1((label_key(label) or (label or "").strip().lower()).encode("utf-8")).hexdigest()[:8]
    return f"{slug[:_SLUG_MAX - 9].strip('_') or 'topic'}_{digest}"


_STALE_READER = "hnsw segment reader"


def is_stale_reader_error(exc: BaseException) -> bool:
    """ChromaDB's in-process HNSW reader for a collection went stale (the data on disk is fine)."""
    return _STALE_READER in str(exc)


class _ChromaHandle:
    """One shared PersistentClient per folder, which every VectorMemory on that folder uses.

    ChromaDB already shares one internal System per folder; this keeps Peter's side in step
    with it, so a reopen (after a stale HNSW reader) is seen by every user of the folder.
    ``generation`` changes on every reopen; collection handles from an older generation are
    dropped by their owners.
    """

    _registry: Dict[str, "_ChromaHandle"] = {}
    _registry_lock = threading.Lock()

    def __init__(self, path: str) -> None:
        self.path = path
        self.lock = threading.RLock()
        self.generation = 0
        self.users = 0
        self.client = chromadb.PersistentClient(path=path)
        # In-flight Chroma calls: a reopen waits for them (other threads may be mid-call).
        self._cond = threading.Condition()
        self._active = 0
        self._paused_by: Optional[int] = None
        # Serialises check-then-write sequences (dedupe in store(), KnowledgeStore copies and
        # merges, research ingest) across the chat, learning, research and sleep threads.
        self.write_lock = threading.RLock()
        self._local = threading.local()

    @contextmanager
    def active(self):
        """Mark one Chroma call in flight on this folder (waits while a snapshot pauses it)."""
        with self._cond:
            me = threading.get_ident()
            self._cond.wait_for(lambda: self._paused_by in (None, me))
            self._active += 1
        self._local.depth = getattr(self._local, "depth", 0) + 1
        try:
            yield
        finally:
            self._local.depth -= 1
            with self._cond:
                self._active -= 1
                self._cond.notify_all()

    @contextmanager
    def paused(self, timeout: float = 30.0):
        """No Chroma calls on this folder from other threads while the block runs (calls in
        flight finish first; new ones wait). Used to copy the folder for a snapshot."""
        with self._cond:
            me = threading.get_ident()
            self._cond.wait_for(lambda: self._paused_by in (None, me), timeout=timeout)
            self._paused_by = me
        try:
            self._wait_idle(timeout=timeout)
            yield
        finally:
            with self._cond:
                self._paused_by = None
                self._cond.notify_all()

    @classmethod
    def is_open(cls, path: str) -> bool:
        with cls._registry_lock:
            return str(Path(path).resolve()) in cls._registry

    def _wait_idle(self, timeout: float = 10.0) -> None:
        """Wait until no other thread is inside a Chroma call (this thread's own nested
        calls do not count, or a reopen from inside a listener would wait for itself)."""
        mine = getattr(self._local, "depth", 0)
        with self._cond:
            self._cond.wait_for(lambda: self._active - mine <= 0, timeout=timeout)

    @classmethod
    def acquire(cls, path: str) -> "_ChromaHandle":
        key = str(Path(path).resolve())
        with cls._registry_lock:
            h = cls._registry.get(key)
            if h is None:
                h = cls._registry[key] = _ChromaHandle(key)
            h.users += 1
            return h

    def _stop_system(self) -> None:
        system = SharedSystemClient._identifier_to_system.pop(self.path, None)
        SharedSystemClient._identifier_to_refcount.pop(self.path, None)
        if system is not None:
            try:
                system.stop()
            except Exception as e:
                logger.debug(f"VectorMemory: stopping Chroma system for {self.path} failed: {e}")

    def reopen(self, seen_generation: int) -> None:
        """Replace the client with a fresh one, unless another caller already did."""
        with self.lock:
            if self.generation != seen_generation:
                return
            logger.warning(f"VectorMemory: stale HNSW reader in {self.path}; reopening the Chroma client")
            self._wait_idle()
            self._stop_system()
            self.client = chromadb.PersistentClient(path=self.path)
            self.generation += 1

    def release(self) -> None:
        with _ChromaHandle._registry_lock:
            self.users -= 1
            if self.users > 0:
                return
            _ChromaHandle._registry.pop(self.path, None)
        with self.lock:
            self._stop_system()


class _TrackedCollection:
    """A Chroma collection whose calls are counted as in flight on their folder, so a
    reopen never pulls the client out from under a call running on another thread."""

    __slots__ = ("_coll", "_handle")

    def __init__(self, coll: Any, handle: "_ChromaHandle") -> None:
        self._coll = coll
        self._handle = handle

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._coll, name)
        if not callable(attr):
            return attr
        handle = self._handle

        def call(*a: Any, **kw: Any) -> Any:
            with handle.active():
                return attr(*a, **kw)
        return call


class _KnowledgeView:
    """One topic's records inside the shared knowledge collection.

    Looks like a Chroma collection to the rest of VectorMemory: every call is scoped to
    records whose ``kns`` metadata is this namespace, and every write stamps it. Peter used
    to keep one Chroma collection per topic; ChromaDB's in-process HNSW reader cache is
    sized from the OS file limit (102 collections on Windows), so a growing memory evicted
    readers and collections became unreadable. One shared collection never fills it.
    """

    # Up to this many records a topic is searched exactly (cosine over its own vectors).
    # Chroma's filtered HNSW search can miss the few records that match a selective filter
    # in a large shared index; topics are small, so exact search is both correct and cheap.
    EXACT_SEARCH_MAX = 2000

    def __init__(self, shared: Any, namespace: str, embed_fn: Any = None) -> None:
        self._shared = shared
        self.namespace = namespace
        self.name = f"peter_{namespace}"
        self._embed_fn = embed_fn

    def _scope(self, where: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        mine = {"kns": self.namespace}
        return mine if not where else {"$and": [mine, where]}

    def _stamp(self, metadatas: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
        if metadatas is None:
            return None
        return [{**(m or {}), "kns": self.namespace} for m in metadatas]

    def add(self, ids, documents=None, metadatas=None, embeddings=None, **kw):
        n = len(ids)
        metas = self._stamp(metadatas if metadatas is not None else [{} for _ in range(n)])
        args = {"ids": ids, "documents": documents, "metadatas": metas, **kw}
        if embeddings is not None:
            args["embeddings"] = embeddings
        return self._shared.add(**args)

    def upsert(self, ids, documents=None, metadatas=None, embeddings=None, **kw):
        n = len(ids)
        metas = self._stamp(metadatas if metadatas is not None else [{} for _ in range(n)])
        args = {"ids": ids, "documents": documents, "metadatas": metas, **kw}
        if embeddings is not None:
            args["embeddings"] = embeddings
        return self._shared.upsert(**args)

    def update(self, ids, metadatas=None, documents=None, embeddings=None, **kw):
        args = {"ids": ids, **kw}
        if metadatas is not None:
            args["metadatas"] = self._stamp(metadatas)
        if documents is not None:
            args["documents"] = documents
        if embeddings is not None:
            args["embeddings"] = embeddings
        return self._shared.update(**args)

    def get(self, ids=None, where=None, limit=None, include=None, **kw):
        args = {"where": self._scope(where), **kw}
        if ids is not None:
            args["ids"] = ids
        if limit is not None:
            args["limit"] = limit
        if include is not None:
            args["include"] = include
        return self._shared.get(**args)

    def query(self, where=None, query_texts=None, query_embeddings=None, n_results=10, include=None, **kw):
        scope = self._scope(where)
        if query_embeddings is None and query_texts is not None and self._embed_fn is not None:
            query_embeddings = self._embed_fn(list(query_texts))
        if query_embeddings is not None:
            got = self._shared.get(where=scope, include=["documents", "metadatas", "embeddings"])
            ids = got.get("ids") or []
            if len(ids) <= self.EXACT_SEARCH_MAX:
                return self._exact(got, query_embeddings, int(n_results))
        args = {"where": scope, "n_results": n_results, **kw}
        if query_embeddings is not None:
            args["query_embeddings"] = query_embeddings
        else:
            args["query_texts"] = query_texts
        if include is not None:
            args["include"] = include
        return self._shared.query(**args)

    @staticmethod
    def _exact(got: Dict[str, Any], query_embeddings: Any, k: int) -> Dict[str, Any]:
        """Chroma-shaped query result from an exact cosine search over `got`."""
        import numpy as np
        ids = list(got.get("ids") or [])
        out: Dict[str, Any] = {"ids": [], "documents": [], "metadatas": [], "distances": []}
        raw = got.get("embeddings")
        if not ids or raw is None or len(raw) == 0:
            for _ in range(len(query_embeddings)):
                for key in out:
                    out[key].append([])
            return out
        M = np.asarray(raw, dtype=float)
        M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
        for q in query_embeddings:
            qv = np.asarray(q, dtype=float)
            qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
            sims = M @ qv
            order = np.argsort(-sims, kind="stable")[:max(0, k)]
            out["ids"].append([ids[i] for i in order])
            out["documents"].append([got["documents"][i] for i in order])
            out["metadatas"].append([got["metadatas"][i] for i in order])
            out["distances"].append([float(1.0 - sims[i]) for i in order])
        return out

    def delete(self, ids=None, where=None, **kw):
        args = {"where": self._scope(where), **kw}
        if ids is not None:
            args["ids"] = ids
        return self._shared.delete(**args)

    def count(self) -> int:
        return len(self._shared.get(where={"kns": self.namespace}, include=[])["ids"])


class VectorMemory:
    """Manages persistent namespaced vector memory collections using ChromaDB.

    Two families of collections live side by side:
      * agent namespaces (DEFAULT_NAMESPACES) — unchanged from v1
      * knowledge collections, one per entity/abstraction node, named
        ``peter_k_<slug>`` (namespace ``k_<slug>``), created on demand.
    Plus one entity index (``peter_index_entities``) holding one vector per
    entity/abstraction label, so the resolver finds a node by meaning.
    """

    KNOWLEDGE_PREFIX = "k_"
    INDEX_NAMESPACE = "index_entities"
    SHARED_KNOWLEDGE = "knowledge"                 # physical collection 'peter_knowledge'
    _REGISTRY_FILE = "knowledge_namespaces.json"   # which topic namespaces exist

    DEFAULT_NAMESPACES = [
        "peter",
        "researcher",
        "filesystem",
        "librarian",
        "devops",
        "qa",
        "voice",
    ]

    def __init__(self, persist_directory: str = str(data_path("chroma")), embedding_model: str = "all-MiniLM-L6-v2",
                 clock: Optional[Clock] = None, user_id: str = "local", embedding_function: Any = None):
        self.persist_dir = Path(persist_directory)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embed_fn = embedding_function if embedding_function is not None else LocalEmbeddingFunction(embedding_model)
        self._clock = clock or SystemClock()
        self.user_id = user_id

        self._handle = _ChromaHandle.acquire(str(self.persist_dir))
        self._generation = self._handle.generation
        self.collections: Dict[str, Any] = {}
        self._registry_lock = threading.RLock()
        self._migrate_knowledge_collections()
        # Change listeners (KnowledgeStore): fn(event, namespace, ids) with event "added" | "deleted".
        # Every write/delete path notifies them, so registry counts, migrated copies and
        # record-level vector links stay consistent whoever deletes (tools, eviction, sleep).
        self._listeners: Dict[str, Any] = {}
        self._suspended: Optional[set] = None   # set of namespaces with buffered "added" events

        for ns in self.DEFAULT_NAMESPACES:
            self._get_or_create_collection(ns)

        # Migrate legacy Emma knowledge database if present
        self.migrate_legacy_db()

    def migrate_legacy_db(self, legacy_db_path: str = "db/emma_knowledge.db") -> int:
        """Migrates findings from legacy SQLite Emma DB into librarian namespace (Section 9.4)."""
        legacy_path = Path(legacy_db_path)
        if not legacy_path.exists():
            return 0
        # Once per store: this ran on every start and imported the findings again each time
        marker = self.persist_dir / ".legacy_migrated"
        if marker.exists():
            return 0

        logger.info(f"VectorMemory: Migrating legacy knowledge database from {legacy_path}...")
        migrated_count = 0
        try:
            conn = sqlite3.connect(str(legacy_path))
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='findings';")
            if not cursor.fetchone():
                conn.close()
                return 0

            cursor.execute("SELECT * FROM findings;")
            rows = cursor.fetchall()
            for r in rows:
                content = r["content"] if "content" in r.keys() else str(dict(r))
                file_path = r["file_path"] if "file_path" in r.keys() else ""
                self.store(
                    namespace="librarian",
                    text=content,
                    importance=0.6,
                    pinned=False,
                    kind="legacy_finding",
                    tags=f"migrated,legacy,{file_path}",
                )
                migrated_count += 1
            conn.close()
            marker.write_text(str(legacy_path.resolve()), encoding="utf-8")
            logger.info(f"VectorMemory: Successfully migrated {migrated_count} legacy findings to 'librarian' namespace.")
        except Exception as e:
            logger.error(f"VectorMemory: Legacy migration error: {e}")
        return migrated_count

    @property
    def client(self) -> Any:
        return self._handle.client

    def paused(self) -> Any:
        """Context manager: hold all Chroma activity on this store (see _ChromaHandle.paused)."""
        return self._handle.paused()

    @property
    def write_lock(self) -> Any:
        """Per-folder re-entrant lock for check-then-write sequences (see _ChromaHandle)."""
        return self._handle.write_lock

    def close(self) -> None:
        """Release this store's Chroma client (stops it when no other store uses the folder).
        Needed on Windows before deleting the folder: Chroma keeps its files open."""
        if getattr(self, "_handle", None) is None:
            return
        self.collections.clear()
        self._handle.release()
        self._handle = None

    def _sync_generation(self) -> None:
        if self._generation != self._handle.generation:
            self.collections.clear()          # handles from the old client are stale
            self._generation = self._handle.generation

    def _with_reader(self, namespace: str, fn: Callable[[Any], Any]) -> Any:
        """Run fn(collection). If Chroma's HNSW reader for it went stale, reopen the client
        once and retry; the records on disk are intact (verified on Windows, see docs)."""
        coll = self._get_or_create_collection(namespace)
        try:
            return fn(coll)
        except Exception as e:
            if not is_stale_reader_error(e):
                raise
            self._handle.reopen(self._generation)
            self._sync_generation()
            return fn(self._get_or_create_collection(namespace))

    def _get_or_create_collection(self, namespace: str):
        self._sync_generation()
        if namespace in self.collections:
            return self.collections[namespace]
        if self.is_knowledge_namespace(namespace):
            reg = self._read_registry()
            if reg.get(namespace) != "physical":         # the normal case: the shared collection
                if namespace not in reg:
                    self._register(namespace)
                view = _KnowledgeView(self._get_or_create_collection(self.SHARED_KNOWLEDGE), namespace, self.embed_fn)
                self.collections[namespace] = view
                return view
        if namespace not in self.collections:
            with self._handle.active():
                coll = self.client.get_or_create_collection(
                    name=f"peter_{namespace}",
                    embedding_function=self.embed_fn,
                    metadata={"hnsw:space": "cosine"},
                )
            self.collections[namespace] = _TrackedCollection(coll, self._handle)
        return self.collections[namespace]

    def store(
        self,
        namespace: str,
        text: str,
        importance: float = 0.5,
        pinned: bool = False,
        kind: str = "finding",
        tags: str = "",
        extra_metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None,
        silent: bool = False,
        dedupe: bool = True,
    ) -> str:
        """Stores a text record in the specified namespace.

        ``embedding`` stores a precomputed vector (used when migrating records
        between collections, so nothing is re-embedded). ``silent`` skips the
        mind-view event (bulk writes emit their own summary event).

        The same text is stored once per namespace: if a record with identical text
        (ignoring case and whitespace) exists, its id is returned instead, keeping the
        higher importance and a requested pin. ``dedupe=False`` opts out.
        """
        if getattr(self, "retired", False):
            # the memory was reset: work still running on this old store must not write back
            logger.info(f"VectorMemory: not storing into '{namespace}': memory was reset")
            return ""
        with self._handle.write_lock:
            if dedupe:
                existing = self._find_same_text(namespace, text)
                if existing is not None:
                    rid, emeta = existing
                    changes: Dict[str, Any] = {}
                    if float(importance) > float(emeta.get("importance", 0.0)) and not emeta.get("pinned"):
                        changes["importance"] = float(importance)
                    if pinned and not emeta.get("pinned"):
                        changes["pinned"] = True
                    if changes:
                        self.update_metadata(namespace, rid, **changes)
                    logger.debug(f"VectorMemory: '{namespace}' already holds this text as [{rid}]; not stored again.")
                    return rid
            return self._store_new(namespace, text, importance, pinned, kind, tags, extra_metadata, embedding, silent)

    @staticmethod
    def text_hash(text: str) -> str:
        return hashlib.sha1(" ".join((text or "").lower().split()).encode("utf-8")).hexdigest()[:16]

    def _find_same_text(self, namespace: str, text: str) -> Optional[tuple]:
        """(id, metadata) of a record in namespace with the same normalised text, else None.
        Looks the hash up in the metadata index only (never touches the HNSW reader)."""
        if not self.has_collection(namespace):
            return None
        try:
            res = self._get_or_create_collection(namespace).get(
                where={"text_hash": self.text_hash(text)}, limit=1, include=["metadatas"])
        except Exception as e:
            logger.debug(f"VectorMemory: dedupe lookup in '{namespace}' failed: {e}")
            return None
        if res and res.get("ids"):
            return res["ids"][0], (res["metadatas"][0] or {})
        return None

    def _store_new(self, namespace: str, text: str, importance: float, pinned: bool, kind: str, tags: str,
                   extra_metadata: Optional[Dict[str, Any]], embedding: Optional[List[float]],
                   silent: bool) -> str:
        coll = self._get_or_create_collection(namespace)
        doc_id = str(uuid.uuid4())
        now = self._clock.now()

        meta = {
            "agent": namespace,
            "created_at": float(now),
            "last_accessed": float(now),
            "access_count": int(1),
            "importance": float(importance),
            "pinned": bool(pinned),
            "kind": str(kind),
            "tags": str(tags),
            "text_hash": self.text_hash(text),
        }
        if extra_metadata:
            for k, v in extra_metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    meta[k] = v

        if embedding is not None:
            coll.add(documents=[text], metadatas=[meta], ids=[doc_id], embeddings=[list(map(float, embedding))])
        else:
            coll.add(documents=[text], metadatas=[meta], ids=[doc_id])
        logger.debug(f"VectorMemory: Stored record [{doc_id}] in namespace '{namespace}'.")
        self._notify("added", namespace, [doc_id])
        if not silent:
            emit("store", user_id=self.user_id, namespace=namespace, memory_id=doc_id, kind=kind)
        return doc_id

    def recall(
        self,
        namespace: str,
        query: str,
        n_results: int = 5,
        where_filter: Optional[Dict[str, Any]] = None,
        query_embedding: Optional[List[float]] = None,
        touch: bool = True,
        silent: bool = False,
    ) -> List[Dict[str, Any]]:
        """Recalls top-k matching documents from a namespace, updating hit metrics.

        ``query_embedding`` searches by a precomputed vector (e.g. a centroid);
        ``touch=False`` reads without counting it as an access (audits, sleep).
        """
        coll = self._get_or_create_collection(namespace)
        if query_embedding is not None:
            kwargs = {"query_embeddings": [list(map(float, query_embedding))],
                      "n_results": min(n_results, max(1, coll.count()))}
        else:
            kwargs = {"query_texts": [query], "n_results": min(n_results, max(1, coll.count()))}
        if where_filter:
            kwargs["where"] = where_filter

        if coll.count() == 0:
            return []

        try:
            res = self._with_reader(namespace, lambda c: c.query(**kwargs))
        except Exception as e:
            logger.error(f"VectorMemory: Recall error in '{namespace}': {e}")
            return []

        results = []
        if not res or not res.get("documents"):
            return results

        docs = res["documents"][0]
        metas = res["metadatas"][0]
        ids = res["ids"][0]
        distances = res.get("distances", [[]])[0]

        now = self._clock.now()
        for i in range(len(docs)):
            doc_id = ids[i]
            meta = metas[i] if i < len(metas) else {}
            dist = distances[i] if i < len(distances) else 0.0

            # Update access statistics
            if touch:
                new_access_count = int(meta.get("access_count", 0)) + 1
                meta["access_count"] = new_access_count
                meta["last_accessed"] = float(now)

                try:
                    coll.update(ids=[doc_id], metadatas=[meta])
                except Exception as e:
                    logger.warning(f"Failed updating access stats for {doc_id}: {e}")

            results.append(
                {
                    "id": doc_id,
                    "document": docs[i],
                    "metadata": meta,
                    "score": 1.0 - float(dist),
                }
            )

        if results and not silent:
            emit("recall", user_id=self.user_id, namespace=namespace,
                 memory_ids=[r["id"] for r in results], count=len(results))
        return results

    def pin(self, namespace: str, doc_id: str, pinned: bool = True) -> bool:
        """Sets the pinned flag for a document to prevent eviction."""
        coll = self._get_or_create_collection(namespace)
        try:
            res = coll.get(ids=[doc_id])
            if res and res.get("metadatas"):
                meta = res["metadatas"][0]
                meta["pinned"] = pinned
                coll.update(ids=[doc_id], metadatas=[meta])
                return True
        except Exception as e:
            logger.error(f"VectorMemory: Pin error for {doc_id}: {e}")
        return False

    def prune(self, namespace: str, doc_ids: List[str]) -> int:
        """Deletes specific documents by ID from a namespace unless pinned."""
        coll = self._get_or_create_collection(namespace)
        if not doc_ids:
            return 0

        to_delete = []
        try:
            records = coll.get(ids=doc_ids)
            if records and records.get("metadatas"):
                for i, meta in enumerate(records["metadatas"]):
                    if not meta.get("pinned", False):
                        to_delete.append(records["ids"][i])
                    else:
                        logger.info(f"VectorMemory: Skipped pruning pinned record {records['ids'][i]}")

            if to_delete:
                coll.delete(ids=to_delete)
                logger.info(f"VectorMemory: Pruned {len(to_delete)} records from '{namespace}'.")
                self._notify("deleted", namespace, to_delete)
            return len(to_delete)
        except Exception as e:
            logger.error(f"VectorMemory: Prune failed in '{namespace}': {e}")
            return 0

    def get_all_records(self, namespace: str) -> List[Dict[str, Any]]:
        coll = self._get_or_create_collection(namespace)
        try:
            if coll.count() == 0:
                return []
            res = self._with_reader(namespace, lambda c: c.get(include=["documents", "metadatas", "embeddings"]))
        except Exception as e:
            logger.warning(f"VectorMemory: get_all_records on '{namespace}' failed: {e}")
            raise MemoryReadError(f"could not read '{namespace}': {e}") from e

        records = []
        # ChromaDB returns embeddings as a numpy array or None — never use
        # "or []" on it (numpy raises ValueError for multi-element truth test)
        raw_embeddings = res.get("embeddings")
        embeddings = raw_embeddings if raw_embeddings is not None else []
        for i in range(len(res["ids"])):
            try:
                emb = list(embeddings[i]) if i < len(embeddings) else []
            except (TypeError, IndexError):
                emb = []
            records.append(
                {
                    "id": res["ids"][i],
                    "document": res["documents"][i],
                    "metadata": res["metadatas"][i],
                    "embedding": emb,
                }
            )
        return records

    def adjust_importance(
        self,
        namespace: str,
        doc_id: str,
        delta: float,
    ) -> Optional[float]:
        """Adjust importance of a document by delta, clamped to [0, 1].
        Pinned records are never modified (B4, FR-12.3).
        Returns the new importance value, or None if the record is not found or is pinned.
        """
        coll = self._get_or_create_collection(namespace)
        try:
            res = coll.get(ids=[doc_id])
            if not res or not res.get("metadatas"):
                return None
            meta = res["metadatas"][0]
            if meta.get("pinned", False):
                logger.debug(f"VectorMemory: Skipping importance adjustment for pinned record {doc_id}")
                return None
            current = float(meta.get("importance", 0.5))
            new_val = max(0.0, min(1.0, current + delta))
            meta["importance"] = new_val
            coll.update(ids=[doc_id], metadatas=[meta])
            return new_val
        except Exception as e:
            logger.error(f"VectorMemory.adjust_importance failed for {doc_id}: {e}")
            return None

    # ------------------------------------------------------------------
    # Change notification + bulk helpers
    # ------------------------------------------------------------------

    def add_listener(self, key: str, fn: Any) -> None:
        """Register fn(event, namespace, ids); one listener per key (re-registering replaces it)."""
        self._listeners[str(key)] = fn

    def _notify(self, event: str, namespace: str, ids: List[str]) -> None:
        # Deletes are reported for every namespace (a single delete path: listeners drop vector
        # links and copies of any record); additions only matter for topic collections.
        if not ids or (event != "deleted" and not self.is_knowledge_namespace(namespace)):
            return
        # Bulk insert (sleep abstraction, aggregation, research): buffer the per-record "added"
        # notifications and flush one recount per namespace at the end (D3). Deletes stay
        # immediate — they must drop copies / vector links at once for correctness.
        if self._suspended is not None and event == "added":
            self._suspended.add(namespace)
            return
        if not self._listeners:
            return
        for fn in list(self._listeners.values()):
            try:
                fn(event, namespace, list(ids))
            except Exception as e:
                logger.warning(f"VectorMemory: listener failed on {event} in '{namespace}': {e}")

    @contextmanager
    def suspend_notifications(self):
        """Within the block, "added" notifications are buffered; on exit each touched namespace
        gets one "recount" so the registry and caches catch up once instead of per record."""
        if self._suspended is not None:
            yield                                 # already suspended by an outer block
            return
        self._suspended = set()
        try:
            yield
        finally:
            touched, self._suspended = self._suspended, None
            for ns in sorted(touched):
                self._notify("recount", ns, ["*"])

    def delete_ids(self, namespace: str, ids: List[str], notify: bool = True) -> int:
        """Delete records by id regardless of pinning (used for derived copies)."""
        if not ids or not self.has_collection(namespace):
            return 0
        coll = self._get_or_create_collection(namespace)
        try:
            present = coll.get(ids=list(ids), include=[])["ids"]
            if present:
                coll.delete(ids=present)
        except Exception as e:
            logger.warning(f"VectorMemory.delete_ids failed in '{namespace}': {e}")
            return 0
        if present and notify:
            self._notify("deleted", namespace, present)
        return len(present)

    def get_where(self, namespace: str, where: Dict[str, Any], with_embeddings: bool = False) -> List[Dict[str, Any]]:
        """Records matching a metadata filter (no access-stat update)."""
        if not self.has_collection(namespace):
            return []
        coll = self._get_or_create_collection(namespace)
        try:
            if coll.count() == 0:
                return []
            inc = ["documents", "metadatas"] + (["embeddings"] if with_embeddings else [])
            res = self._with_reader(namespace, lambda c: c.get(where=where, include=inc))
        except Exception as e:
            logger.warning(f"VectorMemory.get_where failed in '{namespace}': {e}")
            raise MemoryReadError(f"could not read '{namespace}': {e}") from e
        raw = res.get("embeddings") if with_embeddings else None
        embs = raw if raw is not None else []
        out = []
        for i, rid in enumerate(res["ids"]):
            out.append({"id": rid, "document": res["documents"][i], "metadata": res["metadatas"][i] or {},
                        "embedding": list(embs[i]) if i < len(embs) else []})
        return out

    # ------------------------------------------------------------------
    # Dynamic knowledge collections (cognitive memory, Stage 1)
    # ------------------------------------------------------------------

    @classmethod
    def knowledge_namespace(cls, label_or_slug: str) -> str:
        """'Henna' -> 'k_henna' (Chroma collection 'peter_k_henna'); unique per label (topic_slug)."""
        return cls.KNOWLEDGE_PREFIX + topic_slug(label_or_slug)

    @classmethod
    def is_knowledge_namespace(cls, namespace: str) -> bool:
        return namespace.startswith(cls.KNOWLEDGE_PREFIX)

    def _chroma_names(self) -> List[str]:
        out = []
        with self._handle.active():
            listed = self.client.list_collections()
        for c in listed:
            out.append(c.name if hasattr(c, "name") else str(c))
        return out

    def list_knowledge_namespaces(self) -> List[str]:
        return sorted(self._read_registry())

    # ------------------------------------------------------------------ topic registry

    def _registry_path(self) -> Path:
        return self.persist_dir / self._REGISTRY_FILE

    def _read_registry(self) -> Dict[str, str]:
        """{namespace: "shared" | "physical"} - physical only for a topic whose old collection
        could not be moved into the shared one (it keeps working from there)."""
        import json as _json
        with self._registry_lock:
            p = self._registry_path()
            if not p.exists():
                return {}
            try:
                return dict(_json.loads(p.read_text(encoding="utf-8")) or {})
            except Exception as e:
                logger.error(f"VectorMemory: topic registry {p} unreadable ({e}); rebuilding from the store")
                return self._rebuild_registry()

    def _write_registry(self, reg: Dict[str, str]) -> None:
        import json as _json
        with self._registry_lock:
            p = self._registry_path()
            tmp = p.with_suffix(".tmp")
            tmp.write_text(_json.dumps(dict(sorted(reg.items())), indent=0), encoding="utf-8")
            os.replace(tmp, p)

    def _register(self, namespace: str, where: str = "shared") -> None:
        with self._registry_lock:
            reg = self._read_registry()
            if reg.get(namespace) != where:
                reg[namespace] = where
                self._write_registry(reg)

    def _unregister(self, namespace: str) -> None:
        with self._registry_lock:
            reg = self._read_registry()
            if reg.pop(namespace, None) is not None:
                self._write_registry(reg)

    def _rebuild_registry(self) -> Dict[str, str]:
        """Recover the registry from the data (every namespace that holds a record)."""
        reg: Dict[str, str] = {}
        try:
            shared = self.client.get_or_create_collection(
                name=f"peter_{self.SHARED_KNOWLEDGE}", embedding_function=self.embed_fn,
                metadata={"hnsw:space": "cosine"})
            for m in shared.get(include=["metadatas"]).get("metadatas") or []:
                if (m or {}).get("kns"):
                    reg[m["kns"]] = "shared"
        except Exception as e:
            logger.error(f"VectorMemory: could not rebuild the topic registry: {e}")
        prefix = "peter_" + self.KNOWLEDGE_PREFIX
        for n in self._chroma_names():
            if n.startswith(prefix):
                reg[n[len("peter_"):]] = "physical"
        self._write_registry(reg)
        return reg

    def _migrate_knowledge_collections(self) -> None:
        """Move every old per-topic collection ('peter_k_*') into the shared one, once.

        Ids, documents, metadata and embeddings are kept as they are (nothing is re-embedded).
        The folder is backed up before the first move. A topic that cannot be moved keeps its
        own collection and is registered as such, so nothing becomes unreachable."""
        prefix = "peter_" + self.KNOWLEDGE_PREFIX
        old = [n for n in self._chroma_names() if n.startswith(prefix)]
        reg = self._read_registry()
        old = [n for n in old if reg.get(n[len("peter_"):]) != "physical"]
        if not old:
            return
        import shutil
        import time as _time
        backup = self.persist_dir.parent / "backups" / f"chroma_before_shared_knowledge_{_time.strftime('%Y%m%d_%H%M%S')}"
        try:
            with self._handle.paused():
                shutil.copytree(self.persist_dir, backup)
            logger.info(f"VectorMemory: backed up {self.persist_dir} to {backup} before moving {len(old)} topic collections")
        except Exception as e:
            logger.error(f"VectorMemory: backup before moving topic collections failed ({e}); not moving them")
            for name in old:
                self._register(name[len("peter_"):], "physical")
            return
        moved = 0
        for name in old:
            ns = name[len("peter_"):]
            try:
                with self._handle.active():
                    src = self.client.get_collection(name=name, embedding_function=self.embed_fn)
                    data = src.get(include=["documents", "metadatas", "embeddings"])
                ids = list(data.get("ids") or [])
                if ids:
                    embs = data.get("embeddings")
                    view = _KnowledgeView(self._get_or_create_collection(self.SHARED_KNOWLEDGE), ns, self.embed_fn)
                    for i in range(0, len(ids), 500):
                        view.upsert(ids=ids[i:i + 500], documents=data["documents"][i:i + 500],
                                    metadatas=[m or {} for m in data["metadatas"][i:i + 500]],
                                    embeddings=[list(map(float, e)) for e in embs[i:i + 500]])
                self._register(ns, "shared")
                with self._handle.active():
                    self.client.delete_collection(name)
                moved += 1
            except Exception as e:
                logger.error(f"VectorMemory: could not move '{name}' into the shared collection ({e}); "
                             f"it stays a collection of its own")
                self._register(ns, "physical")
        logger.info(f"VectorMemory: moved {moved}/{len(old)} topic collections into 'peter_{self.SHARED_KNOWLEDGE}'")

    def list_namespaces(self) -> List[str]:
        """Agent namespaces first, then every knowledge collection, then any other collection
        that exists (stores created under unexpected names by older code), so eviction,
        clearing and stats see every record. The entity index is not a namespace."""
        names = [n[len("peter_"):] for n in self._chroma_names() if n.startswith("peter_")]
        knowledge = self.list_knowledge_namespaces()
        extra = sorted(n for n in names if n not in self.DEFAULT_NAMESPACES and n not in knowledge
                       and n not in (self.INDEX_NAMESPACE, self.SHARED_KNOWLEDGE)
                       and not self.is_knowledge_namespace(n))
        return list(self.DEFAULT_NAMESPACES) + knowledge + extra

    def is_allowed_namespace(self, namespace: str) -> bool:
        """Namespaces records may be written to: the agent namespaces and existing topic
        collections. Anything else would create a store nothing else knows about."""
        return namespace in self.DEFAULT_NAMESPACES or (
            self.is_knowledge_namespace(namespace) and self.has_collection(namespace))

    def touch(self, namespace: str, ids: List[str]) -> int:
        """Count records as used now (access_count + 1, last_accessed = now). Recall calls this
        only for records that actually went into the prompt."""
        ids = list(dict.fromkeys(ids or []))
        if not ids or not self.has_collection(namespace):
            return 0
        now = float(self._clock.now())
        coll = self._get_or_create_collection(namespace)
        try:
            res = coll.get(ids=ids, include=["metadatas"])
        except Exception as e:
            logger.warning(f"VectorMemory.touch failed in '{namespace}': {e}")
            return 0
        metas = []
        for m in res.get("metadatas") or []:
            m = dict(m or {})
            m["access_count"] = int(m.get("access_count", 0)) + 1
            m["last_accessed"] = now
            metas.append(m)
        if metas:
            try:
                coll.update(ids=res["ids"], metadatas=metas)
            except Exception as e:
                logger.warning(f"VectorMemory.touch update failed in '{namespace}': {e}")
                return 0
        return len(metas)

    @property
    def semantic_ok(self) -> bool:
        """False when the embedder is the random-hash fallback (no meaning in the vectors)."""
        return is_semantic(self.embed_fn)

    def has_collection(self, namespace: str) -> bool:
        if namespace in self.collections:
            return True
        if self.is_knowledge_namespace(namespace):
            return namespace in self._read_registry()
        return f"peter_{namespace}" in self._chroma_names()

    def create_collection(self, namespace: str, budget: Optional[CollectionBudget] = None) -> bool:
        """Create a knowledge collection. Returns True if it is new.

        An existing collection is reopened for free. A new one consumes one unit
        of ``budget`` (when given) and raises BudgetExceeded when none is left.
        """
        if self.has_collection(namespace):
            self._get_or_create_collection(namespace)
            return False
        if budget is not None:
            budget.consume(namespace)
        self._get_or_create_collection(namespace)
        logger.info(f"VectorMemory: created collection 'peter_{namespace}'")
        return True

    def drop_collection(self, namespace: str) -> bool:
        """Delete a whole knowledge collection (agent namespaces are refused)."""
        if namespace in self.DEFAULT_NAMESPACES:
            logger.warning(f"VectorMemory: refusing to drop agent namespace '{namespace}'")
            return False
        if self.is_knowledge_namespace(namespace) and self._read_registry().get(namespace) != "physical":
            if not self.has_collection(namespace):
                return False
            try:
                self._get_or_create_collection(namespace).delete()      # all records of this topic
            except Exception as e:
                logger.warning(f"VectorMemory: drop_collection('{namespace}') failed: {e}")
                return False
            self.collections.pop(namespace, None)
            self._unregister(namespace)
            return True
        self.collections.pop(namespace, None)
        try:
            with self._handle.active():
                self.client.delete_collection(f"peter_{namespace}")
            if self.is_knowledge_namespace(namespace):
                self._unregister(namespace)
            return True
        except Exception as e:
            logger.warning(f"VectorMemory: drop_collection('{namespace}') failed: {e}")
            return False

    def count(self, namespace: str) -> int:
        if not self.has_collection(namespace):
            return 0
        return self._get_or_create_collection(namespace).count()

    def get_records(self, namespace: str, ids: List[str]) -> List[Dict[str, Any]]:
        if not ids:
            return []
        ids = list(dict.fromkeys(ids))           # Chroma rejects repeated ids in one get()
        try:
            res = self._with_reader(namespace, lambda c: c.get(ids=ids, include=["documents", "metadatas", "embeddings"]))
        except Exception as e:
            logger.warning(f"VectorMemory.get_records failed in '{namespace}': {e}")
            raise MemoryReadError(f"could not read '{namespace}': {e}") from e
        raw = res.get("embeddings")
        embs = raw if raw is not None else []
        out = []
        for i, rid in enumerate(res["ids"]):
            out.append({
                "id": rid,
                "document": res["documents"][i],
                "metadata": res["metadatas"][i],
                "embedding": list(embs[i]) if i < len(embs) else [],
            })
        return out

    def update_metadata(self, namespace: str, doc_id: str, **fields: Any) -> bool:
        coll = self._get_or_create_collection(namespace)
        try:
            res = coll.get(ids=[doc_id])
            if not res or not res.get("metadatas"):
                return False
            meta = dict(res["metadatas"][0] or {})
            for k, v in fields.items():
                if isinstance(v, (str, int, float, bool)):
                    meta[k] = v
            coll.update(ids=[doc_id], metadatas=[meta])
            return True
        except Exception as e:
            logger.warning(f"VectorMemory.update_metadata failed for {doc_id}: {e}")
            return False

    def embed(self, texts: List[str]) -> List[List[float]]:
        vecs = self.embed_fn(list(texts))
        return [list(map(float, v)) for v in vecs]

    def centroid(self, namespace: str) -> Optional[List[float]]:
        """Mean of the (L2-normalised) embeddings in a collection, or None if empty."""
        recs = self.get_all_records(namespace)
        vecs = [r["embedding"] for r in recs if r.get("embedding")]
        if not vecs:
            return None
        import numpy as np
        arr = np.asarray(vecs, dtype=float)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mean = (arr / norms).mean(axis=0)
        n = float(np.linalg.norm(mean)) or 1.0
        return (mean / n).tolist()

    # ------------------------------------------------------------------
    # Entity index: one vector per entity / abstraction label
    # ------------------------------------------------------------------

    @staticmethod
    def _alias_vec_id(node_id: str, alias: str) -> str:
        return f"{node_id}::alias::{hashlib.sha1(alias.strip().lower().encode('utf-8')).hexdigest()[:10]}"

    def index_entity(self, node_id: str, label: str, kind: str = "entity", aliases: Any = ()) -> None:
        """One vector for the label plus one per alias (all pointing at node_id), so a topic is
        found by meaning under any of its names ('CSE' -> Colombo Stock Exchange)."""
        coll = self._get_or_create_collection(self.INDEX_NAMESPACE)
        meta = {"node_id": node_id, "kind": kind, "label": label}
        ids, docs, metas = [node_id], [label], [meta]
        seen = {(label or "").strip().lower()}
        for a in aliases or ():
            a = (a or "").strip()
            if not a or a.lower() in seen:
                continue
            seen.add(a.lower())
            ids.append(self._alias_vec_id(node_id, a))
            docs.append(a)
            metas.append({**meta, "alias": a})
        try:
            # Drop this node's previous alias vectors first: an alias that was removed or merged
            # away must stop matching (upsert alone only ever added names)
            coll.delete(where={"node_id": node_id})
            coll.upsert(ids=ids, documents=docs, metadatas=metas)
        except Exception as e:
            logger.warning(f"VectorMemory.index_entity failed for {node_id}: {e}")

    def unindex_entity(self, node_id: str) -> None:
        try:
            coll = self._get_or_create_collection(self.INDEX_NAMESPACE)
            coll.delete(ids=[node_id])
            coll.delete(where={"node_id": node_id})       # its alias vectors
        except Exception:
            pass

    def search_entities(self, text: str, n_results: int = 3) -> List[Dict[str, Any]]:
        """Semantic lookup of entity/abstraction nodes by label or alias. One result per node
        (its best-matching name). Never touches access stats."""
        coll = self._get_or_create_collection(self.INDEX_NAMESPACE)
        total = coll.count()
        if total == 0:
            return []
        try:
            res = self._with_reader(self.INDEX_NAMESPACE, lambda c: c.query(query_texts=[text], n_results=min(max(n_results * 3, n_results + 4), total)))
        except Exception as e:
            logger.warning(f"VectorMemory.search_entities failed: {e}")
            return []
        best: Dict[str, Dict[str, Any]] = {}
        for i, vid in enumerate(res["ids"][0]):
            meta = res["metadatas"][0][i] or {}
            dist = res.get("distances", [[0.0]])[0][i]
            nid = str(meta.get("node_id") or vid)
            score = 1.0 - float(dist)
            if nid not in best or score > best[nid]["score"]:
                best[nid] = {"node_id": nid, "label": meta.get("label", ""), "kind": meta.get("kind", "entity"),
                             "score": score, "via_alias": meta.get("alias") or None}
        return sorted(best.values(), key=lambda h: (-h["score"], h["node_id"]))[:n_results]
