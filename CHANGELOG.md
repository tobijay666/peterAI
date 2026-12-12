# Changelog

All notable changes to Peter AI will be documented in this file.

## [Unreleased] - one connected knowledge graph, live (visualization2, December 2026)

- **Fast background thinking.** Topic spotting, sufficiency, curiosity, claim extraction and
  subject naming use `routing.utility_policy` (Groq, NVIDIA, then the local model) with
  thinking switched off; Peter's answer keeps qwen3's thinking. A timeout cools a model down
  for 120 s instead of dropping it for the session; an API error is never sent twice.
  Wikipedia is the last search fallback. Ollama is in every agent's ladder.
- **Every node reaches Peter.** Topics are born wired in (Peter -> subject -> topic) before
  research reads a page; failed research keeps a waiting topic; questions hang under their
  topic or stay queued without a node; `memory/connectivity.py` repairs older memories at
  sign-in, after each turn and in every sleep. Unplaceable topics go under "General knowledge".
- **Every search teaches.** General subjects ("hobbies") are topics; the Researcher agent's
  pages become facts with sources in the topic's vector store.
- **Peter traverses his graph.** Two-hop spreading activation over weighted edges, strongest
  first; edges that carry useful activation get stronger (and fade unused); `memory_explore`
  tool. Only facts placed in the prompt are touched (recall p95 115 ms in the soak).
- **Conversation history** per user (`chats.db`): reloads with the page, a sign-in or a restart,
  and gives Peter the last six exchanges as short-term context.
- **Real-time mind view:** facts appear as they are stored, recall shows activation, strengthened
  edges pulse, the player keeps up with bursts; new topics are not drawn as fading.
- **Your name, and Peter's thinking.** Peter calls the signed-in user by their name; qwen3's
  thinking streams in a "Thinking..." block that folds away when the answer starts.

## [Unreleased] - memory reliability (visualization2, December 2026)

### Upgrading - read this first
- **Set `EVOLUTION_MODE=active` in your `.env`.** In `shadow` mode the nightly / idle cycle only
  reports and Peter never consolidates, prunes or evicts anything. (The default is now `active`.)
- **Stop Peter, then clean old data once:** `python scripts/dedupe_memory.py` (dry run) and
  `python scripts/clean_topics.py` (dry run); add `--apply` to each when the report looks right.
  Both back up every store before changing it.
- **First start after upgrading** moves each store's per-topic Chroma collections into one shared
  collection (backup in `<store>/../backups/chroma_before_shared_knowledge_*`). Ids, metadata and
  embeddings are kept; nothing is re-embedded.
- New `.env` settings: `MEMORY_HALF_LIFE_DAYS`, `MEMORY_MIN_IDLE_DAYS` (see `.env.example`);
  `PETER_DATA_DIR` moves all runtime data (default `./data`).

### Fixed
- Topic stores became unreadable on Windows ("Error creating hnsw segment reader: Nothing found
  on disk"): ChromaDB's HNSW reader cache (102 collections on Windows) filled up with one
  collection per topic. All topic knowledge now lives in one shared collection; a stale reader
  is also recovered by reopening the client.
- Failed reads returned an empty list, so dedupe checks wrote everything again: they now raise.
- Every chat turn was stored twice; identical text is stored once per namespace; graph edges,
  skills, alias vectors and the legacy import no longer duplicate; one bootstrap per user.
- Nothing was ever forgotten: the eviction rule could not match a normal memory, recall kept
  every near-miss alive, pruning could only remove leaves. Decay eviction, `memory_forget`, a
  full reset (`POST /api/memory/reset`; "clear all" in the memory browser) now work.
- The learning loop never closed: skill hints were never written, every turn was logged as a
  success, error replies were learned, skills could not be retired.
- Harmful phrases ("kill yourself") could become topics and be researched on the web.
- Tests wrote into `data/`; snapshots copied a live Chroma folder; the trace log grew in the
  repo root (now `data/logs/`, rotating).

### Added (ported from production / Tooltests)
- Ollama provider (local, first in Peter's policy), per-provider timeouts, code-execution tools
  (CLI only, limited to the workspace folder), and the Tooltests unit tests.

## [1.0.0] - 2026-09-19

### Added
- Multi-agent architecture with Peter as primary orchestrator and 6 specialists (Researcher, FileSystem, Librarian, DevOps, QA, Voice).
- Multi-provider LLM router supporting NVIDIA, Groq, OpenRouter, and HuggingFace with model ladders and automatic failover.
- ChromaDB vector memory with 7 namespaced collections and sentence-transformer embeddings.
- SQLite graph store for task lineage tracking.
- 24-hour background decay memory eviction scheduler.
- Security guardrail engine blocking path traversal, credential leakage, system directory access, and destructive commands.
- Non-blocking TTS worker thread using pyttsx3 with COM support.
- FileSystem tool isolation restricting writes to workspace boundary.
- Mandatory QA gate in DevOps git commit tool.
- DevNotes directory structure for architectural documentation.
