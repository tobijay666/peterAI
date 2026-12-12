# Peter AI — Multi-Agent AI Assistant Harness

Peter is a locally-executing, multi-agent AI assistant harness designed for Sir Anton. It coordinates a fleet of specialist agents (**Researcher**, **FileSystem**, **Librarian**, **DevOps**, **QA**, **Voice**) orchestrated by a central conversational front-end named **Peter**.

## Quick start (any computer: Windows, macOS or Linux)

You need **Python 3.10+**, **Node.js 18+** (https://nodejs.org, LTS) and **Git**.

```bash
git clone https://github.com/tobijay666/peterAI.git
cd peterAI
git checkout visualization2
python setup_peter.py        # once: virtual env, packages, web console, .env (asks for an API key)
python run_peter.py          # starts Peter and opens http://localhost:8000
```
In the browser choose **Create an account**, then sign in. Every account has its own private memory.

Peter needs a language model: either an API key (setup asks; a free Groq key from
https://console.groq.com/keys is enough), or Ollama on the same computer
(https://ollama.com/download, then `ollama pull qwen3:8b`). Keys stay in `.env`, which is never committed.
On Windows use `py` instead of `python` if `python` opens the Microsoft Store.

## How to Work in the REPO:
1. Create a branch for your self or for a given ISSUE. 
2. Once the update or the fix has been provided the work can be published as a PR, to the "working" Branch.
3. The "Main" branch is not to be tampered with until the "working" branch is 100% working.
4. Peter will be deployed through the main branch. 
5. in case of a dire situation please don't do anything. 


## Architecture & Features

- **Conversational REPL**: Peter greets and interacts respectfully ("Sir" / "Mr. Anton").
- **Specialist Fleet**: Orchestration via OpenAI function calling and tool delegation.
- **Fail-Soft LLM Routing**: 4 providers (NVIDIA, Groq, OpenRouter, HuggingFace) with 3+ model ladders per provider and automatic circuit breaker fallback.
- **Dual Memory Subsystem**:
  - Vector Store: ChromaDB with 7 namespaced collections and local embeddings (`all-MiniLM-L6-v2`).
  - Graph Store: SQLite graph DB tracking task lineage and cross-agent relationships.
  - Decay Eviction: 24-hour background worker preserving pinned records.
- **Security Guardrails Engine**: Dynamic security rules protecting against path traversal (`../`), credential leakage (`.env`), system directory access, and destructive commands.
- **Non-Blocking TTS**: pyttsx3 voice queue worker with Windows COM support.

## Getting Started

### 1. Prerequisites
- Python 3.10+
- Git

### 2. Installation
```bash
# Clone or navigate to directory
cd d:/peterAI

# Create virtual environment
python -m venv .venv

# Activate environment (Windows)
.venv\Scripts\activate

# Install everything (core, web server, voice, tests) INSIDE the venv
pip install -r requirements-all.txt
python -m playwright install chromium      # browser for the UI smoke test

# Download the voice models (Piper TTS + Whisper STT, ~520 MB, once)
python scripts/setup_voice.py

# Web console packages (Node.js 18+)
cd web && npm install && cd ..
```

### 3. Environment Configuration
Copy `.env.example` to `.env`, then fill in at least one LLM API key (or run Ollama locally) and a long random `JWT_SECRET`:
```bash
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(48))"     # a value for JWT_SECRET
```
There are no users to configure: open the web console and choose **Create an account**.
Accounts are stored in `data/accounts.db`; set `ALLOW_SIGNUP=false` to stop new sign-ups.
Feature switches (all in `.env`): `VOICE_MODE`, `PROACTIVITY_MODE` (`off | shadow | on`), `CHAT_STREAMING`, `MIND_V2`.

### 4. Running Peter AI
Web console (recommended):
```bash
cd web && npm run build && cd ..
uvicorn server.app:app --port 8000          # open http://localhost:8000
```
Development with live reload: run `uvicorn server.app:app --reload --port 8000` and, in a second terminal, `cd web && npm run dev` (open http://localhost:5173).
The microphone only works on `localhost` or HTTPS.

Terminal REPL:
```bash
python peter.py
```

## Running Tests
The test suite verifies core guardrails, tool execution logic, and end-to-end asynchronous agent workflows to ensure system reliability and security.

To verify each test module separately, you can run the following commands:

**1. Unit Tests:** Validates core functions, filesystem security boundaries, memory store pinning, and agent logic.
```bash
python -m pytest tests/unit -v
```

**2. Property Tests:** Fuzzes the system's security guardrails against edge cases using Hypothesis to guarantee stability.
```bash
python -m pytest tests/property -v
```

**3. Integration Tests:** Simulates end-to-end asynchronous task decomposition, background worker execution, and system compilation.
```bash
python -m pytest tests/integration -v
```

**Run Full Test Suite:**
```bash
python -m pytest tests/unit tests/property tests/integration -v
```

## Developer Documentation
Developer plans and architecture specifications are saved in `DevNotes/` (ignored by git).
- `DevNotes/ImplementationPlan.md`
- `DevNotes/SRAS.md`
