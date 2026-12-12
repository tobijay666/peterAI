# Environment Variables Reference

Generated from .env.example.

```env
# ---- LLM Provider Keys ----
NVIDIA_API_KEY=
GROQ_API_KEY=
OPENROUTER_API_KEY=
HF_API_KEY=

# ---- Filesystem Security Scope ----
PETER_WORKSPACE=D:\Peter_Workspace
FS_READ_ROOT=D:\
FS_READ_ALLOWLIST=
FS_AUDIT_LOG=data/fs_audit.log

# ---- Voice & TTS Settings ----
TTS_ENABLED=true
TTS_RATE=150
TTS_VOLUME=1.0
TTS_VOICE_ID=

# ---- Memory Settings ----
# Decay eviction of conversation memories (memory/eviction.py):
#   retention = importance x 0.5^(idle_days / MEMORY_HALF_LIFE_DAYS) x (1 + 0.25 ln(1 + uses))
#   an unpinned memory idle for at least MEMORY_MIN_IDLE_DAYS goes once retention < MEMORY_IMPORTANCE_THRESHOLD
#   (ordinary memory ~4 weeks unused, important ~8 weeks, pinned never)
MEMORY_EVICTION_MODE=decay
MEMORY_HALF_LIFE_DAYS=30
MEMORY_MIN_IDLE_DAYS=7
MEMORY_IMPORTANCE_THRESHOLD=0.3
MEMORY_EVICTION_INTERVAL_HOURS=24
# MEMORY_MAX_AGE_DAYS is still read as the half-life if MEMORY_HALF_LIFE_DAYS is not set.
# MEMORY_MIN_ACCESS_COUNT is no longer used (use count is part of the retention score).

# ---- Git Workflow Settings ----
GIT_REMOTE_PUSH_ENABLED=false
GIT_DEFAULT_BRANCH=main

# ---- System Logging & Probing ----
LOG_LEVEL=INFO
NO_COLOR=
HEALTH_PROBE_INTERVAL_SEC=600
HEALTH_COOLDOWN_SEC=300

# ---- Async Task Queue & Provider Reliability ----
COMPLETION_TIMEOUT_SEC=90
NUM_TASK_WORKERS=2

# ---- Evolution & Learning Loop (v1.3.0) ----
# EVOLUTION_MODE: active (consolidate, merge, prune, evict) | shadow (report only, change nothing) | off
# Default: active. In shadow mode Peter never forgets or tidies anything on his own.
EVOLUTION_MODE=active
# Maximum tokens to spend on auto-recalled context injected into the planner.
RECALL_TOKEN_BUDGET=1200

# Cognitive memory: optional alternative to config/cognition.yaml (tests / smoke runs)
# PETER_COGNITION_CONFIG=

# ---- Web server & login ----
# AUTH_MODE: jwt (accounts created on the sign-in page) | supabase
AUTH_MODE=jwt
JWT_SECRET=change-me-to-a-long-random-string
JWT_EXPIRE_HOURS=24
# Accounts: people create their own from the sign-in page (stored in data/accounts.db).
# Set ALLOW_SIGNUP=false to stop new sign-ups; existing accounts can still sign in.
ALLOW_SIGNUP=true
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173

# ---- New features (all default to the safe value) ----
# CHAT_STREAMING: stream approved sentences into the chat as Peter writes them
CHAT_STREAMING=true
# MIND_V2: new mind controls (filters, time-lapse, thought replay)
MIND_V2=true
# PROACTIVITY_MODE: off | shadow (log only) | on (Insights inbox + limited toasts)
PROACTIVITY_MODE=on
# VOICE_MODE: off | shadow (transcribe and log only) | on
VOICE_MODE=on

# ---- Voice models (only when VOICE_MODE is not off) ----
# Speech-to-text: faster-whisper model name or a local folder path
STT_MODEL=small.en
STT_DEVICE=cpu
STT_COMPUTE=int8
# Allow faster-whisper to download STT_MODEL from Hugging Face on first use
STT_ALLOW_DOWNLOAD=true
VOICE_MAX_UTTERANCE_S=30
# Text-to-speech: Piper (python scripts/setup_voice.py downloads the voice)
TTS_BACKEND=piper
PIPER_MODEL=models/piper/en_GB-alan-medium.onnx
# Kokoro is optional and NOT in requirements-voice.txt: it needs NumPy 2, which breaks
# ChromaDB 0.4.x. Only if your environment already runs NumPy 2 + ChromaDB >= 0.5:
#   pip install kokoro-onnx, download its model files, then set TTS_BACKEND=kokoro and
#   KOKORO_MODEL=models/kokoro/kokoro-v1.0.onnx  KOKORO_VOICES=models/kokoro/voices-v1.0.bin  KOKORO_VOICE=bm_george
```
