"""Duplex voice over WebSocket (phase V).

    /ws/voice?token=<jwt>

The browser does the hard parts (echo cancellation, voice-activity detection,
barge-in timing); the server transcribes, runs the turn and speaks.

Client → server
    binary frame                 one utterance: little-endian int16 PCM, 16 kHz mono
    {"type": "interrupt", "heard_ms": n}     the user talked over Peter: stop now
    {"type": "speak", "text": "…"}           read a chat answer aloud (always spoken)
    {"type": "options", "speak": bool}       speak conversation replies or not

Server → client
    {"type": "state", "state": "listening|transcribing|thinking|speaking"}
    {"type": "transcript", "text": "…"}
    {"type": "sentence", "turn_id", "index", "text"}       one approved sentence
    {"type": "audio", "turn_id", "index", "sample_rate"}   then ONE binary frame (int16 PCM)
    {"type": "turn_end", "turn_id", "text", "interrupted": bool}
    {"type": "error", "message": "…"}

Safety: spoken input goes through the same input guardrail as typed text (it
becomes text and enters peter.run). Sentences reach TTS only after the output
guardrail approved them: BaseAgent checks every streamed piece, and the session
checks again, cumulatively, everything it sends or speaks (so a reply that was
never streamed, or a turn runner that bypasses BaseAgent, is still guarded).
Audio is never written to disk. VOICE_MODE=off refuses the socket (close code
4403 after accept); shadow transcribes but runs no turn.

Concurrency: each session runs its turn in its own thread (turns are I/O bound
and must not queue behind other users' turns). Speech recognition and TTS
backends serialise on their own model locks. One voice session per user: a new
connection takes over and the old one is closed with 4409. Waiting for the
user's turn lock is cancellable.

After an interrupt nothing more of that turn is sent: queued frames are purged
and late ones dropped, and turn_end.text is the part the user actually heard
(from heard_ms and the duration of each sentence's audio).
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from core import features
from core.logger import logger
from core.user_context import UserContext
from llm.streaming import StreamCancelled
from server.auth import get_ws_user

router = APIRouter(tags=["voice"])

SAMPLE_RATE_IN = 16000
MAX_UTTERANCE_S = float(os.getenv("VOICE_MAX_UTTERANCE_S", "30"))
MAX_UTTERANCE_BYTES = int(MAX_UTTERANCE_S * SAMPLE_RATE_IN * 2)
MIN_UTTERANCE_BYTES = int(0.25 * SAMPLE_RATE_IN * 2)      # under 250 ms is a click, not speech
MAX_SPEAK_CHARS = 4000
TURN_RUNNER: Optional[Callable[..., Any]] = None      # tests replace the Peter turn
STT_RETRY_S = float(os.getenv("STT_RETRY_S", "120"))    # retry a failed STT load after this long
BLOCKED_SPOKEN = "I can't share that."


# ───────────────────────────────────────────────────────────── backends #

class STTBackend:
    name = "none"

    def transcribe(self, pcm16: bytes) -> str:  # pragma: no cover - interface
        raise NotImplementedError


class FasterWhisperSTT(STTBackend):
    name = "faster-whisper"

    def __init__(self) -> None:
        from faster_whisper import WhisperModel   # imported lazily: heavy
        model = os.getenv("STT_MODEL", "small.en")
        # Never download a model in the middle of someone's utterance: use local files
        # (a path in STT_MODEL or the HF cache) unless downloads are explicitly allowed.
        allow_dl = os.getenv("STT_ALLOW_DOWNLOAD", "").strip().lower() in ("1", "true", "yes", "on")
        self._model = WhisperModel(model, device=os.getenv("STT_DEVICE", "cpu"),
                                   compute_type=os.getenv("STT_COMPUTE", "int8"), local_files_only=not allow_dl)
        self._lock = threading.Lock()

    def transcribe(self, pcm16: bytes) -> str:
        audio = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        with self._lock:   # one decode at a time per model instance
            segments, _info = self._model.transcribe(audio, language="en", beam_size=1, vad_filter=False)
            return " ".join(s.text.strip() for s in segments).strip()


class TTSBackend:
    name = "none"
    voice_name = ""

    def synthesize(self, text: str) -> Tuple[bytes, int]:  # pragma: no cover - interface
        raise NotImplementedError


class KokoroTTS(TTSBackend):
    """Optional alternative (TTS_BACKEND=kokoro). kokoro-onnx requires NumPy >= 2, which
    breaks older ChromaDB installs, so it is not part of the shared requirements."""
    name = "kokoro"

    def __init__(self) -> None:
        from kokoro_onnx import Kokoro
        model = os.getenv("KOKORO_MODEL", "models/kokoro/kokoro-v1.0.onnx")
        voices = os.getenv("KOKORO_VOICES", "models/kokoro/voices-v1.0.bin")
        if not (os.path.exists(model) and os.path.exists(voices)):
            raise FileNotFoundError(f"Kokoro model files missing ({model}, {voices})")
        self._k = Kokoro(model, voices)
        self.voice_name = os.getenv("KOKORO_VOICE", "bm_george")
        self._lock = threading.Lock()

    def synthesize(self, text: str) -> Tuple[bytes, int]:
        with self._lock:
            samples, sr = self._k.create(text, voice=self.voice_name, speed=float(os.getenv("KOKORO_SPEED", "1.0")),
                                         lang="en-gb" if self.voice_name.startswith("b") else "en-us")
        pcm = np.clip(samples, -1.0, 1.0)
        return (pcm * 32767).astype("<i2").tobytes(), int(sr)


class PiperTTS(TTSBackend):
    """Piper neural TTS (default). Depends only on onnxruntime, so it never forces
    a NumPy or ChromaDB upgrade on the shared environment."""
    name = "piper"

    def __init__(self) -> None:
        from piper import PiperVoice   # type: ignore
        model = _piper_model_path()
        if model is None:
            raise FileNotFoundError("no Piper voice found (run: python scripts/setup_voice.py)")
        self._v = PiperVoice.load(str(model))
        self.voice_name = model.name.rsplit(".", 1)[0]
        self._lock = threading.Lock()

    def synthesize(self, text: str) -> Tuple[bytes, int]:
        with self._lock:
            chunks = list(self._v.synthesize(text))
        pcm = b"".join(getattr(c, "audio_int16_bytes", b"") for c in chunks)
        sr = int(getattr(chunks[0], "sample_rate", 22050)) if chunks else 22050
        return pcm, sr


def _piper_model_path() -> "Optional[Path]":
    """PIPER_MODEL if it exists, else the first voice in models/piper/."""
    from pathlib import Path
    explicit = os.getenv("PIPER_MODEL", "models/piper/en_GB-alan-medium.onnx")
    p = Path(explicit)
    if p.is_file():
        return p
    folder = p.parent if str(p.parent) not in ("", ".") else Path("models/piper")
    if folder.is_dir():
        for cand in sorted(folder.glob("*.onnx")):
            if Path(str(cand) + ".json").is_file():
                return cand
    return None


_stt: Optional[STTBackend] = None
_tts: Optional[TTSBackend] = None
_tts_tried = False
_backend_lock = threading.Lock()
# STT status: "unknown" (not tried) | "loading" | "ready" | "failed" | "missing" (not installed)
_stt_state: Dict[str, Any] = {"state": "unknown", "reason": "", "failed_at": 0.0}
_stt_load_lock = threading.Lock()


def _faster_whisper_installed() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("faster_whisper") is not None
    except Exception:
        return False


def get_stt() -> Optional[STTBackend]:
    """The STT backend, loading it if needed. A failed load is retried after STT_RETRY_S."""
    global _stt
    if _stt is not None:
        return _stt
    with _stt_load_lock:
        if _stt is not None:
            return _stt
        st = _stt_state["state"]
        if st == "failed" and time.time() - _stt_state["failed_at"] < STT_RETRY_S:
            return None
        if not _faster_whisper_installed():
            _stt_state.update(state="missing", reason="faster-whisper is not installed on the server.")
            return None
        _stt_state.update(state="loading", reason="")
        try:
            _stt = FasterWhisperSTT()
            _stt_state.update(state="ready", reason="")
            logger.info("[voice] STT ready (faster-whisper)")
        except Exception as e:
            _stt_state.update(state="failed", reason=f"Speech recognition model could not load: {e}"[:300],
                              failed_at=time.time())
            logger.warning(f"[voice] STT unavailable: {e}")
        return _stt


def start_stt_warmup() -> None:
    """Load STT in the background at startup (not at the first utterance)."""
    if features.voice_mode() == "off" or _stt is not None or _stt_state["state"] in ("loading", "ready"):
        return
    if not _faster_whisper_installed():
        _stt_state.update(state="missing", reason="faster-whisper is not installed on the server.")
        return
    _stt_state.update(state="loading", reason="")
    threading.Thread(target=get_stt, name="stt-warmup", daemon=True).start()


def get_tts() -> Optional[TTSBackend]:
    global _tts, _tts_tried
    with _backend_lock:
        if not _tts_tried:
            _tts_tried = True
            # TTS_BACKEND: piper (default) | kokoro | auto. Kokoro needs NumPy 2 and is
            # therefore NOT in requirements-voice.txt; it is used only if you install it yourself.
            choice = os.getenv("TTS_BACKEND", "piper").strip().lower()
            order = {"kokoro": (KokoroTTS, PiperTTS), "auto": (PiperTTS, KokoroTTS)}.get(choice, (PiperTTS,))
            for cls in order:
                try:
                    _tts = cls()
                    logger.info(f"[voice] TTS ready ({cls.name})")
                    break
                except Exception as e:
                    logger.info(f"[voice] {cls.name} TTS unavailable: {e}")
        return _tts


def set_backends(stt: Optional[STTBackend], tts: Optional[TTSBackend]) -> None:
    """Tests inject fakes here."""
    global _stt, _tts, _tts_tried
    with _backend_lock:
        _stt, _tts, _tts_tried = stt, tts, True
        if stt is not None:
            _stt_state.update(state="ready", reason="")
        else:
            _stt_state.update(state="failed", reason="Speech recognition is not available.", failed_at=time.time())


def stt_status() -> Tuple[Any, str]:
    """(stt, reason) for /api/config: True when ready, "loading" while loading, else False."""
    st = _stt_state["state"]
    if _stt is not None or st == "ready":
        return True, ""
    if st == "loading":
        return "loading", "Speech recognition is loading."
    if st == "unknown":
        if not _faster_whisper_installed():
            return False, "faster-whisper is not installed on the server."
        return "loading", "Speech recognition has not loaded yet."
    return False, _stt_state.get("reason") or "Speech recognition is not available."


def capabilities() -> Dict[str, Any]:
    tts = get_tts() if features.voice_mode() != "off" else None
    stt, reason = stt_status()
    return {"stt": stt, "stt_reason": reason, "tts": tts is not None, "tts_backend": tts.name if tts else None,
            "voice_name": tts.voice_name if tts else None, "max_utterance_s": MAX_UTTERANCE_S}


_guard: Any = None


def _output_guard() -> Any:
    """The output guardrail the session applies to everything it sends or speaks."""
    global _guard
    if _guard is None:
        from pathlib import Path
        from core.guardrails import GuardrailManager
        _guard = GuardrailManager(str(Path(__file__).resolve().parent.parent / "config" / "guardrails.json"))
    return _guard


def _acquire_turn_lock(lock: Any, cancel: Callable[[], bool], poll_s: float = 0.05) -> None:
    """Wait for the user's turn lock, but give up at once if the turn is cancelled."""
    while not lock.acquire(timeout=poll_s):
        if cancel():
            raise StreamCancelled()


def _note_activity(user: UserContext) -> None:
    """A spoken turn counts as a message: no proactive toast talks over it, and a
    return after a long absence earns the digest (same as typing in the chat)."""
    try:
        from server.idle import idle_tracker
        idle_tracker.mark_active(user.user_id)
    except Exception:
        pass
    try:
        from engine.proactivity import engine_for
        eng = engine_for(user)
        eng.note_message()
        eng.mark_active()
    except Exception as e:
        logger.debug(f"[voice] proactivity bookkeeping skipped: {e}")


_sessions: Dict[str, "VoiceSession"] = {}
_sessions_lock = threading.Lock()


# ───────────────────────────────────────────────────────────── session #

class VoiceSession:
    """One browser connection: at most one turn at a time, cancellable."""

    def __init__(self, ws: WebSocket, user: UserContext, loop: asyncio.AbstractEventLoop,
                 run_turn: Optional[Callable[..., Any]] = None) -> None:
        self.ws = ws
        self.user = user
        self.loop = loop
        self.out: "asyncio.Queue[Any]" = asyncio.Queue(maxsize=256)
        self.cancel_event = threading.Event()
        self.busy = False
        self.speak = True
        self.closed = False
        self.gen = 0                 # incremented per turn / read-aloud (worker thread)
        self.dropped_gen = 0         # frames of generations <= this are never sent (loop thread)
        self.heard_ms: Optional[float] = None
        self.pending: Optional[bytes] = None    # one utterance said while a turn was winding down
        self._run_turn = run_turn or TURN_RUNNER or self._default_run_turn

    # thread-safe send from worker threads
    def send_json(self, msg: Dict[str, Any], gen: Optional[int] = None) -> None:
        self._call(self._put, ("json", msg, gen))

    def send_audio(self, header: Dict[str, Any], pcm: bytes, gen: Optional[int] = None) -> None:
        self._call(self._put, ("audio", (header, pcm), gen))

    def _call(self, fn: Callable[..., Any], *args: Any) -> None:
        try:
            self.loop.call_soon_threadsafe(fn, *args)
        except RuntimeError:
            pass   # loop closed: the socket is gone

    def _stale(self, gen: Optional[int]) -> bool:
        return gen is not None and gen <= self.dropped_gen

    def _put(self, item: Any) -> None:
        if self._stale(item[2]):
            return            # a frame of an interrupted turn: never send it
        try:
            self.out.put_nowait(item)
        except asyncio.QueueFull:
            logger.warning("[voice] outbound queue full; dropping a frame")

    async def sender(self) -> None:
        while True:
            kind, payload, gen = await self.out.get()
            if self._stale(gen):
                continue
            if kind == "json":
                await self.ws.send_text(json.dumps(payload))
            else:
                header, pcm = payload
                await self.ws.send_text(json.dumps(header))
                await self.ws.send_bytes(pcm)

    def interrupt(self, heard_ms: Any = None) -> None:
        """Loop thread: stop the current turn and drop everything of it still queued."""
        try:
            self.heard_ms = max(0.0, float(heard_ms)) if heard_ms is not None else None
        except (TypeError, ValueError):
            self.heard_ms = None
        self.cancel_event.set()
        self.dropped_gen = self.gen
        kept = []
        while True:
            try:
                item = self.out.get_nowait()
            except asyncio.QueueEmpty:
                break
            if not self._stale(item[2]):
                kept.append(item)
        for item in kept:
            self.out.put_nowait(item)

    def ws_close_takeover(self) -> None:
        """Loop thread: another connection of the same user took over voice."""
        async def _close() -> None:
            try:
                await self.ws.send_text(json.dumps({"type": "error", "message": "Voice moved to another tab or window."}))
                await self.ws.close(code=4409)
            except Exception:
                pass
        asyncio.ensure_future(_close())

    def _start(self, target: Callable[..., None], *args: Any) -> None:
        """Run a turn in its own thread: turns are I/O bound and must never wait
        behind other users' turns in a shared pool."""
        threading.Thread(target=target, args=args, name=f"voice-{self.user.user_id[:12]}", daemon=True).start()

    def submit_utterance(self, pcm16: bytes) -> None:
        """Loop thread: start a turn, or keep the utterance for when this one ends."""
        if self.busy:
            self.pending = pcm16          # newest wins; it runs as soon as the current turn ends
            return
        self.busy = True
        self._start(self.handle_utterance, pcm16)

    def submit_speak(self, text: str) -> None:
        if self.busy:
            self.send_json({"type": "error", "message": "Peter is busy. Try again when he has finished."})
            return
        self.busy = True
        self._start(self.handle_speak, text)

    def _finish_turn(self) -> None:
        """Loop thread, after a turn: free the session, then run a pending utterance or say listening."""
        self.busy = False
        nxt, self.pending = self.pending, None
        if nxt is not None and not self.closed:
            self.busy = True
            self._start(self.handle_utterance, nxt)
        else:
            self._put(("json", {"type": "state", "state": "listening"}, None))

    # ── a turn ───────────────────────────────────────────── #
    @staticmethod
    def _default_run_turn(user: UserContext, text: str, on_sentence: Callable[[str, str], None],
                          cancel: Callable[[], bool]) -> Tuple[str, Optional[str]]:
        from server.peter_pool import pool
        peter, _g, _r, learning = pool.get_or_create(user)
        lock = pool.turn_lock(user.user_id)
        _acquire_turn_lock(lock, cancel)
        try:
            peter.last_turn_id = None
            response = peter.run(user_input=text, on_sentence=on_sentence, cancel=cancel)
            turn_id = getattr(peter, "last_turn_id", None)
        finally:
            lock.release()
        try:
            import uuid
            from agents.base import is_canned_reply
            if not is_canned_reply(response):        # never learn a failed turn's fixed reply
                learning.on_turn(text, response, str(uuid.uuid4()))
        except Exception:
            pass
        try:   # spoken turns are part of the conversation history too
            from agents.base import is_canned_reply as _canned
            from server.chat_store import store_for
            store_for(user).add_turn(text, response, turn_id=turn_id, source="voice", error=_canned(response))
        except Exception:
            pass
        return response, turn_id

    def handle_utterance(self, pcm16: bytes) -> None:
        """Runs in the session's turn thread."""
        self.cancel_event.clear()
        self.heard_ms = None
        try:
            stt = get_stt()
            if stt is None:
                _ok, reason = stt_status()
                self.send_json({"type": "error", "message": reason or "Speech recognition is not available."})
                return
            self.send_json({"type": "state", "state": "transcribing"})
            text = stt.transcribe(pcm16).strip()
            if not text:
                return
            self.send_json({"type": "transcript", "text": text})
            if features.voice_mode() != "on":
                logger.info(f"[voice:shadow] user={self.user.user_id} said: {text[:80]}")
                return
            self._run(text)
        except Exception as e:
            logger.error(f"[voice] utterance failed: {e}")
            self.send_json({"type": "error", "message": "Something went wrong handling that. Please try again."})
        finally:
            self._call(self._finish_turn)     # busy is cleared BEFORE "listening" is sent

    def handle_speak(self, text: str) -> None:
        """Read an existing answer aloud (no turn). Always spoken: the user asked for it."""
        self.cancel_event.clear()
        self.gen += 1
        gen = self.gen
        turn_id = f"readaloud-{gen}"
        try:
            from llm.streaming import SentenceSplitter
            sp = SentenceSplitter()
            sentences = sp.feed(text[:MAX_SPEAK_CHARS]) + sp.flush()
            guard, released = _output_guard(), ""
            self.send_json({"type": "state", "state": "speaking"})
            for i, s in enumerate(sentences):
                if self.cancel_event.is_set():
                    break
                released = (released + " " + s).strip()
                if not guard.check_output(released).allowed:
                    break
                self._speak_sentence(turn_id, i, s, gen, force=True)
            self.send_json({"type": "turn_end", "turn_id": turn_id, "text": "",
                            "interrupted": self.cancel_event.is_set()})
        except Exception as e:
            logger.error(f"[voice] read-aloud failed: {e}")
        finally:
            self._call(self._finish_turn)

    def _speak_sentence(self, turn_id: str, index: int, sentence: str, gen: int, force: bool = False) -> float:
        """Synthesise and send one sentence; returns its audio duration in ms (0 if none)."""
        tts = get_tts() if (self.speak or force) else None
        if tts is None:
            return 0.0
        try:
            pcm, sr = tts.synthesize(_speakable(sentence))
        except Exception as e:
            logger.warning(f"[voice] TTS failed: {e}")
            return 0.0
        if pcm and not self.cancel_event.is_set():
            self.send_audio({"type": "audio", "turn_id": turn_id, "index": index, "sample_rate": sr}, pcm, gen)
            return len(pcm) / 2 / max(1, sr) * 1000.0
        return 0.0

    def _run(self, text: str) -> None:
        _note_activity(self.user)
        self.gen += 1
        gen = self.gen
        sent: List[Tuple[str, float]] = []        # (sentence, audio ms) in order
        state: Dict[str, Any] = {"index": 0, "turn_id": None, "first": True, "released": "", "blocked": False}
        guard = _output_guard()

        def on_sentence(sentence: str, turn_id: str) -> None:
            if self.cancel_event.is_set():
                raise StreamCancelled()
            state["turn_id"] = turn_id or state["turn_id"]
            if state["blocked"] or not sentence.strip():
                return
            # defence in depth: the whole text sent so far must pass the output guardrail
            candidate = state["released"] + sentence
            if not guard.check_output(candidate).allowed:
                state["blocked"] = True
                logger.warning(f"[voice] output blocked for '{self.user.user_id}'")
                sentence = BLOCKED_SPOKEN
            else:
                state["released"] = candidate
            if state["first"]:
                self.send_json({"type": "state", "state": "speaking"}, gen)
                state["first"] = False
            i = state["index"]
            state["index"] += 1
            self.send_json({"type": "sentence", "turn_id": state["turn_id"] or "", "index": i, "text": sentence}, gen)
            sent.append((sentence.strip(), self._speak_sentence(state["turn_id"] or "", i, sentence, gen)))

        self.send_json({"type": "state", "state": "thinking"})
        interrupted = False
        response = ""
        try:
            response, turn_id = self._run_turn(self.user, text, on_sentence, self.cancel_event.is_set)
            state["turn_id"] = state["turn_id"] or turn_id
            if state["index"] == 0 and response:
                # nothing streamed (a runner without streaming, an early return): the reply
                # still goes through the guardrail, piece by piece, before it is sent or spoken
                from llm.streaming import SentenceSplitter
                sp = SentenceSplitter(keep_sep=True)
                for piece in sp.feed(response) + sp.flush():
                    on_sentence(piece, state["turn_id"] or "")
                    if state["blocked"]:
                        break
        except StreamCancelled:
            interrupted = True
        if self.cancel_event.is_set():
            interrupted = True
        if interrupted:
            final = _heard_prefix(sent, self.heard_ms)
        elif state["blocked"]:
            final = (state["released"].strip() + " " + BLOCKED_SPOKEN).strip()
        else:
            final = response if guard.check_output(response or "").allowed else BLOCKED_SPOKEN
        self.send_json({"type": "turn_end", "turn_id": state["turn_id"], "text": final, "interrupted": interrupted})


def _heard_prefix(sent: List[Tuple[str, float]], heard_ms: Optional[float]) -> str:
    """The sentences the user actually heard before talking over Peter. Without audio
    (TTS off) or without a heard_ms, everything shown counts as heard."""
    if heard_ms is None or not any(ms > 0 for _s, ms in sent):
        return " ".join(s for s, _ms in sent)
    out, t = [], 0.0
    for s, ms in sent:
        if t >= heard_ms:
            break
        out.append(s)
        t += ms
    return " ".join(out)


def _speakable(text: str) -> str:
    """Strip markdown and URLs so TTS reads prose, not syntax."""
    import re
    t = re.sub(r"```.*?```", " (code shown in the chat) ", text, flags=re.S)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"[*_`#>|]+", "", t)
    t = re.sub(r"\[\d+\]", "", t)
    return " ".join(t.split())


@router.websocket("/ws/voice")
async def ws_voice(websocket: WebSocket, user: UserContext = Depends(get_ws_user)) -> None:
    await websocket.accept()
    if features.voice_mode() == "off":
        # close AFTER accept, so the browser sees 4403 (a pre-accept close is a 1006)
        await websocket.close(code=4403)
        return
    loop = asyncio.get_running_loop()
    session = VoiceSession(websocket, user, loop)
    with _sessions_lock:   # one voice session per user: the newest connection takes over
        old = _sessions.get(user.user_id)
        _sessions[user.user_id] = session
    if old is not None:
        old.closed = True
        old.cancel_event.set()
        old._call(old.ws_close_takeover)
    sender = asyncio.create_task(session.sender())
    session.send_json({"type": "state", "state": "listening"})
    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            data, text = msg.get("bytes"), msg.get("text")
            if data is not None:
                if len(data) > MAX_UTTERANCE_BYTES:
                    session.send_json({"type": "error", "message": f"That was longer than {int(MAX_UTTERANCE_S)} seconds."})
                    continue
                if len(data) < MIN_UTTERANCE_BYTES or len(data) % 2:
                    continue
                session.submit_utterance(bytes(data))
            elif text is not None:
                try:
                    m = json.loads(text)
                except json.JSONDecodeError:
                    continue
                kind = m.get("type")
                if kind == "interrupt":
                    session.interrupt(m.get("heard_ms"))
                elif kind == "options":
                    session.speak = bool(m.get("speak", True))
                elif kind == "speak" and isinstance(m.get("text"), str):
                    session.submit_speak(m["text"])
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"[voice] socket error for '{user.user_id}': {e}")
    finally:
        session.closed = True
        session.cancel_event.set()          # stop any turn still running for this socket
        sender.cancel()
        with _sessions_lock:
            if _sessions.get(user.user_id) is session:
                _sessions.pop(user.user_id, None)
