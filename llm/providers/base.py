"""Base LLM Provider interface using OpenAI-compatible protocol."""

import re
import os
from abc import ABC
from typing import Any, Callable, Dict, List, Optional
import openai
from core.interfaces import Message
from core.logger import logger



_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks (and an unterminated leading one)."""
    text = _THINK_RE.sub("", text or "")
    if text.lstrip().startswith("<think>"):
        return ""
    return text


def _partial_tag(s: str, tag: str) -> int:
    """Length of the longest suffix of ``s`` that is a proper prefix of ``tag``."""
    for n in range(min(len(s), len(tag) - 1), 0, -1):
        if s.endswith(tag[:n]):
            return n
    return 0


class ThinkFilter:
    """Streams text with ``<think>…</think>`` blocks removed.

    Works on raw chunks: a tag split across chunks ("<thi", "nk>") is held back
    until the next chunk resolves it, so no tag fragment is ever emitted and no
    answer character is lost. Whitespace right after ``</think>`` is dropped
    (as ``_strip_thinking`` does); an unterminated block hides everything after
    it. Invariant: the concatenation of everything returned by feed()/flush()
    is the visible text of the whole stream.
    """
    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self, on_hidden: Optional[Callable[[str], None]] = None) -> None:
        self._pending = ""
        self._in_think = False
        self._skip_ws = False
        self._on_hidden = on_hidden      # receives the text inside <think> blocks, as it arrives

    def _hide(self, text: str) -> None:
        if text and self._on_hidden is not None:
            self._on_hidden(text)

    def feed(self, piece: str) -> str:
        buf = self._pending + (piece or "")
        self._pending = ""
        out: List[str] = []
        i = 0
        while i < len(buf):
            if self._in_think:
                j = buf.find(self.CLOSE, i)
                if j == -1:
                    k = _partial_tag(buf[i:], self.CLOSE)
                    self._hide(buf[i:len(buf) - k])
                    self._pending = buf[len(buf) - k:] if k else ""
                    break
                self._hide(buf[i:j])
                i = j + len(self.CLOSE)
                self._in_think = False
                self._skip_ws = True
                continue
            if self._skip_ws:
                while i < len(buf) and buf[i].isspace():
                    i += 1
                if i >= len(buf):
                    break
                self._skip_ws = False
            j = buf.find(self.OPEN, i)
            if j == -1:
                k = _partial_tag(buf[i:], self.OPEN)
                out.append(buf[i:len(buf) - k])
                self._pending = buf[len(buf) - k:] if k else ""
                break
            out.append(buf[i:j])
            i = j + len(self.OPEN)
            self._in_think = True
        return "".join(out)

    def flush(self) -> str:
        rest, self._pending = self._pending, ""
        return "" if self._in_think else rest   # a partial tag that never completed is plain text


def _is_request_specific_error(e: Exception) -> bool:
    """A 400 caused by this request's content (e.g. the model emitted a tool call that failed
    schema validation) says nothing about the model's health."""
    msg = str(e).lower()
    status = getattr(e, "status_code", None)
    return (status == 400 or "error code: 400" in msg) and any(
        k in msg for k in ("tool_use_failed", "tool call validation", "invalid_request_error", "failed_generation"))

class ProviderError(Exception):
    """Raised when provider call fails."""


# How long a model that failed for a passing reason (timeout, overload, network) is skipped.
# Errors that will not fix themselves (model removed, bad key, no credits) skip it all session.
TRANSIENT_COOLDOWN_SEC = float(os.getenv("MODEL_COOLDOWN_SEC", "120"))


def _is_permanent_error(e: Exception) -> bool:
    status = getattr(e, "status_code", None)
    msg = str(e).lower()
    if status in (401, 402, 403, 404):
        return True
    return any(f"error code: {c}" in msg for c in ("401", "402", "403", "404")) or \
        "no longer available" in msg or "model not found" in msg or "does not exist" in msg


def _supports_kwarg(fn: Any, name: str) -> bool:
    """True when ``fn`` accepts keyword ``name`` (or **kwargs). Test doubles often don't."""
    import inspect
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())



class BaseProvider(ABC):
    """Abstract base class for OpenAI-compatible API providers.

    Key improvements over v1:
    - Per-session model blacklist: failed models are skipped immediately on
      subsequent steps, rather than waiting for the 10-minute health prober.
    - Hard per-request timeout (COMPLETION_TIMEOUT_SEC, default 90s) to
      prevent indefinite hangs on stalled provider connections.
    """

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key_env: str,
        models: List[str],
        priority: int = 10,
        timeout: Optional[float] = None,
    ):
        self.name = name
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.models = models
        self.priority = priority
        self.api_key = os.getenv(api_key_env, "")
        self.client: Optional[openai.OpenAI] = None
        self.last_rate_limits: Dict[str, Any] = {}
        # Per-session model blacklist: models that failed during the current run.
        # Updated immediately on failure so the NEXT step skips the dead model,
        # instead of waiting for the 10-minute background health probe cycle.
        self._failed_models: set = set()
        # model -> monotonic time after which a transiently failed model may be tried again
        self._retry_at: Dict[str, float] = {}
        self._completion_timeout: float = (
            float(timeout) if timeout is not None else float(os.getenv("COMPLETION_TIMEOUT_SEC", "15"))
        )
        self._init_client()

    def _init_client(self) -> None:
        if self.api_key:
            try:
                self.client = openai.OpenAI(
                    base_url=self.base_url,
                    api_key=self.api_key,
                    timeout=self._completion_timeout,
                    max_retries=0,
                )
            except Exception as e:
                logger.warning(f"Could not initialize OpenAI client for {self.name}: {e}")
                self.client = None
        else:
            self.client = None

    def is_available(self) -> bool:
        """Returns True if the API key is configured and client is initialized."""
        return bool(self.api_key and self.client)

    def mark_model_failed(self, model: str, cooldown: Optional[float] = None) -> None:
        """Skips a model after a failure.

        cooldown=None: for the rest of the session (model removed, bad key, no credits).
        cooldown=N:    for N seconds only (timeout, overload, network) - a slow local model
                       must not be lost for the whole session because one call took too long.
        The health prober calls clear_failed_models() once a re-probe succeeds.
        """
        import time as _time
        self._failed_models.add(model)
        if cooldown is None:
            self._retry_at.pop(model, None)
            logger.warning(f"[{self.name}] Model '{model}' blacklisted for this session after failure.")
        else:
            self._retry_at[model] = _time.monotonic() + float(cooldown)
            logger.warning(f"[{self.name}] Model '{model}' skipped for {int(cooldown)}s after a passing failure.")

    def _note_failure(self, model: str, e: Exception) -> None:
        if _is_permanent_error(e):
            self.mark_model_failed(model)
        else:
            self.mark_model_failed(model, cooldown=TRANSIENT_COOLDOWN_SEC)

    def _skipped(self, model: str) -> bool:
        """True while ``model`` is blacklisted; a transient skip ends after its cooldown."""
        if model not in self._failed_models:
            return False
        retry = getattr(self, "_retry_at", {}).get(model)
        if retry is not None:
            import time as _time
            if _time.monotonic() >= retry:
                self._failed_models.discard(model)
                self._retry_at.pop(model, None)
                return False
        return True

    def clear_failed_models(self) -> None:
        """Clears the session blacklist (called by health prober on successful re-probe)."""
        self._failed_models.clear()
        getattr(self, "_retry_at", {}).clear()

    def request_extras(self, model: str, think: Optional[bool]) -> Dict[str, Any]:
        """Provider-specific request fields. think=False asks a reasoning model not to think
        (fast background calls); None leaves the model's default. Base: nothing extra."""
        return {}

    def probe(self, model: str, timeout: float = 8.0) -> bool:
        """Health check probe using a 1-token ping."""
        if not self.is_available():
            return False
        try:
            res = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
                timeout=timeout,
            )
            if res.choices and len(res.choices) > 0:
                # Successful probe — remove from blacklist so it can be used again
                self._failed_models.discard(model)
                return True
            return False
        except Exception as e:
            logger.debug(f"Health probe failed for {self.name}:{model}: {e}")
            return False

    def _extract_rate_limits(self, headers: Dict[str, str]) -> Dict[str, Any]:
        """Extracts standard rate limit headers (Groq, OpenAI, etc.)."""
        rl = {}
        header_map = {
            "x-ratelimit-limit-requests": "limit_requests",
            "x-ratelimit-limit-tokens": "limit_tokens",
            "x-ratelimit-remaining-requests": "remaining_requests",
            "x-ratelimit-remaining-tokens": "remaining_tokens",
            "x-ratelimit-reset-requests": "reset_requests",
            "x-ratelimit-reset-tokens": "reset_tokens",
            "retry-after": "retry_after",
        }
        for h_key, r_key in header_map.items():
            val = headers.get(h_key) or headers.get(h_key.lower())
            if val is not None:
                rl[r_key] = val

        if rl:
            self.last_rate_limits = rl
            rem_req = rl.get("remaining_requests")
            rem_tok = rl.get("remaining_tokens")
            if rem_req and str(rem_req).isdigit() and int(rem_req) < 10:
                logger.warning(f"[{self.name}] Low remaining requests: {rem_req}")
            if rem_tok and str(rem_tok).isdigit() and int(rem_tok) < 1000:
                logger.warning(f"[{self.name}] Low remaining tokens: {rem_tok}")

        return rl

    def complete(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        think: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Iterates through provider's model ladder to perform completion.

        Blacklisted models are skipped immediately.
        Each request enforces COMPLETION_TIMEOUT_SEC (default 90s) to prevent
        indefinite hangs on stalled provider connections.
        """
        if not self.is_available():
            raise ProviderError(f"Provider {self.name} is missing API key ({self.api_key_env}).")

        formatted_msgs = [m.to_dict() for m in messages]
        last_exception = None

        for model in self.models:
            # Skip models that already failed this session — no waiting
            if self._skipped(model):
                logger.debug(f"[{self.name}] Skipping blacklisted model '{model}'.")
                continue

            try:
                logger.debug(f"Attempting completion via {self.name} with model {model}...")
                kwargs: Dict[str, Any] = {
                    "model": model,
                    "messages": formatted_msgs,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "timeout": self._completion_timeout,  # Hard timeout — prevents 27-min hangs
                }
                if tools:
                    kwargs["tools"] = tools
                kwargs.update(self.request_extras(model, think))

                headers = {}
                if hasattr(self.client.chat.completions, "with_raw_response"):
                    try:
                        raw_res = self.client.chat.completions.with_raw_response.create(**kwargs)
                        response = raw_res.parse()
                        headers = dict(raw_res.headers)
                    except openai.APIError:
                        # A real API failure (timeout, 4xx/5xx): sending the same request again
                        # would only double the wait (a 60 s timeout became 2 minutes)
                        raise
                    except Exception:
                        response = self.client.chat.completions.create(**kwargs)
                else:
                    response = self.client.chat.completions.create(**kwargs)

                rate_limits = self._extract_rate_limits(headers)

                choice = response.choices[0]
                msg_obj = choice.message
                tool_calls_dict = None
                if msg_obj.tool_calls:
                    tool_calls_dict = [
                        {
                            "id": tc.id,
                            "type": tc.type,
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        }
                        for tc in msg_obj.tool_calls
                    ]

                result = {
                    "provider": self.name,
                    "model": model,
                    # Some reasoning models (e.g. Qwen3) put their thinking inside the reply
                    "content": _strip_thinking(msg_obj.content or ""),
                    "role": msg_obj.role,
                    "tool_calls": tool_calls_dict,
                    "rate_limits": rate_limits,
                    "usage": {
                        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                        "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                        "total_tokens": response.usage.total_tokens if response.usage else 0,
                    }
                    if response.usage
                    else {},
                }
                logger.info(f"Completion successful from {self.name}:{model}")
                return result

            except Exception as e:
                logger.warning(f"Model {model} failed on provider {self.name}: {e}")
                if _is_request_specific_error(e):
                    # The model produced one bad tool call / the request was rejected:
                    # try the next model for THIS call, but keep the model for later calls.
                    logger.info(f"[{self.name}] '{model}' rejected this request only; not blacklisting.")
                else:
                    # Removed model / auth / credits: rest of the session. Timeouts and outages:
                    # a short cooldown, so a slow local model comes back on the next turn
                    self._note_failure(model, e)
                last_exception = e
                continue

        raise ProviderError(f"All models exhausted on provider {self.name}. Last error: {last_exception}")

    def stream(
        self,
        messages: List[Message],
        on_delta: Callable[[str], None],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        think: Optional[bool] = None,
        on_reasoning: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Like complete(), but calls ``on_delta(text)`` as content arrives.

        ``on_reasoning(text)``, when given, receives the model's thinking as it streams: the
        separate ``reasoning`` / ``reasoning_content`` field (Ollama, OpenAI-compatible
        reasoning models) or text inside ``<think>`` tags. Thinking never reaches on_delta.

        Returns the same dict as complete(). Tool-call deltas are accumulated and
        returned; they are never passed to ``on_delta``. ``on_delta`` may raise
        (e.g. StreamCancelled) to abort the stream: the exception propagates.
        A model is only skipped for the next model in the ladder if it failed
        before producing any content.
        """
        if not self.is_available():
            raise ProviderError(f"Provider {self.name} is missing API key ({self.api_key_env}).")
        formatted_msgs = [m.to_dict() for m in messages]
        last_exception: Optional[Exception] = None
        for model in self.models:
            if self._skipped(model):
                continue
            sent_any = False
            thought_any = {"v": False}
            try:
                kwargs: Dict[str, Any] = {"model": model, "messages": formatted_msgs, "temperature": temperature,
                                          "max_tokens": max_tokens, "timeout": self._completion_timeout, "stream": True}
                if tools:
                    kwargs["tools"] = tools
                kwargs.update(self.request_extras(model, think))
                visible = ""         # think-stripped text of the whole stream

                def _thought(text: str) -> None:
                    if text and on_reasoning is not None:
                        thought_any["v"] = True
                        on_reasoning(text)

                think_filter = ThinkFilter(on_hidden=_thought)
                calls: Dict[int, Dict[str, Any]] = {}

                def _out(text: str) -> None:
                    nonlocal visible, sent_any
                    if not text:
                        return
                    visible += text
                    if not calls:          # content after a tool call starts is never the answer
                        on_delta(text)
                        sent_any = True

                for chunk in self.client.chat.completions.create(**kwargs):
                    if not getattr(chunk, "choices", None):
                        continue
                    delta = chunk.choices[0].delta
                    for tc in (getattr(delta, "tool_calls", None) or []):
                        slot = calls.setdefault(tc.index, {"id": None, "type": "function",
                                                           "function": {"name": "", "arguments": ""}})
                        if tc.id:
                            slot["id"] = tc.id
                        fn = getattr(tc, "function", None)
                        if fn is not None:
                            slot["function"]["name"] += fn.name or ""
                            slot["function"]["arguments"] += fn.arguments or ""
                    reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
                    if not reasoning:
                        extra = getattr(delta, "model_extra", None) or {}
                        reasoning = extra.get("reasoning") or extra.get("reasoning_content")
                    if isinstance(reasoning, str) and reasoning:
                        _thought(reasoning)
                    piece = getattr(delta, "content", None) or ""
                    if piece:
                        _out(think_filter.feed(piece))
                _out(think_filter.flush())
                tool_calls = [calls[i] for i in sorted(calls)] or None
                # content is exactly what was streamed (plus any text after a tool call began)
                return {"provider": self.name, "model": model, "content": visible,
                        "role": "assistant", "tool_calls": tool_calls, "rate_limits": {}, "usage": {}}
            except Exception as e:
                # Thinking alone is not an answer: a model that timed out mid-thought may still
                # fall through to the next one (the view starts a fresh thinking block)
                if sent_any or type(e).__name__ == "StreamCancelled":
                    raise
                logger.warning(f"Streaming model {model} failed on provider {self.name}: {e}")
                if not _is_request_specific_error(e):
                    self._note_failure(model, e)
                last_exception = e
                continue
        raise ProviderError(f"All models exhausted on provider {self.name}. Last error: {last_exception}")
