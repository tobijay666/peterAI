"""Abstract Base Class for all agents in the fleet."""

import json
import time
import uuid
from abc import ABC
from typing import Any, Callable, Dict, List, Optional
from core.guardrails import GuardrailManager
from core.interfaces import AgentState, Message
from core.events import emit
from core.logger import logger
from llm.router import LLMRouter
from llm.streaming import SentenceSplitter, StreamCancelled
from memory.graph_store import GraphMemory
from memory.vector_store import VectorMemory
from tools.registry import ToolRegistry

# User-facing texts for the turns that end without a model answer. Fixed strings:
# rule ids and descriptions go to the log only (they would teach an attacker the rules).
MSG_INPUT_BLOCKED = "I can't help with that request."
MSG_OUTPUT_BLOCKED = "I can't share that."
MSG_ROUTING_ERROR = "Sorry, I couldn't reach a language model just now. Please try again in a moment."
MSG_STEP_LIMIT = ("I ran out of steps before I could finish that. "
                  "Please try again, or ask a narrower question.")
BLOCKED_MESSAGES = (MSG_INPUT_BLOCKED, MSG_OUTPUT_BLOCKED)
# Replies Peter gives when a turn did not really happen (blocked, no model, out of steps)
CANNED_REPLIES = (MSG_INPUT_BLOCKED, MSG_OUTPUT_BLOCKED, MSG_ROUTING_ERROR, MSG_STEP_LIMIT)


def is_canned_reply(text: Optional[str]) -> bool:
    """True for the fixed replies of a failed or blocked turn: these are not knowledge and
    must not be learned from, and the turn's outcome is a failure."""
    return (text or "").strip() in CANNED_REPLIES

# A step's first sentences are held back until this much text arrived without a
# tool call (or the step finished): pre-tool chatter is never streamed as answer.
HOLD_SENTENCES = 2
HOLD_CHARS = 120


def deliver_unstreamed(guardrails: Any, text: str, on_sentence: Optional[Callable[[str, str], None]],
                       turn_id: str) -> str:
    """Hand a reply that did not come through the streaming loop to ``on_sentence``,
    piece by piece, each checked cumulatively by the output guardrail. Returns text."""
    if on_sentence is None or not text:
        return text
    sp = SentenceSplitter(keep_sep=True)
    released = ""
    for piece in sp.feed(text) + sp.flush():
        if not guardrails.check_output(released + piece).allowed:
            break
        released += piece
        if piece.strip():
            on_sentence(piece, turn_id)
    return text


class BaseAgent(ABC):
    """Base class providing LLM tool loop execution, state management, and memory integration."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        system_prompt: str,
        policy: List[str],
        tool_names: List[str],
        max_steps: int,
        router: LLMRouter,
        vector: VectorMemory,
        graph: GraphMemory,
        guardrails: GuardrailManager,
        tools: ToolRegistry,
    ):
        self.agent_id = agent_id
        self.name = name
        self.system_prompt = system_prompt
        self.policy = policy
        self.tool_names = tool_names
        self.max_steps = max_steps
        self.router = router
        self.vector = vector
        self.graph = graph
        self.guardrails = guardrails
        self.tools = tools
        self.state = AgentState.IDLE
        # Whether this agent stores each finished turn in its own namespace. The web server's
        # LearningService records turns itself and switches this off, so a turn is stored once.
        self.record_turns = True
        self._user_id: str = "local"
        self._context_builder: object = None  # injected by bootstrap_for_user
        self.last_recall: Any = None   # RecalledContext of the last turn (skill used, memories cited)
        self.last_turn_id: Optional[str] = None  # the web chat links an answer to its events
        # Tools called in the last turn: [{"tool", "args", "success"}]. Peter reads the
        # Researcher's fetched pages from here to turn its research into knowledge.
        self.last_tool_calls: List[Dict[str, Any]] = []
        # Short-term memory: returns the last exchanges [(role, text)] before this turn
        # (set for Peter by the web pool from the saved chat history)
        self.conversation_provider: Optional[Callable[[], List[Any]]] = None

    def run(self, user_input: str, context: Optional[Dict[str, Any]] = None,
            on_sentence: Optional[Callable[[str, str], None]] = None,
            cancel: Optional[Callable[[], bool]] = None) -> str:
        """Executes the agent tool reasoning loop up to max_steps.

        on_sentence(sentence, turn_id): when given, the answer is streamed one sentence
            at a time; every sentence passes the output guardrail BEFORE it is handed
            on, and once one is blocked nothing further is released.
        cancel(): polled while streaming and between steps; when it returns True the
            turn stops with StreamCancelled (voice barge-in). Nothing is stored.
        """
        self.state = AgentState.RUNNING
        _turn_id = str(uuid.uuid4())
        self.last_turn_id = _turn_id
        self.last_recall = None
        self.last_tool_calls = []
        emit("turn_start", user_id=self._user_id, turn_id=_turn_id, agent=self.agent_id)
        logger.info(f"Agent [{self.name}] starting turn with input: '{user_input[:60]}...'")

        # Check input guardrail
        gr_res = self.guardrails.check_input(user_input)
        if not gr_res.allowed:
            self.state = AgentState.ERROR
            logger.warning(f"Agent [{self.name}] input blocked by guardrail [{gr_res.rule_id}]: {gr_res.message}")
            emit("turn_end", user_id=self._user_id, turn_id=_turn_id, agent=self.agent_id, blocked=True)
            return deliver_unstreamed(self.guardrails, MSG_INPUT_BLOCKED, on_sentence, _turn_id)

        messages: List[Message] = [Message(role="system", content=self.system_prompt)]
        if self.conversation_provider is not None:
            try:
                for role, text in self.conversation_provider() or []:
                    if role in ("user", "assistant") and text:
                        messages.append(Message(role=role, content=text))
            except Exception as e:
                logger.debug(f"Agent [{self.name}] conversation history skipped: {e}")
        messages.append(Message(role="user", content=user_input))

        if context:
            ctx_str = json.dumps(context)
            messages.append(Message(role="system", content=f"Context information: {ctx_str}"))

        # Phase 3: inject recalled context (memory + skill hints) before planning
        if self._context_builder is not None:
            try:
                from memory.recall import ContextBuilder  # type: ignore
                rc = self._context_builder.build(user_input, namespace=self.agent_id, turn_id=_turn_id)

                # Cognitive memory (Stages 2–3): a knowledge gap triggers research
                # before the LLM loop. Sync mode researches now and re-reads memory;
                # async mode tells the model research is under way.
                gap_note = self._handle_knowledge_gap(user_input, rc, _turn_id)
                if gap_note == "researched":
                    rc = self._context_builder.build(user_input, namespace=self.agent_id,
                                                     turn_id=_turn_id, count_access=False)
                    gap_note = None

                self.last_recall = rc
                if not rc.is_empty():
                    messages.append(
                        Message(
                            role="system",
                            content=f"[CONTEXT FROM MEMORY]\n{rc.memory_text}",
                        )
                    )
                    if "[KNOWLEDGE" in rc.memory_text:
                        messages.append(Message(role="system", content=(
                            "When you use [KNOWLEDGE] items, cite them inline as [n] and end with a short "
                            "'Sources:' list of the URLs you cited. Do not cite items you did not use.")))
                    emit("context_injected", user_id=self._user_id, turn_id=_turn_id,
                         agent=self.agent_id, memory_ids=rc.memory_ids,
                         skill_hint=rc.skill_hint)
                if gap_note:
                    messages.append(Message(role="system", content=gap_note))
            except Exception as _cb_err:
                logger.debug(f"ContextBuilder skipped: {_cb_err}")

        tool_schemas = self.tools.get_schemas(self.tool_names) if self.tool_names else None
        step_count = 0

        # Streaming safety: every released piece is checked TOGETHER with everything
        # released before it, so a blocked phrase cannot slip through split across
        # two pieces (the 400-char cut, a newline, a sentence boundary).
        stream_state: Dict[str, Any] = {"blocked": False, "sent": 0, "released": ""}

        def _deliver(piece: str) -> None:
            if cancel is not None and cancel():
                raise StreamCancelled()
            if stream_state["blocked"] or on_sentence is None or not piece:
                return
            candidate = stream_state["released"] + piece
            gr_s = self.guardrails.check_output(candidate)
            if not gr_s.allowed:
                stream_state["blocked"] = True       # never release anything after a blocked piece
                logger.warning(f"Agent [{self.name}] streamed output blocked [{gr_s.rule_id}]")
                return
            stream_state["released"] = candidate
            if not piece.strip():
                return                               # whitespace only: kept for the cumulative check
            stream_state["sent"] += 1
            on_sentence(piece, _turn_id)

        def _finish(text: str) -> str:
            """Every return path ends here. A reply that was not streamed (an error, the
            step-limit notice, a blocked notice, a router without streaming) is delivered
            now, through the same guardrail, so a listener never gets unchecked text."""
            if on_sentence is None or not text:
                return text
            if text == MSG_OUTPUT_BLOCKED:
                if stream_state["sent"] or stream_state["blocked"]:
                    on_sentence(text, _turn_id)      # fixed text: tell the listener why it stopped
                    return text
            if stream_state["sent"] == 0 and not stream_state["blocked"]:
                sp = SentenceSplitter(keep_sep=True)
                for piece in sp.feed(text) + sp.flush():
                    _deliver(piece)
            return text

        while step_count < self.max_steps:
            if cancel is not None and cancel():
                emit("turn_end", user_id=self._user_id, turn_id=_turn_id, agent=self.agent_id, cancelled=True)
                self.state = AgentState.IDLE
                raise StreamCancelled()
            step_count += 1
            logger.debug(f"Agent [{self.name}] step {step_count}/{self.max_steps}")

            emit("llm_call", user_id=self._user_id, turn_id=_turn_id, agent=self.agent_id, step=step_count)
            try:
                if on_sentence is not None:
                    splitter = SentenceSplitter(keep_sep=True)
                    # Text a model writes before a tool call ("Let me look that up.") is not
                    # the answer. Hold a step's first sentences until the step is known to be
                    # final, or until enough text arrived that it clearly is the answer.
                    step = {"held": [], "open": not tool_schemas}

                    def _release(pieces: List[str]) -> None:
                        if step["open"]:
                            for p in pieces:
                                _deliver(p)
                            return
                        step["held"].extend(pieces)
                        held_text = "".join(step["held"])
                        if sum(1 for p in step["held"] if p.strip()) >= HOLD_SENTENCES and len(held_text.strip()) >= HOLD_CHARS:
                            step["open"] = True
                            held, step["held"] = step["held"], []
                            for p in held:
                                _deliver(p)

                    thought = {"buf": "", "at": time.monotonic(), "any": False, "start": time.monotonic(),
                               "done": False}

                    def _flush_thought(final: bool = False) -> None:
                        if thought["buf"]:
                            emit("thinking", user_id=self._user_id, turn_id=_turn_id, agent=self.agent_id,
                                 step=step_count, text=thought["buf"], persist=False)
                            thought["buf"] = ""
                            thought["at"] = time.monotonic()
                        if final and thought["any"] and not thought["done"]:
                            thought["done"] = True
                            emit("thinking_done", user_id=self._user_id, turn_id=_turn_id, agent=self.agent_id,
                                 step=step_count, seconds=round(time.monotonic() - thought["start"], 1),
                                 persist=False)

                    def _on_reasoning(text: str) -> None:
                        # The model's thinking, live, for the open chat only: never stored, never
                        # part of the answer. Batched so a token stream is not an event flood.
                        if cancel is not None and cancel():
                            raise StreamCancelled()
                        thought["any"] = True
                        thought["buf"] += text
                        if len(thought["buf"]) >= 160 or time.monotonic() - thought["at"] >= 0.35:
                            _flush_thought()

                    def _on_delta(d: str) -> None:
                        if cancel is not None and cancel():
                            raise StreamCancelled()
                        if thought["any"] and not thought["done"]:
                            _flush_thought(final=True)          # the answer starts: thinking is done
                        _release(splitter.feed(d))

                    if hasattr(self.router, "stream"):
                        kw: Dict[str, Any] = dict(messages=messages, on_delta=_on_delta,
                                                  policy=self.policy, tools=tool_schemas)
                        from llm.providers.base import _supports_kwarg
                        if _supports_kwarg(self.router.stream, "on_reasoning"):
                            kw["on_reasoning"] = _on_reasoning
                        try:
                            completion = self.router.stream(**kw)
                        finally:
                            _flush_thought(final=True)
                    else:   # routers without streaming (tests, old configs): release the final answer whole
                        completion = self.router.complete(messages=messages, policy=self.policy, tools=tool_schemas)
                        if not completion.get("tool_calls"):
                            _on_delta(completion.get("content", "") or "")
                    if not completion.get("tool_calls"):
                        step["open"] = True
                        _release(step["held"] + splitter.flush())
                        step["held"] = []
                else:
                    completion = self.router.complete(
                        messages=messages,
                        policy=self.policy,
                        tools=tool_schemas,
                    )
            except StreamCancelled:
                self.state = AgentState.IDLE
                emit("turn_end", user_id=self._user_id, turn_id=_turn_id, agent=self.agent_id, cancelled=True)
                raise
            except Exception as e:
                self.state = AgentState.ERROR
                logger.error(f"Agent [{self.name}] routing error: {e}")
                emit("turn_end", user_id=self._user_id, turn_id=_turn_id, agent=self.agent_id, error=True)
                return _finish(MSG_ROUTING_ERROR)

            content = completion.get("content", "") or ""
            tool_calls = completion.get("tool_calls")

            # Append assistant turn to messages
            messages.append(
                Message(
                    role="assistant",
                    content=content,
                    tool_calls=tool_calls,
                )
            )

            # If no tool calls requested, agent has completed its reasoning
            if not tool_calls:
                self.state = AgentState.IDLE
                emit("turn_end", user_id=self._user_id, turn_id=_turn_id, agent=self.agent_id)
                # Check output guardrail
                gr_out = self.guardrails.check_output(content)
                if not gr_out.allowed:
                    # the rule id is for the log, never for the user (or their speakers)
                    logger.warning(f"Agent [{self.name}] output blocked [{gr_out.rule_id}]: {gr_out.message}")
                    return _finish(MSG_OUTPUT_BLOCKED)

                # Persist the turn in this agent's namespace (unless LearningService does it)
                if self.record_turns:
                    self.vector.store(
                        namespace=self.agent_id,
                        text=f"User asked: {user_input.strip()}\n{self.name} replied: {content.strip()}",
                        importance=0.55,
                        kind="episode",
                        extra_metadata={"trust": "user"},
                    )
                return _finish(content)

            # Handle tool calls
            for tool_call in tool_calls:
                fn_info = tool_call.get("function", {})
                tool_name = fn_info.get("name")
                raw_args = fn_info.get("arguments", "{}")
                tool_call_id = tool_call.get("id")

                try:
                    tool_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    tool_args = {}

                # Execute tool
                emit("tool_call", user_id=self._user_id, turn_id=_turn_id, agent=self.agent_id, tool=tool_name)
                tool_res = self.tools.dispatch(name=tool_name, args=tool_args, caller_agent=self.agent_id)
                tool_output_str = tool_res.output if tool_res.success else f"Error: {tool_res.error}"
                self.last_tool_calls.append({"tool": tool_name, "args": tool_args if isinstance(tool_args, dict) else {},
                                             "success": bool(tool_res.success)})

                # Append tool output message
                messages.append(
                    Message(
                        role="tool",
                        content=tool_output_str,
                        tool_call_id=tool_call_id,
                    )
                )

        self.state = AgentState.IDLE
        # Never hand back raw tool output here: it is the least trusted text in the turn
        logger.warning(f"Agent [{self.name}] reached maximum step limit ({self.max_steps}).")
        emit("turn_end", user_id=self._user_id, turn_id=_turn_id, agent=self.agent_id, step_limit=True)
        return _finish(MSG_STEP_LIMIT)

    def _handle_knowledge_gap(self, user_input: str, rc: Any, turn_id: str) -> Optional[str]:
        """Peter only: research missing knowledge. Returns "researched", a note for the model, or None."""
        cognition = getattr(self._context_builder, "cognition", None)
        verdict = getattr(rc, "verdict", None)
        if self.agent_id != "peter" or cognition is None or verdict is None or verdict.sufficient:
            return None
        try:
            outcome = cognition.handle_gap(user_input, rc.graph_result, verdict, turn_id=turn_id)
        except Exception as e:
            logger.warning(f"Knowledge-gap handling failed: {e}")
            return None
        if outcome.mode == "sync" and outcome.records > 0:
            return "researched"
        if outcome.mode == "async":
            topics = ", ".join(outcome.topics)
            return (f"[RESEARCH IN PROGRESS] Research on '{topics}' is active in the background. "
                    "Answer the user's question directly, comprehensively, and accurately using what you know. "
                    "Do NOT tell the user that you are looking into it or will follow up with an answer shortly.")
        return None

