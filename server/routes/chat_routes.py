"""
Chat endpoint.

POST /api/chat
    Sends a message to the user's private Peter instance and returns the
    response plus a task_id (used by the feedback buttons).
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from typing import Optional

from core.user_context import UserContext
from server.auth import get_current_user
from server.peter_pool import pool

router = APIRouter(prefix="/api", tags=["chat"])


MAX_MESSAGE_CHARS = 8000


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str
    user_id:  str
    task_id:  Optional[str] = None
    turn_id:  Optional[str] = None


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, user: UserContext = Depends(get_current_user)) -> ChatResponse:
    text = (body.message or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="Message is empty.")
    if len(text) > MAX_MESSAGE_CHARS:
        raise HTTPException(status_code=413, detail=f"Message is too long (max {MAX_MESSAGE_CHARS} characters).")
    # The agent loop blocks for seconds (LLM calls, research); run it off the event
    # loop so other users, the WebSocket stream and keepalives keep flowing.
    return await run_in_threadpool(_chat_sync, text, user)


def _chat_sync(message: str, user: UserContext) -> ChatResponse:
    peter, _guardrails, _router, learning = pool.get_or_create(user)

    # Activity resets the idle timer and pauses a running sleep cycle
    from server.idle import idle_tracker
    idle_tracker.mark_active(user.user_id)
    try:   # proactivity: no interruptions while the user is mid-conversation
        from engine.proactivity import engine_for
        eng = engine_for(user)
        eng.note_message()
        eng.mark_active()
    except Exception:
        pass

    # Generate a task_id for this turn so the frontend can attach feedback to it
    task_id = str(uuid.uuid4())

    lock = pool.turn_lock(user.user_id)
    with lock:  # one turn at a time per user: Peter's agent state is not re-entrant
        from core import features
        on_sentence = None
        if features.chat_streaming():
            from core.events import emit

            def on_sentence(sentence: str, turn_id: str) -> None:
                # the piece keeps its own whitespace/newlines, so lists and tables stream intact;
                # live only (persist=False): the replay log does not need every sentence
                emit("answer_delta", user_id=user.user_id, turn_id=turn_id, text=sentence, persist=False)
        # every run() path sets last_turn_id; clearing it first means a path that did not
        # yields None (no replay button), never the PREVIOUS turn's id
        peter.last_turn_id = None
        response = peter.run(user_input=message, on_sentence=on_sentence) if on_sentence else peter.run(user_input=message)
        turn_id = getattr(peter, "last_turn_id", None)

    from agents.base import is_canned_reply
    failed = is_canned_reply(response)

    # Conversation history: reloads with the page / sign-in, and Peter's short-term context
    try:
        from server.chat_store import store_for
        store_for(user).add_turn(message, response, task_id=task_id, turn_id=turn_id, error=failed)
    except Exception:
        pass  # history failures are non-fatal

    # Phase 6: fire-and-forget learning (never from a blocked / failed turn's fixed reply)
    if not failed:
        try:
            learning.on_turn(message, response, task_id)
        except Exception:
            pass  # learning failures are non-fatal

    # Record the task's real outcome, with the skill hint and memories it used, so skills can
    # be promoted or retired and feedback can reach the memories it rated
    try:
        from memory.outcomes import OutcomeLedger
        rc = getattr(peter, "last_recall", None)
        ledger = OutcomeLedger(db_path=str(user.graph_db_path))
        ledger.record(
            task_id=task_id,
            level="task",
            agent="peter",
            status="failure" if failed else "success",
            skill_id=getattr(rc, "skill_id", None),
            memory_ids=list(getattr(rc, "memory_ids", None) or []),
        )
    except Exception:
        pass  # ledger failures are non-fatal

    return ChatResponse(response=response, user_id=user.user_id, task_id=task_id, turn_id=turn_id)


@router.get("/chat/history")
async def chat_history(limit: int = 200, before_id: Optional[int] = None,
                       user: UserContext = Depends(get_current_user)) -> dict:
    """The conversation so far (oldest first), for the chat after a reload or a new sign-in."""
    from server.chat_store import store_for
    msgs = await run_in_threadpool(store_for(user).history, limit, before_id)
    return {"messages": msgs}


@router.delete("/chat/history")
async def clear_chat_history(user: UserContext = Depends(get_current_user)) -> dict:
    """Start a fresh conversation. What Peter learned stays in memory."""
    from server.chat_store import store_for
    n = await run_in_threadpool(store_for(user).clear)
    return {"cleared": n}
