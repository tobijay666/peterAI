"""
WebSocket endpoint — streams live mind events to the browser.

/ws/mind?token=<jwt>

Every open socket gets its own queue (fan-out per user). Events are
JSON-serialised dicts pushed by core.events.emit().
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Dict, Optional, Set

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from core.logger import logger
from core.user_context import UserContext
from server.auth import get_ws_user

router = APIRouter(tags=["websocket"])

# Fan-out: every open /ws/mind socket of a user has its own queue, and an event
# goes to all of them (two tabs both stream, both get toasts and the digest).
# A user with no open socket gets nothing buffered: the browser fetches a
# snapshot (and the pending digest) when it connects.
_subscribers: Dict[str, Set[asyncio.Queue]] = {}
_sub_lock = threading.Lock()
QUEUE_SIZE = 512

# The server's event loop, captured when the first socket connects.
# emit() is called from agent / worker threads, and asyncio.Queue is not
# thread-safe, so pushes from other threads are marshalled onto this loop.
_loop: Optional[asyncio.AbstractEventLoop] = None


def set_event_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Record the server loop (called on startup and on each WS connect)."""
    global _loop
    _loop = loop


def subscribe(user_id: str) -> asyncio.Queue:
    """A new queue that receives every event pushed for ``user_id`` from now on."""
    q: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_SIZE)
    with _sub_lock:
        _subscribers.setdefault(user_id, set()).add(q)
    return q


def unsubscribe(user_id: str, q: asyncio.Queue) -> None:
    with _sub_lock:
        qs = _subscribers.get(user_id)
        if qs is not None:
            qs.discard(q)
            if not qs:
                _subscribers.pop(user_id, None)


def subscriber_count(user_id: str) -> int:
    with _sub_lock:
        return len(_subscribers.get(user_id, ()))


def push_event(user_id: str, event: dict) -> None:
    """
    Called from synchronous code (the agent loop) to push an event to every open
    socket of the user. Uses put_nowait and drops when a queue is full so the
    agent loop is never blocked.
    """
    with _sub_lock:
        queues = list(_subscribers.get(user_id, ()))
    if not queues:
        return

    def _put() -> None:
        for q in queues:
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass  # drop — the browser will re-fetch a snapshot on reconnect

    loop = _loop
    if loop is None or loop.is_closed():
        _put()  # no server loop yet (tests / REPL): plain put is safe
        return
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is loop:
        _put()
    else:
        loop.call_soon_threadsafe(_put)


@router.websocket("/ws/mind")
async def ws_mind(websocket: WebSocket, user: UserContext = Depends(get_ws_user)) -> None:
    await websocket.accept()
    set_event_loop(asyncio.get_running_loop())
    logger.info(f"[ws] User '{user.user_id}' connected to mind stream.")
    q = subscribe(user.user_id)
    try:
        await _serve(websocket, user, q)
    finally:          # also on cancellation: never leave a dead queue subscribed
        unsubscribe(user.user_id, q)


async def _serve(websocket: WebSocket, user: UserContext, q: asyncio.Queue) -> None:
    try:   # opening the app counts as returning: may earn a "while you were away" digest
        from engine.proactivity import engine_for
        await asyncio.get_running_loop().run_in_executor(None, lambda: engine_for(user).mark_active())
    except Exception:
        pass

    async def _watch_close() -> None:
        while True:
            m = await websocket.receive()
            if m.get("type") == "websocket.disconnect":
                return

    closed = asyncio.create_task(_watch_close())
    try:
        while True:
            # Wait up to 20 s for an event, then send a keepalive ping; stop as soon as the socket closes
            getter = asyncio.create_task(q.get())
            done, _ = await asyncio.wait({getter, closed}, timeout=20.0, return_when=asyncio.FIRST_COMPLETED)
            if closed in done:
                getter.cancel()
                logger.info(f"[ws] User '{user.user_id}' disconnected.")
                break
            if getter in done:
                await websocket.send_text(json.dumps(getter.result()))
            else:
                getter.cancel()
                await websocket.send_text(json.dumps({"type": "ping"}))
    except WebSocketDisconnect:
        logger.info(f"[ws] User '{user.user_id}' disconnected.")
    except Exception as e:
        logger.error(f"[ws] Error for '{user.user_id}': {e}")
    finally:
        closed.cancel()
