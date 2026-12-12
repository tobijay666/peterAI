"""Feature flags for the phase W/M/P/V work, read from the environment.

Every flag defaults to the safe value, so with no settings Peter behaves
exactly as before:

    VOICE_MODE        off | shadow | on     (default off)
    PROACTIVITY_MODE  off | shadow | on     (default shadow: logs insights, shows none)
    MIND_V2           true | false          (default true: new mind controls)
    CHAT_STREAMING    true | false          (default true: sentences stream to the chat)
"""
from __future__ import annotations

import os

_MODES = ("off", "shadow", "on")


def _mode(name: str, default: str) -> str:
    v = os.getenv(name, default).strip().lower()
    return v if v in _MODES else default


def voice_mode() -> str:
    return _mode("VOICE_MODE", "off")


def proactivity_mode() -> str:
    return _mode("PROACTIVITY_MODE", "shadow")


def _flag(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def mind_v2() -> bool:
    return _flag("MIND_V2", True)


def chat_streaming() -> bool:
    return _flag("CHAT_STREAMING", True)
