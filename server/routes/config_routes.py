"""GET /api/config — feature flags and capabilities the web client adapts to."""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends

from core import features
from core.user_context import UserContext
from server.auth import get_current_user

router = APIRouter(prefix="/api", tags=["config"])


@router.get("/config")
def config(user: UserContext = Depends(get_current_user)) -> Dict[str, Any]:
    voice: Dict[str, Any] = {"stt": False, "tts": False}
    if features.voice_mode() != "off":
        try:
            from server.voice import capabilities
            voice = capabilities()
        except Exception:
            pass
    return {
        "voice_mode": features.voice_mode(),
        "voice": voice,
        "proactivity_mode": features.proactivity_mode(),
        "mind_v2": features.mind_v2(),
        "streaming": features.chat_streaming(),
        "display_name": user.display_name,
    }
