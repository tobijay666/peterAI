"""Insights inbox (phase P).

GET  /api/insights?unread_only=&limit=      newest first
GET  /api/insights/digest                    the pending "while you were away" digest, once
GET  /api/insights/settings                  quiet hours, interruption gap, kinds, time zone
PUT  /api/insights/settings                  partial update (422 on any invalid field)
POST /api/insights/read_all
POST /api/insights/{id}/read | dismiss
POST /api/insights/{id}/feedback             {"useful": bool}
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from core import features
from core.user_context import UserContext
from engine.proactivity import HM_RE, KINDS, engine_for, valid_tz
from server.auth import get_current_user

router = APIRouter(prefix="/api/insights", tags=["insights"])


class SettingsPatch(BaseModel):
    quiet_start: Optional[str] = Field(default=None, pattern=HM_RE.pattern)
    quiet_end: Optional[str] = Field(default=None, pattern=HM_RE.pattern)
    interrupt_gap_min: Optional[int] = Field(default=None, ge=0, le=24 * 60)
    kinds: Optional[Dict[str, bool]] = None
    tz: Optional[str] = Field(default=None, max_length=64)

    @field_validator("kinds")
    @classmethod
    def _known_kinds(cls, v: Optional[Dict[str, bool]]) -> Optional[Dict[str, bool]]:
        if v is not None:
            unknown = sorted(set(v) - set(KINDS))
            if unknown:
                raise ValueError(f"unknown insight kinds: {', '.join(unknown)}")
        return v

    @field_validator("tz")
    @classmethod
    def _known_tz(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not valid_tz(v):
            raise ValueError("unknown time zone")
        return v


class Feedback(BaseModel):
    useful: bool


@router.get("")
def list_insights(unread_only: bool = False, limit: int = 50, user: UserContext = Depends(get_current_user)) -> Dict[str, Any]:
    eng = engine_for(user)
    eng.store.purge_expired()
    items = eng.store.list(unread_only=unread_only, limit=limit)
    return {"mode": features.proactivity_mode(), "insights": [i.to_dict() for i in items],
            "unread": len(eng.store.list(unread_only=True, limit=200))}


@router.get("/digest")
def take_digest(user: UserContext = Depends(get_current_user)) -> Dict[str, Any]:
    """The "while you were away" digest, if one is pending; cleared once returned."""
    return {"digest": engine_for(user).take_digest()}


@router.get("/settings")
def get_settings(user: UserContext = Depends(get_current_user)) -> Dict[str, Any]:
    s = engine_for(user).store.settings()
    last = engine_for(user).store.get("last_interrupt")
    return {**{k: v for k, v in s.items() if k != "weights"}, "weights": s["weights"], "last_interrupt": last,
            "kind_names": list(KINDS)}


@router.put("/settings")
def put_settings(body: SettingsPatch, user: UserContext = Depends(get_current_user)) -> Dict[str, Any]:
    patch = {k: v for k, v in body.model_dump().items() if v is not None}
    return engine_for(user).store.update_settings(patch)


@router.post("/read_all")
def read_all(user: UserContext = Depends(get_current_user)) -> Dict[str, Any]:
    return {"updated": engine_for(user).store.mark_all_read()}


@router.post("/{insight_id}/feedback")
def feedback(insight_id: str, body: Feedback, user: UserContext = Depends(get_current_user)) -> Dict[str, Any]:
    if not engine_for(user).feedback(insight_id, body.useful):
        raise HTTPException(status_code=404, detail="Insight not found.")
    return {"ok": True}


@router.post("/{insight_id}/{action}")
def act(insight_id: str, action: str, user: UserContext = Depends(get_current_user)) -> Dict[str, Any]:
    store = engine_for(user).store
    if action == "read":
        ok = store.mark(insight_id, read=True)
    elif action == "dismiss":
        ok = store.mark(insight_id, dismissed=True, read=True)
    else:
        raise HTTPException(status_code=404, detail="Unknown action.")
    if not ok:
        raise HTTPException(status_code=404, detail="Insight not found.")
    return {"ok": True}
