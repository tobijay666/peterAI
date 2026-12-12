"""
Authentication endpoints (AUTH_MODE=jwt).

POST /api/auth/signup   {name, email, password} -> {access_token}   create an account
POST /api/auth/login    {email, password}       -> {access_token}   sign in
GET  /api/auth/config                           -> {signup}         is sign-up open?

Accounts live in data/accounts.db (server/accounts.py); nobody is configured in .env.
In supabase mode the frontend talks to Supabase directly and these endpoints are unused.
"""

from __future__ import annotations

import threading
import time
from typing import Dict, List

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel

from server import accounts
from server.auth import AUTH_MODE, create_access_token

router = APIRouter(prefix="/api/auth", tags=["auth"])


# ---------------------------------------------------------------------------
# Simple brute-force brake: at most 10 failed sign-ins per email or address per 10 minutes
# ---------------------------------------------------------------------------

_FAIL_WINDOW = 600.0
_FAIL_MAX = 10
_failures: Dict[str, List[float]] = {}
_fail_lock = threading.Lock()


def _too_many(keys: List[str]) -> bool:
    now = time.monotonic()
    with _fail_lock:
        for k in keys:
            recent = [t for t in _failures.get(k, []) if now - t < _FAIL_WINDOW]
            _failures[k] = recent
            if len(recent) >= _FAIL_MAX:
                return True
    return False


def _note_failure(keys: List[str]) -> None:
    now = time.monotonic()
    with _fail_lock:
        for k in keys:
            _failures.setdefault(k, []).append(now)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class LoginRequest(BaseModel):
    email:    str
    password: str


class SignupRequest(BaseModel):
    email:    str
    password: str
    name:     str = ""


class LoginResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"


def _require_jwt_mode() -> None:
    if AUTH_MODE == "supabase":
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Use Supabase Auth directly in supabase mode.",
        )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/config")
def auth_config() -> Dict[str, bool]:
    return {"signup": AUTH_MODE != "supabase" and accounts.signup_allowed()}


@router.post("/signup", response_model=LoginResponse, status_code=status.HTTP_201_CREATED)
def signup(body: SignupRequest) -> LoginResponse:
    _require_jwt_mode()
    try:
        acct = accounts.create_account(body.email, body.password, body.name)
    except accounts.AccountError as e:
        code = status.HTTP_409_CONFLICT if "already exists" in str(e) else status.HTTP_400_BAD_REQUEST
        if "closed" in str(e):
            code = status.HTTP_403_FORBIDDEN
        raise HTTPException(status_code=code, detail=str(e))
    return LoginResponse(access_token=create_access_token(user_id=acct["id"], display_name=acct["name"]))


@router.post("/login", response_model=LoginResponse)
def login(body: LoginRequest, request: Request) -> LoginResponse:
    _require_jwt_mode()
    keys = ["email:" + body.email.strip().lower(), "ip:" + (request.client.host if request.client else "?")]
    if _too_many(keys):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                            detail="Too many failed sign-ins. Wait a few minutes and try again.")
    acct = accounts.authenticate(body.email, body.password)
    if not acct:
        _note_failure(keys)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )
    return LoginResponse(access_token=create_access_token(user_id=acct["id"], display_name=acct["name"]))
