"""User accounts for the web console (AUTH_MODE=jwt).

People create their own account from the sign-in page; nothing is configured in .env.
Accounts live in a small SQLite database under the data root (data/accounts.db).

Passwords are hashed with scrypt (Python standard library) and a random per-user salt:
    scrypt$<n>$<r>$<p>$<salt hex>$<hash hex>
Each account gets a random id ("u_" + 16 hex), which also names the user's memory folder
(data/users/<id>/), so an email address never ends up in a file path.

ALLOW_SIGNUP=false in .env closes sign-up (existing accounts can still sign in).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from core.paths import data_path

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD = 8
MAX_PASSWORD = 256
MAX_NAME = 60

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2 ** 14, 8, 1
_lock = threading.Lock()


class AccountError(ValueError):
    """A sign-up or sign-in problem that is safe to show the user."""


def signup_allowed() -> bool:
    return os.environ.get("ALLOW_SIGNUP", "true").strip().lower() not in ("0", "false", "no", "off")


def _db_path() -> Path:
    return data_path("accounts.db")


def _conn() -> sqlite3.Connection:
    p = _db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(p))
    c.row_factory = sqlite3.Row
    c.execute(
        """CREATE TABLE IF NOT EXISTS accounts (
               id            TEXT PRIMARY KEY,
               email         TEXT NOT NULL UNIQUE,
               name          TEXT NOT NULL,
               password_hash TEXT NOT NULL,
               created_at    REAL NOT NULL,
               last_login    REAL
           );""")
    return c


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=32)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_hex, hash_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt_hex),
                                n=int(n), r=int(r), p=int(p), dklen=len(hash_hex) // 2)
        return hmac.compare_digest(digest.hex(), hash_hex)
    except Exception:
        return False


# A real hash to compare against when the email is unknown, so a wrong email and a wrong
# password take the same time (no way to probe which emails have accounts).
_DUMMY_HASH = hash_password(secrets.token_hex(16))


def _norm_email(email: str) -> str:
    return (email or "").strip().lower()


def create_account(email: str, password: str, name: str = "") -> Dict[str, Any]:
    email = _norm_email(email)
    name = " ".join((name or "").split())[:MAX_NAME]
    if not signup_allowed():
        raise AccountError("Sign-up is closed on this server.")
    if not _EMAIL.match(email) or len(email) > 254:
        raise AccountError("Enter a valid email address.")
    if len(password or "") < MIN_PASSWORD:
        raise AccountError(f"Use a password of at least {MIN_PASSWORD} characters.")
    if len(password) > MAX_PASSWORD:
        raise AccountError("That password is too long.")
    account = {"id": "u_" + uuid.uuid4().hex[:16], "email": email,
               "name": name or email.split("@")[0], "created_at": time.time()}
    pw_hash = hash_password(password)
    with _lock, _conn() as c:
        try:
            c.execute("INSERT INTO accounts (id, email, name, password_hash, created_at) VALUES (?, ?, ?, ?, ?);",
                      (account["id"], email, account["name"], pw_hash, account["created_at"]))
        except sqlite3.IntegrityError:
            raise AccountError("An account with that email already exists. Sign in instead.")
    return account


def authenticate(email: str, password: str) -> Optional[Dict[str, Any]]:
    """The account for these credentials, or None (same response time either way)."""
    email = _norm_email(email)
    with _conn() as c:
        row = c.execute("SELECT * FROM accounts WHERE email = ?;", (email,)).fetchone()
    if row is None:
        verify_password(password or "", _DUMMY_HASH)
        return None
    if not verify_password(password or "", row["password_hash"]):
        return None
    with _lock, _conn() as c:
        c.execute("UPDATE accounts SET last_login = ? WHERE id = ?;", (time.time(), row["id"]))
    return {"id": row["id"], "email": row["email"], "name": row["name"]}


def get_account(account_id: str) -> Optional[Dict[str, Any]]:
    with _conn() as c:
        row = c.execute("SELECT id, email, name FROM accounts WHERE id = ?;", (account_id,)).fetchone()
    return dict(row) if row else None
