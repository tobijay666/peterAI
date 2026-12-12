"""Self-service accounts: sign up, sign in, nothing configured in .env."""
from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from server import accounts  # noqa: E402
from server.routes import auth_routes  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PETER_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("PETER_USERS", raising=False)
    monkeypatch.delenv("ALLOW_SIGNUP", raising=False)
    auth_routes._failures.clear()
    from server.app import create_app
    return TestClient(create_app())


def _me(client, token):
    from server.auth import _verify_token
    return _verify_token(token)


def test_sign_up_then_sign_in(client, tmp_path):
    r = client.post("/api/auth/signup", json={"name": "Nila", "email": "Nila@Example.com", "password": "correct horse"})
    assert r.status_code == 201
    claims = _me(client, r.json()["access_token"])
    assert claims["display_name"] == "Nila" and claims["sub"].startswith("u_")

    r2 = client.post("/api/auth/login", json={"email": "nila@example.com", "password": "correct horse"})
    assert r2.status_code == 200
    assert _me(client, r2.json()["access_token"])["sub"] == claims["sub"]       # same account, case-insensitive email
    assert (tmp_path / "accounts.db").exists()


def test_each_account_gets_its_own_memory(client):
    a = _me(client, client.post("/api/auth/signup", json={"email": "a@x.io", "password": "password-a"}).json()["access_token"])
    b = _me(client, client.post("/api/auth/signup", json={"email": "b@x.io", "password": "password-b"}).json()["access_token"])
    assert a["sub"] != b["sub"]
    from core.user_context import web_context
    assert web_context(a["sub"], "A").chroma_dir != web_context(b["sub"], "B").chroma_dir
    assert "@" not in str(web_context(a["sub"], "A").chroma_dir)            # no email in file paths


@pytest.mark.parametrize("body,code,msg", [
    ({"email": "not-an-email", "password": "longenough"}, 400, "valid email"),
    ({"email": "x@y.io", "password": "short"}, 400, "at least 8"),
])
def test_bad_sign_ups_are_refused(client, body, code, msg):
    r = client.post("/api/auth/signup", json=body)
    assert r.status_code == code and msg in r.json()["detail"]


def test_duplicate_email_is_refused(client):
    client.post("/api/auth/signup", json={"email": "dup@x.io", "password": "password1"})
    r = client.post("/api/auth/signup", json={"email": "DUP@x.io", "password": "password2"})
    assert r.status_code == 409 and "Sign in instead" in r.json()["detail"]


def test_wrong_password_and_unknown_email_look_the_same(client):
    client.post("/api/auth/signup", json={"email": "me@x.io", "password": "right-password"})
    wrong = client.post("/api/auth/login", json={"email": "me@x.io", "password": "wrong-password"})
    unknown = client.post("/api/auth/login", json={"email": "nobody@x.io", "password": "whatever1"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_repeated_failures_are_slowed_down(client):
    client.post("/api/auth/signup", json={"email": "me@x.io", "password": "right-password"})
    for _ in range(auth_routes._FAIL_MAX):
        client.post("/api/auth/login", json={"email": "me@x.io", "password": "nope-nope"})
    r = client.post("/api/auth/login", json={"email": "me@x.io", "password": "right-password"})
    assert r.status_code == 429


def test_signup_can_be_closed(client, monkeypatch):
    client.post("/api/auth/signup", json={"email": "first@x.io", "password": "password1"})
    monkeypatch.setenv("ALLOW_SIGNUP", "false")
    assert client.get("/api/auth/config").json() == {"signup": False}
    r = client.post("/api/auth/signup", json={"email": "second@x.io", "password": "password2"})
    assert r.status_code == 403
    assert client.post("/api/auth/login", json={"email": "first@x.io", "password": "password1"}).status_code == 200


def test_env_users_no_longer_sign_in(client, monkeypatch):
    import hashlib
    monkeypatch.setenv("PETER_USERS", '[{"id": "u1", "email": "old@x.io", "password_hash": "%s", "name": "Old"}]'
                       % hashlib.sha256(b"oldpassword").hexdigest())
    assert client.post("/api/auth/login", json={"email": "old@x.io", "password": "oldpassword"}).status_code == 401


def test_passwords_are_salted_scrypt():
    h1, h2 = accounts.hash_password("same password"), accounts.hash_password("same password")
    assert h1 != h2 and h1.startswith("scrypt$")
    assert accounts.verify_password("same password", h1) and not accounts.verify_password("other", h1)
