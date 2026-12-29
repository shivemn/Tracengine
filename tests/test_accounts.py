import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient
from tracengine import accounts, billing, main

CREDS = {"handle": "tester", "password": "rainy-day-example"}
HEAD = {"X-Tracengine": "1"}


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACENGINE_DB", str(tmp_path / "accounts.db"))
    monkeypatch.delenv("TRACENGINE_SECURE", raising=False)
    for name in ("KEY_ID", "KEY_SECRET", "PLAN_ID", "WEBHOOK_SECRET"):
        monkeypatch.delenv("RAZORPAY_" + name, raising=False)
    accounts.counters.clear()


def client():
    return TestClient(main.app, headers=HEAD)


def register(c, handle="tester"):
    res = c.post("/api/auth/register", json=dict(CREDS, handle=handle))
    assert res.status_code == 200, res.text
    assert "httponly" in res.headers["set-cookie"].lower()
    assert "samesite=lax" in res.headers["set-cookie"].lower()
    return res.json()["recovery"]


def test_authentication_and_recovery():
    c = client()
    assert TestClient(main.app).post("/api/auth/register", json=CREDS).status_code == 403
    assert (
        c.post(
            "/api/auth/register", json=CREDS, headers={"Origin": "https://bad.example"}
        ).status_code
        == 403
    )
    key = register(c)
    with accounts.database() as db:
        row = dict(db.execute("select * from users").fetchone())
        assert key not in str(row) and CREDS["password"] not in str(row)
        assert db.execute("select token from sessions").fetchone()[0] != c.cookies.get("tracengine")
    assert c.post("/api/auth/register", json=CREDS).status_code == 409
    second = client()
    assert second.post("/api/auth/login", json=CREDS).status_code == 200
    assert second.post("/api/logout", json={}).status_code == 200
    assert second.get("/api/history").status_code == 401
    body = dict(CREDS, recovery=key, password="new-password-example")
    result = second.post("/api/auth/recover", json=body)
    assert result.json()["recovery"] != key
    assert c.get("/api/history").status_code == 401
    assert c.post("/api/auth/recover", json=body).status_code == 401
    assert c.post("/api/auth/login", json=CREDS).status_code == 401
    assert second.post("/api/account/delete", json=CREDS).status_code == 401
    assert second.post("/api/account/delete", json=body).status_code == 200
    assert second.get("/api/account").json()["user"] is None


def test_private_history(monkeypatch):
    c = client()

    def scan(save=True):
        return c.post(
            "/api/scans",
            headers={"X-Save-Summary": "1", "X-Account": "tester"} if save else {},
            data={"kind": "document"},
            files={"file": ("private.txt", b"confidential material")},
        )

    assert scan().status_code == 401
    register(c)
    assert "saved" not in scan(False).json()
    assert not c.get("/api/history").json()
    assert scan().json()["saved"]
    history = c.get("/api/history")
    assert history.json()[0]["metrics"]["Words"] == "2"
    assert "private" not in history.text and "confidential" not in history.text
    b = client()
    register(b, "another")
    assert b.get("/api/history").json() == []
    b.post("/api/history/delete/1", json={})
    assert len(c.get("/api/history").json()) == 1

    async def fake(payload):
        return {
            "kind": "document",
            "title": "Document inspected",
            "metrics": [],
            "rows": ["private"],
            "ocr_preview": ["confidential"],
        }

    monkeypatch.setattr(main, "job", fake)
    for _ in range(9):
        assert scan().json()["saved"]
    assert scan().json()["saved"] is False
    assert "private" not in c.get("/api/history").text
    assert c.post("/api/history/delete/0", json={}).status_code == 200
    assert c.get("/api/history").json() == []


def test_subscription_flow(monkeypatch):
    c = client()
    register(c)
    assert not c.get("/api/billing/plan").json()["enabled"]
    assert c.post("/api/billing/checkout", json={}).status_code == 503
    for name, val in dict(
        KEY_ID="rzp_test_demo", KEY_SECRET="fake", PLAN_ID="plan_Test", WEBHOOK_SECRET="verify"
    ).items():
        monkeypatch.setenv("RAZORPAY_" + name, val)
    current = {
        "id": "sub_Test",
        "plan_id": "plan_Test",
        "short_url": "https://rzp.io/example",
        "status": "created",
        "paid_count": 0,
    }
    creates = []

    def mock(path, body=None):
        if path == "plans/plan_Test":
            return dict(
                id="plan_Test",
                period="monthly",
                interval=1,
                item={"currency": "INR", "amount": billing.price()},
            )
        if path == "subscriptions":
            creates.append(body)
        elif path.endswith("/cancel"):
            assert body["cancel_at_cycle_end"]
        else:
            assert path == "subscriptions/sub_Test"
        return current.copy()

    monkeypatch.setattr(billing, "provider", mock)
    for _ in range(2):
        data = c.post("/api/billing/checkout", json={}).json()
        assert not data["user"]["pro"] and data["url"] == current["short_url"]
    assert len(creates) == 1
    assert c.post("/api/account/delete", json=CREDS).status_code == 409
    raw = json.dumps(
        {"payload": {"subscription": {"entity": {"id": "sub_Test", "status": "active"}}}}
    ).encode()
    endpoint = "/api/billing/webhook"
    hook = TestClient(main.app)
    assert hook.post(endpoint, content=raw).status_code == 403
    headers = {"X-Razorpay-Signature": hmac.new(b"verify", raw, hashlib.sha256).hexdigest()}

    def deliver():
        assert hook.post(endpoint, content=raw, headers=headers).status_code == 200
        return c.get("/api/account").json()["user"]

    assert not deliver()["pro"]
    current.update(status="active", current_end=accounts.now() + 3600, paid_count=1)
    assert deliver()["pro"] and deliver()["limit"] == 500
    assert c.post("/api/billing/cancel", json={}).json()["user"]["cancelling"]
    current.update(status="cancelled")
    assert not deliver()["pro"] and not deliver()["pro"]
    assert c.post("/api/account/delete", json=CREDS).status_code == 200


def test_secure_cookie_and_expiry(monkeypatch):
    monkeypatch.setenv("TRACENGINE_SECURE", "1")
    c = TestClient(main.app, base_url="https://testserver", headers=HEAD)
    res = c.post("/api/auth/register", json=CREDS)
    assert (
        "__Host-tracengine" in res.headers["set-cookie"] and "Secure" in res.headers["set-cookie"]
    )
    assert c.get("/api/history").status_code == 200
    monkeypatch.setattr(accounts, "now", lambda: 9999999999)
    assert c.get("/api/history").status_code == 401
