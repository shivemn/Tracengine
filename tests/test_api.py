import io

from fastapi.testclient import TestClient
from PIL import Image
from tracengine.main import app

client = TestClient(app, headers={"X-Tracengine": "1"})


def test_input_guards():
    assert TestClient(app).post("/api/scans").status_code == 403
    assert client.post("/api/scans", headers={"Origin": "https://example.com"}).status_code == 403
    assert client.post("/api/scans", data={"kind": "code", "repo": "../../bad"}).status_code == 422
    assert (
        client.post(
            "/api/scans", data={"kind": "image"}, files={"file": ("a.png", b"bogus")}
        ).status_code
        == 422
    )


def test_each_worker():
    stream = io.BytesIO()
    Image.new("RGB", (80, 80)).save(stream, "PNG")
    for mode, name, data in [
        ("image", "a.png", stream.getvalue()),
        ("code", "a.py", b"print(1)"),
        ("document", "a.txt", b"Hello"),
    ]:
        res = client.post("/api/scans", data={"kind": mode}, files={"file": (name, data)})
        assert res.status_code == 200, res.text
        assert res.json()["kind"] == mode and res.headers["cache-control"] == "no-store"


def test_source_pair():
    response = client.post(
        "/api/scans",
        data={"kind": "code"},
        files={"file": ("feature.ts", b"const n=2"), "reference": ("old.ts", b"const n=1")},
    )
    assert response.json()["changes"] == dict(modified=1, added=0, removed=0)
