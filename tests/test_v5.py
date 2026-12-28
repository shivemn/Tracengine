"""Contract, export and benchmark checks for the selective image detector."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from tracengine import dino, images, main, model, v5_model
from tracengine.detectors import weights
from tracengine.signal5 import prepare

ROOT = Path(__file__).resolve().parents[1]


def photo():
    return np.random.default_rng(540).integers(0, 256, (362, 409, 3), dtype=np.uint8)


def send(**fields):
    data = {"kind": "image", "estimate": "1", "detector": "v5", **fields}
    file = io.BytesIO()
    Image.fromarray(photo()).save(file, format="PNG")
    with TestClient(main.app, headers={"X-Tracengine": "1"}) as client:
        return client.post("/api/scans", files={"file": ("photo.png", file.getvalue())}, data=data)


def test_v5_is_separate_and_opt_in(monkeypatch):
    monkeypatch.setattr(main, "V4", True)
    monkeypatch.setattr(main, "V5", False)
    assert send().status_code == 422
    monkeypatch.setattr(main, "V5", True)
    assert send(estimate="0").status_code == 422
    assert send(kind="code").status_code == 422


def test_frequency_grid():
    flat = np.full((192, 192, 3), 100, np.uint8)
    assert not prepare(flat)[1].any()
    for x in [photo(), flat]:
        pixels, grid = prepare(x)
        assert grid.shape == (14, 24, 24) and grid.dtype == np.uint8
        assert pixels.shape == (64, 64, 3)
    assert prepare(photo())[1].any()


def test_no_fallback_or_false_reassurance(monkeypatch):
    def broken(_):
        raise ValueError("Wrong checkpoint")

    monkeypatch.setattr(v5_model, "score", broken)
    r = {"findings": [], "limits": []}
    images.assess_image(photo(), r, "v5")
    assert "v5 unavailable" in str(r) and "image_probe" not in r
    monkeypatch.setattr(v5_model, "score", lambda _: None)
    images.assess_image(photo(), r, "v5")
    assert r["image_probe"]["status"] == "abstained"
    assert r["image_probe"]["flag"] is None and r["image_probe"]["score"] is None
    assert "Inconclusive" not in str(r)
    for value, flag in [(0.1, False), (1.0, True)]:
        monkeypatch.setattr(v5_model, "score", lambda _, v=value: v)
        images.assess_image(photo(), r, "v5")
        assert r["image_probe"]["status"] == "scored" and r["image_probe"]["flag"] is flag


def test_cutoff_distance_and_bad_scores():
    p = dict(threshold=0.5, mix=[1.0, 0.0, 0.0], distance=2.0, margin=0.12)
    raw = np.array([[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    prob, skip = v5_model.decide(raw, np.array([1.0, 1.0, 1.0, 2.1]), [0.1] * 4, p)
    assert skip.tolist() == [False, True, False, True]
    assert ((prob >= 0.5) & ~skip).tolist() == [False, False, True, False]
    with pytest.raises(ValueError):
        v5_model.decide(raw, np.array([1.0, 1.0, np.nan, 2.1]), [0.1] * 4, p)


def test_v5_integrity_and_batch():
    p = weights("image", "v5")
    state = v5_model.unpack(p)
    rng = np.random.default_rng(555)
    x = rng.normal(size=(4, 8448)).astype(np.float32)
    grid = rng.integers(0, 256, (4, 14, 24, 24), dtype=np.uint8)
    raw, dist = v5_model.features(x, grid, state)
    for i in range(len(x)):
        s, d = v5_model.features(x[i : i + 1], grid[i : i + 1], state)
        np.testing.assert_allclose(s[0], raw[i], atol=2e-5)
        np.testing.assert_allclose(d[0], dist[i], atol=2e-5)
    for field, value in [
        ("encoder", "x"),
        ("mix", [0.0, 1.0, 1.0]),
        ("mix", [1.0, np.nan, 1.0]),
        ("parent", "x"),
        ("threshold", 1),
        ("margin", 0),
        ("head", "AAAA"),
        ("distance", np.nan),
    ]:
        with pytest.raises(ValueError):
            v5_model.unpack({**p, field: value})


@pytest.mark.skipif(
    not dino.FILE.is_file() or not (model.ROOT / "model.safetensors").is_file(),
    reason="Requires both preview encoders",
)
def test_v5_worker(monkeypatch):
    for name in ("V3", "V4", "MODEL"):
        monkeypatch.setattr(main, name, False)
    monkeypatch.setattr(main, "V5", True)
    response = send()
    assert response.status_code == 200
    result = response.json()["image_probe"]
    assert result["model"] == "image-v5"
    if result["status"] == "scored":
        assert 0 <= result["score"] <= 1
        assert result["flag"] == (result["score"] >= result["threshold"])
    else:
        assert result["status"] == "abstained" and result["score"] is result["flag"] is None


def test_v5_protocol():
    fit = json.loads((ROOT / "ml/v5_fit.json").read_text())
    report = json.loads((ROOT / "ml/image_v5_benchmark.json").read_text())
    raw = (ROOT / "services/api/tracengine/image_v5.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == fit["sha256"] == report["model_sha256"]
    assert fit["fit"]["threshold"] == weights("image", "v5")["threshold"]
    assert fit["fit"]["adapter_norm"] > 0
    assert set(fit["splits"]["train"]["views"]) == {"original", "resize", "crop", "feed", "jpeg"}
    assert set(report["required"]) == {
        "julienlucas",
        "rawal",
        "synthbuster",
        "wukong_coco",
        "nano_open_images",
        "flickr",
        "coco",
        "fresh",
        "realvis",
        "dped_camera",
        "dped_kvadra",
        "phone",
        "dslr",
        "dresden_other",
        "five",
    }
    for stage in ("train", "validation", "calibration"):
        assert not set(fit["splits"][stage]["sources"]) & {
            "nano-1",
            "oi-0",
            "wukong-1",
            "flickr-0",
            "flickrb-0",
            "fresh-1",
            "realvis-1",
            "dped_camera-0",
            "dped_kvadra-0",
            "phone-0",
            "dslr-0",
            "dresden_other-0",
            "five-0",
        }
    failed = []
    for name in report["required"]:
        pair = report["sets"][name]
        r = pair["v5"]
        p, n = r["positives"], r["negatives"]
        assert (p, n) == (pair["v4"]["positives"], pair["v4"]["negatives"])
        assert r["abstained"] + r["scored_positives"] + r["scored_negatives"] == p + n > 0
        if p:
            assert r["recall"] == round(r["tp"] / p, 6)
        if n:
            assert r["fpr"] == round(r["fp"] / n, 6)
        if (
            r["tp"] * 10 < 7 * p
            or (n and r["fp"] * 100 >= r["scored_negatives"])
            or r["abstained"] * 10 > p + n
        ):
            failed.append(name)
    assert failed == report["failed"] and report["meets_target"] == (not failed)
    assert len(report["stress"]) == 6
    for stress in report["stress"].values():
        for n in ("positives", "negatives"):
            assert stress["original"]["v5"][n] == stress["transformed"]["v5"][n] > 0
