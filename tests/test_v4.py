"""The v4 preview must be explicit, reproducible and fail closed."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from tracengine import dino, images, main, v4_model
from tracengine.detectors import weights
from tracengine.forensics import texture

ROOT = Path(__file__).resolve().parents[1]


def photo():
    return np.random.default_rng(445).integers(0, 256, (342, 410, 3), dtype=np.uint8)


def send(**fields):
    request = {"kind": "image", "estimate": "1", "detector": "v4"}
    request.update(fields)
    file = io.BytesIO()
    Image.fromarray(photo()).save(file, format="PNG")
    with TestClient(main.app, headers={"X-Tracengine": "1"}) as client:
        return client.post(
            "/api/scans", files={"file": ("photo.png", file.getvalue())}, data=request
        )


def test_v4_consent(monkeypatch):
    monkeypatch.setattr(main, "V4", False)
    monkeypatch.setattr(main, "V3", True)
    assert send().status_code == 422
    monkeypatch.setattr(main, "V4", True)
    assert send(estimate="0").status_code == 422
    assert send(kind="code").status_code == 422
    assert send(detector="v9").status_code == 422


def test_native_features():
    for x in (photo(), np.zeros((192, 192, 3), np.uint8)):
        vector = texture(x)
        assert vector.shape == (546,) and np.isfinite(vector).all()
    report = {"findings": []}
    images.assess_image(photo()[:180], report, "v4")
    assert "Skipped" in str(report) and "image_probe" not in report


def test_v4_unavailable(monkeypatch):
    def fail(_):
        raise ValueError("Invalid weights")

    monkeypatch.setattr(v4_model, "score", fail)
    report = {"findings": []}
    images.assess_image(photo(), report, "v4")
    assert "v4 unavailable" in str(report) and "image_probe" not in report


def test_model_integrity_and_batch_equivalence():
    params = weights("image", "v4")
    state = v4_model.unpack(params)
    x = np.random.default_rng(12).standard_normal((10, 1363)).astype(np.float32)
    np.testing.assert_allclose(
        v4_model.predict(x, state), [v4_model.predict(z, state) for z in x], atol=1e-5
    )
    for field, value in [("v3_sha256", "bad"), ("head", "AAAA"), ("threshold", 0)]:
        with pytest.raises(ValueError):
            v4_model.unpack({**params, field: value})


@pytest.mark.skipif(not dino.FILE.is_file(), reason="Requires optional DINOv2-S")
def test_v4_worker(monkeypatch):
    monkeypatch.setattr(main, "V3", False)
    monkeypatch.setattr(main, "V4", True)
    response = send()
    assert response.status_code == 200
    assert "Synthbuster Plus" in str(response.json()["limits"])
    result = response.json()["image_probe"]
    assert result["model"] == "image-v4"
    assert 0 <= result["score"] <= 1
    assert result["flag"] == (result["score"] >= result["threshold"])


def test_v4_protocol():
    fit = json.loads((ROOT / "ml/v4_fit.json").read_text())
    report = json.loads((ROOT / "ml/image_v4_benchmark.json").read_text())
    raw = (ROOT / "services/api/tracengine/image_v4.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == fit["model_sha256"] == report["model_sha256"]
    assert fit["fit"]["threshold"] == weights("image", "v4")["threshold"]
    assert fit["fit"]["worst_view_false_alarms"] <= 0.005 * fit["fit"]["controls"]
    sources = fit["splits"]["train"]["sources"]
    assert {"flux-1", "sdxl-1", "gpt-1"} <= set(sources)
    assert any(s.startswith("imagen-4") for s in sources)
    assert fit["splits"]["train"]["copies"] > 0
    for stage in ("train", "calibration", "validation"):
        assert not set(fit["splits"][stage]["sources"]) & {
            "nano-1",
            "oi-0",
            "wukong-1",
            "flickr-0",
            "flickrb-0",
        }
    assert set(report["required"]) == {
        "julienlucas",
        "rawal",
        "synthbuster",
        "coco",
        "nano_open_images",
        "wukong_coco",
        "flickr",
    }
    failed = []
    for name in report["required"]:
        pair = report["sets"][name]
        current = pair["v4"]
        for n in ("positives", "negatives"):
            assert current[n] == pair["v3"][n]
        if (
            current["tp"] * 10 < current["positives"] * 7
            or current["fp"] * 100 >= current["negatives"]
        ):
            failed.append(name)
    assert failed == report["failed"]
    assert report["meets_target"] == (not failed)
    for pair in [*report["compression"].values(), report["screenshots"]]:
        alt = pair.get("jpeg") or pair["chromium"]
        for n in ("positives", "negatives"):
            assert pair["original"]["v4"][n] == alt["v4"][n] > 0
