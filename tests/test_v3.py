"""Model integrity, consent, failure handling and CPU scoring through the isolated worker."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from tracengine import dino, dino_cpu, images, main
from tracengine.detectors import weights

ROOT = Path(__file__).resolve().parents[1]


def send(estimate=True):
    img = np.random.default_rng(567).integers(0, 256, (288, 320, 3), dtype=np.uint8)
    data = io.BytesIO()
    Image.fromarray(img).save(data, format="PNG")
    return TestClient(main.app, headers={"X-Tracengine": "1"}).post(
        "/api/scans",
        files={"file": ("example.png", data.getvalue())},
        data={"kind": "image", "estimate": str(int(estimate)), "detector": "v3"},
    )


def test_v3_requires_configuration_and_consent(monkeypatch):
    monkeypatch.setattr(main, "V3", False)
    assert send().status_code == 422
    monkeypatch.setattr(main, "V3", True)
    assert send(False).status_code == 422


def test_spectra_and_eligibility():
    rng = np.random.default_rng(321)
    pixels = rng.integers(0, 256, (312, 400, 3), dtype=np.uint8)
    vector = dino.spectral(pixels)
    assert vector.shape == (816,) and np.isfinite(vector).all()
    assert np.allclose(dino.basis() @ dino.basis().T, np.eye(8), atol=1e-6)
    report = {"findings": []}
    images.assess_image(np.zeros_like(pixels), report, True)
    assert "Skipped" in str(report) and "image_probe" not in report


def test_integrity_and_missing_encoder(monkeypatch, tmp_path):
    fake = tmp_path / "weights"
    monkeypatch.setattr(dino, "FILE", fake)
    dino_cpu.cpu.cache_clear()
    for _ in range(2):
        report = {"findings": []}
        images.assess_image(
            np.random.default_rng(1).integers(0, 256, (324, 400, 3), dtype=np.uint8), report, True
        )
        assert "unavailable" in str(report) and "image_probe" not in report
        fake.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        dino.verify(b"corrupt")


def test_benchmark_matches_adapter():
    fit = json.loads((ROOT / "ml/v3_fit.json").read_text())
    results = json.loads((ROOT / "ml/image_v3_benchmark.json").read_text())
    state = weights("image", "v3")
    raw = (ROOT / "services/api/tracengine/image_v3.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == fit["model_sha256"] == results["model_sha256"]
    assert state["threshold"] == fit["training"]["threshold"]
    assert fit["training"]["update_norm"] > 0 and state["encoder_sha256"] == dino.SHA
    assert fit["training"]["calibration"]["fpr"] <= 0.005
    for split in [*results["sets"].values(), *results["stress"].values()]:
        for key in ["positives", "negatives"]:
            assert split["v2"][key] == split["v3"][key]
        for metrics in split.values():
            for rate, k, n in [("recall", "tp", "positives"), ("fpr", "fp", "negatives")]:
                if metrics[n]:
                    assert metrics[rate] == round(metrics[k] / metrics[n], 5)


@pytest.mark.skipif(not dino.FILE.is_file(), reason="Requires optional DINOv2-S encoder")
def test_full_cpu_scan(monkeypatch):
    monkeypatch.setattr(main, "V3", True)
    response = send()
    assert response.status_code == 200, response.text[:100]
    signal = response.json()["image_probe"]
    assert signal["model"] == "image-v3" and 0 <= signal["score"] <= 1
    assert signal["flag"] == (signal["score"] >= signal["threshold"])


def test_v3_evaluation_protocol():
    fit = json.loads((ROOT / "ml/v3_fit.json").read_text())
    report = json.loads((ROOT / "ml/image_v3_benchmark.json").read_text())
    for stage in ("train", "validation", "calibration"):
        counts = fit["counts"][stage]
        assert set(counts) == {
            "julienlucas-0",
            "julienlucas-1",
            "rawal-0",
            "rawal-1",
            "ADM-1",
            "glide-1",
            "VQDM-1",
            "MidJourney-1",
        }
        assert min(counts.values()) > 0
    assert set(fit["counts"]["wukong"]) == {"wukong-1"}
    assert set(fit["counts"]["coco2"]) == {"coco2-0"}
    assert sum(x["retained"] for x in fit["coverage"].values()) == sum(
        sum(split.values()) for split in fit["counts"].values()
    )
    matched = report["stress_sample"]["unique_matched"]
    assert 0 < matched <= report["stress_sample"]["all_views_eligible"] <= 300
    original = report["stress"]["original"]["v3"]
    assert original["positives"] + original["negatives"] == matched
    for group in ("chromium", "social"):
        for key in ("positives", "negatives"):
            assert report["stress"][group]["v3"][key] == original[key]
    required = [report["sets"][k]["v3"] for k in ("original_four", "synthbuster", "new_holdout")]
    assert report["meets_target"] == all(
        x["tp"] >= 0.7 * x["positives"] and x["fp"] < 0.01 * x["negatives"] for x in required
    )
    for name, changes in report["paired_changes"].items():
        group = report["sets"][name]
        assert group["v3"]["tp"] - group["v2"]["tp"] == (
            changes["new_detections"] - changes["lost_detections"]
        )
        assert group["v3"]["fp"] - group["v2"]["fp"] == (
            changes["new_false_alarms"] - changes["resolved_false_alarms"]
        )
