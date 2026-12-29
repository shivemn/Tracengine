"""Verify the optional research preview, model dependencies and release evidence."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from tracengine import dino, images, main, v6_model, v61_model
from tracengine.detectors import weights

ROOT = Path(__file__).resolve().parents[1]


def photo():
    return np.random.default_rng(610).integers(0, 256, (255, 320, 3), dtype=np.uint8)


def test_v61_requires_consent_and_own_toggle(monkeypatch):
    buf = io.BytesIO()
    Image.fromarray(photo()).save(buf, "PNG")
    with TestClient(main.app, headers={"X-Tracengine": "1"}) as client:

        def send(estimate="1"):
            return client.post(
                "/api/scans",
                files={"file": ("image.png", buf.getvalue())},
                data={"kind": "image", "estimate": estimate, "detector": "v6.1"},
            )

        monkeypatch.setattr(main, "V6", True)
        monkeypatch.setattr(main, "V61", False)
        assert client.get("/api/health").json()["image_v61"] is False
        assert send().status_code == 422
        for name in ("V3", "V4", "V5", "V6", "MODEL"):
            monkeypatch.setattr(main, name, False)
        monkeypatch.setattr(main, "V61", True)
        assert client.get("/api/health").json()["image_v61"] is True
        assert send("0").status_code == 422
        if dino.FILE.is_file():
            result = send().json()["image_probe"]
            assert result["model"] == "image-v6.1"
            assert result["status"] in ("scored", "abstained")


def test_preview_no_silent_fallback(monkeypatch):
    monkeypatch.setattr(v61_model, "score", lambda _: None)
    report = {"findings": [], "limits": []}
    images.assess_image(photo(), report, "v6.1")
    probe = report["image_probe"]
    assert probe["status"] == "abstained" and probe["score"] is probe["flag"] is None
    assert "image-v6.1 abstained" in str(report)

    def missing(_):
        raise ValueError

    monkeypatch.setattr(v61_model, "score", missing)
    report = {"findings": [], "limits": []}
    images.assess_image(photo(), report, "v6.1")
    assert "v6.1 unavailable" in str(report) and "image_probe" not in report


def test_v61_integrity_and_single_encoder(monkeypatch):
    params = weights("image", "v6.1")
    for field, value in [
        ("parent_sha256", "bad"),
        ("head", "AAAA"),
        ("version", "image-v6"),
        ("encoder", "bad"),
        ("threshold", 0),
        ("margin", np.nan),
    ]:
        with pytest.raises(ValueError):
            v61_model.unpack({**params, field: value})
    state = v61_model.unpack(params)
    x = np.random.default_rng(61).normal(size=(4, v61_model.DIM)).astype(np.float16)
    np.testing.assert_allclose(
        v61_model.parts(x, state), [v61_model.parts(row, state) for row in x], atol=5e-5
    )
    calls = []

    def encode(im):
        calls.append(im.shape)
        return x[0]

    monkeypatch.setattr(v6_model, "vector", encode)
    v61_model.score(photo())
    assert calls == [photo().shape]


def test_frozen_v61_evaluation():
    fit = json.loads((ROOT / "ml/v61_fit.json").read_text())
    report = json.loads((ROOT / "ml/image_v61_benchmark.json").read_text())
    raw = (ROOT / "services/api/tracengine/image_v6.1.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == fit["sha256"] == report["sha256"]
    assert report["parent_sha256"] == v61_model.parent_digest()
    assert not set(report["coverage"]).intersection(fit["coverage"])
    cal = fit["fit"]["calibration"]
    assert cal["errors_any_view"] <= cal["budget"] <= cal["controls"] * 0.008
    train = fit["splits"]["train"]
    assert train["views"]["screen"] > 0
    assert train["views"]["shared"] == fit["fit"]["selection"]["triplets"] > 0
    assert train["sources"]["SD15-1"] > 0
    assert set(report["required"]) == {
        "julienlucas",
        "rawal",
        "synthbuster",
        "coco",
        "wildfake",
        "genimage_sd15",
        "nano_open",
        "flux",
        "flux_coco",
        "dresden",
        "fivek",
        "phones",
    }
    for version in ("v6", "v6.1"):
        result = report[version]
        assert result["threshold"] == weights("image", version)["threshold"]
        failures = []
        for group in report["required"]:
            cell = result["sets"][group]
            if cell is None:
                assert group == "flux"
                assert report["coverage"][group] == {"input": 600, "eligible": 0, "retained": 0}
                failures.append(group)
                continue
            pos, neg = cell["positives"], cell["negatives"]
            assert (
                pos + neg
                == cell["scored_positives"] + cell["scored_negatives"] + cell["abstained"]
                > 0
            )
            for field in ("positives", "negatives"):
                assert cell[field] == report["v6"]["sets"][group][field]
            if pos:
                assert cell["recall"] == round(cell["tp"] / pos, 6)
            if neg:
                assert cell["fpr"] == round(cell["fp"] / neg, 6)
            if (
                10 * cell["tp"] < 7 * pos
                or (neg and 100 * cell["fp"] >= cell["scored_negatives"])
                or cell["abstained"] * 10 > pos + neg
            ):
                failures.append(group)
        assert result["failed"] == failures
        assert result["meets_target"] == (not failures)
        for field in ("positives", "negatives"):
            assert (
                sum(
                    result["sets"][g][field]
                    for g in report["required"]
                    if result["sets"][g] is not None
                )
                == result["sets"]["all"][field]
            )
            for pair in (result["jpeg"]["all"], result["browser"]):
                assert pair["original"][field] == pair["transformed"][field] > 0
