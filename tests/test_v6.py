"""Checks for selective v6 inference and the frozen benchmark contract."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from tracengine import dino, images, main, v6_model
from tracengine.detectors import weights
from tracengine.patches import multiscale, regions

ROOT = Path(__file__).resolve().parents[1]


def photo():
    return np.random.default_rng(681).integers(0, 256, (375, 522, 3), dtype=np.uint8)


def send(**args):
    data = {"kind": "image", "estimate": "1", "detector": "v6", **args}
    f = io.BytesIO()
    Image.fromarray(photo()).save(f, format="PNG")
    with TestClient(main.app, headers={"X-Tracengine": "1"}) as client:
        return client.post("/api/scans", files={"file": ("photo.png", f.getvalue())}, data=data)


def test_v6_config_and_consent(monkeypatch):
    monkeypatch.setattr(main, "V6", False)
    monkeypatch.setattr(main, "V5", True)
    assert send().status_code == 422
    monkeypatch.setattr(main, "V6", True)
    assert send(estimate="0").status_code == 422
    assert send(kind="document").status_code == 422


def test_patch_geometry_and_off_center_sensitivity():
    x = photo()
    center, tiles, half = regions(x)
    assert [a.shape[:2] for a in (center, tiles, half)] == [(256, 256), (512, 128), (176, 176)]
    edited = x.copy()
    edited[45:115, 70:110] = 127
    assert np.array_equal(center, regions(edited)[0])
    assert not np.array_equal(tiles, regions(edited)[1])
    assert not np.array_equal(multiscale(x), multiscale(edited))
    for arr in [x, np.zeros((192, 192, 3), dtype=np.uint8), x[:192, :501]]:
        vector = multiscale(arr)
        assert vector.shape == (1632,) and np.isfinite(vector).all()


def test_v6_uncertain_and_invalid():
    prob, skip = v6_model.decide(np.array([-3.0, 0.0, 3.0]), dict(threshold=0.5, margin=0.08))
    assert skip.tolist() == [False, True, False]
    assert ((prob >= 0.5) & ~skip).tolist() == [False, False, True]
    with pytest.raises(ValueError):
        v6_model.decide(np.array([np.inf]), dict(threshold=0.5, margin=0.08))


def test_v6_report_states(monkeypatch):
    monkeypatch.setattr(v6_model, "score", lambda _: None)
    report = {"findings": [], "limits": []}
    images.assess_image(photo(), report, "v6")
    probe = report["image_probe"]
    assert probe["status"] == "abstained" and probe["score"] is probe["flag"] is None
    assert "image-v6 abstained" in str(report) and "image-v5" not in str(report)

    def missing(_):
        raise OSError("missing")

    monkeypatch.setattr(v6_model, "score", missing)
    report = {"findings": [], "limits": []}
    images.assess_image(photo(), report, "v6")
    assert "v6 unavailable" in str(report) and "image_probe" not in report


def test_v6_batch_and_integrity():
    params = weights("image", "v6")
    state = v6_model.unpack(params)
    x = np.random.default_rng(60).standard_normal((8, v6_model.DIM)).astype(np.float16)
    np.testing.assert_allclose(
        v6_model.parts(x, state), [v6_model.parts(r, state) for r in x], atol=2e-5
    )
    for k, v in [
        ("version", "image-v3"),
        ("threshold", 1.0),
        ("margin", np.nan),
        ("head", "AAAA"),
        ("encoder", "bad"),
    ]:
        with pytest.raises(ValueError):
            v6_model.unpack({**params, k: v})


@pytest.mark.skipif(not dino.FILE.is_file(), reason="Needs optional DINOv2-S")
def test_v6_only_worker(monkeypatch):
    for toggle in ("V3", "V4", "V5", "MODEL"):
        monkeypatch.setattr(main, toggle, False)
    monkeypatch.setattr(main, "V6", True)
    response = send()
    assert response.status_code == 200
    r = response.json()["image_probe"]
    assert r["model"] == "image-v6"
    if r["status"] == "scored":
        assert 0 <= r["score"] <= 1 and r["flag"] == (r["score"] >= r["threshold"])
    else:
        assert r["status"] == "abstained" and r["flag"] is r["score"] is None


def test_v6_release_decision():
    fit = json.loads((ROOT / "ml/v6_fit.json").read_text())
    result = json.loads((ROOT / "ml/image_v6_benchmark.json").read_text())
    raw = (ROOT / "services/api/tracengine/image_v6.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == fit["sha256"] == result["sha256"]
    assert fit["fit"]["threshold"] == weights("image", "v6")["threshold"]
    c = fit["fit"]["calibration"]
    assert c["errors_any_view"] <= c["budget"] <= 0.008 * c["controls"]
    train = fit["splits"]["train"]["views"]
    assert train["shared"] > 0.9 * train["original"]
    assert set(train) == {"original", "shared", "feed", "crop", "resize"}
    for domain in ("dresden", "retouch", "real6"):
        hard = fit["fit"]["hard_negatives"][domain]
        assert 0 < hard["hard"] < hard["controls"]
    assert not set(fit["coverage"]) & set(result["coverage"])
    assert set(result["required"]) == {
        "julienlucas",
        "rawal",
        "synthbuster",
        "coco",
        "nano_open",
        "realvis",
        "fivek",
        "mobius_afhq",
        "phone",
        "dresden",
    }
    failed = []
    for k in result["required"]:
        r = result["sets"][k]
        pos, neg = r["positives"], r["negatives"]
        assert r["scored_positives"] + r["scored_negatives"] + r["abstained"] == pos + neg > 0
        if pos:
            assert r["recall"] == round(r["tp"] / pos, 6)
        if neg:
            assert r["fpr"] == round(r["fp"] / neg, 6)
        if (
            r["tp"] * 10 < 7 * pos
            or (neg and r["fp"] * 100 >= r["scored_negatives"])
            or r["abstained"] * 10 > pos + neg
        ):
            failed.append(k)
        pair = result["paired"][k]
        for n in ("positives", "negatives"):
            assert pair["original"][n] == pair["jpeg"][n]
    assert result["failed"] == failed and result["meets_target"] == (not failed)
    assert (
        sum(result["sets"][k]["positives"] for k in result["required"])
        == result["sets"]["all"]["positives"]
    )
    assert (
        sum(result["sets"][k]["negatives"] for k in result["required"])
        == result["sets"]["all"]["negatives"]
    )
    for k in ("matched", "julienlucas", "rawal", "synthbuster"):
        pair = result["paired"][k]
        for n in ("positives", "negatives"):
            assert pair["v5_original"][n] == pair["v5_jpeg"][n] == pair["jpeg"][n] > 0
