"""Exercise the shipped weights through the API and verify abstention and localization."""

import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from tracengine import images, source, vision
from tracengine.main import app
from tracengine.manipulation import inspect_copy_move


def texture():
    return np.random.default_rng(7).integers(0, 256, (400, 480, 3), dtype=np.uint8)


def encode(pixels, fmt="PNG"):
    b = io.BytesIO()
    Image.fromarray(pixels).save(b, fmt, quality=82)
    return b.getvalue()


def test_image_upload():
    client = TestClient(app, headers={"X-Tracengine": "1"})
    raw = encode(texture())
    assert "image_probe" not in images.analyze("a.png", raw)
    result = client.post(
        "/api/scans", data={"kind": "image", "estimate": "1"}, files={"file": ("a.png", raw)}
    )
    assert result.status_code == 200, result.text
    probe = result.json()["image_probe"]
    assert probe["model"] == ("image-v2" if vision.FILE.is_file() else "image-v1")
    assert 0 <= probe["score"] <= 1
    assert probe["flag"] == (probe["score"] >= probe["threshold"])


def test_small_flat_image():
    result = images.analyze("a.png", encode(np.zeros((260, 260, 3), dtype=np.uint8)), estimate=True)
    assert "image_probe" not in result
    assert result["copy_move"]["status"] == "insufficient detail"
    assert "Skipped" in str(result["findings"])


def test_translated_patch_after_compression():
    pixels = texture()
    assert inspect_copy_move(pixels)[0]["status"] == "no strong match"
    pixels[30:182, 260:412] = pixels[210:362, 40:192]
    result = images.analyze("changed.jpg", encode(pixels, "JPEG"))
    first, second = result["copy_move"]["regions"]
    assert (second[0] - first[0], second[1] - first[1]) == (220, -180)
    assert result["previews"][0][0] == "Repeated regions"


def test_style_is_optional_and_never_counts_as_provenance():
    snippet = b"\n".join(f"cost_{i} = {i} * 7".encode() for i in range(20))
    plain = source.analyze("app.py", snippet)
    assert "python_probe" not in plain
    result = source.analyze("app.py", snippet, estimate=True)
    assert result["python_probe"]["scored"] == 1
    assert 0 <= result["files"][0]["style"]["score"] <= 1
    assert result["attribution"] == plain["attribution"]
    assert result["attribution"]["ai"] == 0
    for name, data in [("app.py", b"pass"), ("app.py", b"bad syntax" * 70), ("app.js", snippet)]:
        assert source.analyze(name, data, estimate=True)["python_probe"]["scored"] == 0


def test_benchmarks_and_bundled_thresholds_stay_in_sync():
    import json
    from pathlib import Path

    from tracengine.detectors import weights

    for kind in ("image", "python"):
        path = Path(__file__).resolve().parents[1] / "ml" / f"{kind}_benchmark.json"
        benchmark = json.loads(path.read_text())
        assert weights(kind)["threshold"] == benchmark["threshold"]
        for split in (
            ("test", "jpeg", "external", "holdout") if kind == "image" else ("test", "normalized")
        ):
            stats = benchmark[split]
            assert round(stats["tp"] / stats["positives"], 4) == stats["recall"]
            assert round(stats["fp"] / stats["negatives"], 4) == stats["fpr"]


def test_v2_benchmark_matches_shipped_artifacts():
    import hashlib
    import json
    from pathlib import Path

    from tracengine.detectors import weights
    from tracengine.vision import DIGEST

    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "ml/image_v2_benchmark.json").read_text())
    model = weights("image", "v2")
    blob = (root / "services/api/tracengine/image_v2.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(blob).hexdigest() == report["model_sha256"]
    assert model["threshold"] == report["fit"]["threshold"]
    assert model["encoder_sha256"] == DIGEST
    assert len(model["coef"]) == len(model["center"]) == len(model["scale"]) == 1854
    assert report["splits"]["calibration"]["image-v2"]["fpr"] <= 0.0075
    for versions in report["splits"].values():
        for count in ("positives", "negatives"):
            assert versions["image-v1"][count] == versions["image-v2"][count]
        for stats in versions.values():
            if stats["positives"]:
                assert round(stats["tp"] / stats["positives"], 5) == stats["recall"]
            if stats["negatives"]:
                assert round(stats["fp"] / stats["negatives"], 5) == stats["fpr"]


def test_missing_and_corrupt_encoder(monkeypatch, tmp_path):

    fake = tmp_path / "model.safetensors"
    monkeypatch.setattr(vision, "FILE", fake)
    vision.encoder.cache_clear()
    pixels = encode(texture())
    old = images.analyze("test.png", pixels, estimate=True)
    assert old["image_probe"]["model"] == "image-v1"
    assert "older v1" in str(old["limits"])
    fake.write_bytes(b"bad weights")
    r = images.analyze("test.png", pixels, estimate=True)
    assert "image_probe" not in r
    assert "Unavailable" in str(r["findings"])
    assert "copy_move" in r


def test_model_install_rejects_mismatched_download(monkeypatch, tmp_path):
    import pytest

    path = tmp_path / "weights"
    monkeypatch.setattr(vision, "FILE", path)
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: io.BytesIO(b"wrong"))
    with pytest.raises(ValueError, match="Unexpected"):
        vision.install()
    assert not path.exists()
