import io

import numpy as np
import pytest
from PIL import Image, PngImagePlugin
from tracengine.core import Invalid
from tracengine.images import analyze, compare


def encode(img, tag=None):
    data = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    if tag:
        info.add_text("Software", tag)
        info.add_text("parameters", "do not disclose")
    Image.fromarray(img).save(data, format="PNG", pnginfo=info)
    return data.getvalue()


def fixture():
    return np.random.default_rng(120).integers(0, 256, (420, 600, 3), dtype="uint8")


def test_credentials_and_controlled_area():
    img = np.zeros((300, 300, 3), dtype="uint8")
    edited = img.copy()
    edited[:90, :90] = 255
    r = analyze("file.png", encode(edited, "Photoshop"), ("source.png", encode(img)))
    assert r["metrics"][2][1] == "Absent"
    assert 8.9 < r["comparison"]["percent"] < 9.3
    assert "Photoshop" in str(r["findings"])
    assert "do not disclose" not in str(r)
    assert len(r["previews"]) == 3


def test_uncertain_comparison():
    r = analyze("a.png", encode(fixture()), ("b.png", encode(255 - fixture())))
    assert "comparison" not in r
    assert "inconclusive" in r["title"]


def test_crop_with_bounded_overlap():
    img = fixture()
    v, _, _ = compare(img[30:380, 50:490], img)
    assert v["method"] == "Feature alignment"
    assert 59 < v["coverage"] < 63
    assert v["percent"] < 1


def test_identical_and_resave():
    img = fixture()
    assert compare(img, img)[0]["changed"] == 0
    from PIL import ImageFilter

    original = Image.fromarray(img).filter(ImageFilter.GaussianBlur(2))
    stream = io.BytesIO()
    original.save(stream, format="JPEG", quality=85)
    assert compare(np.array(original), np.array(Image.open(stream)))[0]["percent"] < 1


def test_type_guard():
    with pytest.raises(Invalid):
        analyze("renamed.jpg", encode(fixture()))


def test_model_abstains_on_flat_graphics_and_small_crops():
    from tracengine.model import classify

    img = np.zeros((440, 850, 3), dtype="uint8")
    img[:, 545:] = [173, 241, 211]
    assert "Skipped" in classify(img)
    assert "Skipped" in classify(img[:120])
