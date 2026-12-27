"""Verified, labeled offline feature extraction. No training images enter the repository."""

import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from tracengine.detectors import image_features


def extract(data):
    cv2.setNumThreads(1)
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > 24_000_000:
            return None
        im = ImageOps.exif_transpose(im)
        im.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        rgba = im.convert("RGBA")
        white = Image.new("RGB", rgba.size, "white")
        white.paste(rgba, mask=rgba.getchannel("A"))
        rgb = np.asarray(white)
    vector = image_features(rgb)
    if vector is None:
        return None
    thumb = cv2.resize(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (16, 16), interpolation=cv2.INTER_AREA
    )
    key = np.packbits(thumb > thumb.mean()).tobytes().hex()
    # Apply the same additional JPEG degradation to both classes.
    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 72]
    )
    if not ok:
        return None
    second = image_features(cv2.imdecode(encoded, cv2.IMREAD_COLOR_RGB))
    return key, vector, second


def image_rows(folder, counts=None, holdout=False):
    if counts is None:
        counts = {}
    checks = json.loads(Path(__file__).with_name("corpus.json").read_text())
    seen = set()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for filename, source in checks.items():
            if (filename == "2.parquet") != holdout:
                continue
            file = folder / filename
            with file.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != source["sha256"]:
                    raise ValueError("Unexpected file digest")
            print("Extracting", filename, flush=True)
            external = not filename.startswith("j")
            test = filename in ("j0.parquet", "j1.parquet")
            stage_counts = counts.setdefault(
                "holdout"
                if holdout
                else "external"
                if external
                else "test"
                if test
                else "development",
                {},
            )
            label = "binary_label" if external else "label"
            for batch in pq.ParquetFile(file).iter_batches(batch_size=64):
                rows = batch.to_pylist()
                vectors = pool.map(extract, (t["image"]["bytes"] for t in rows), chunksize=4)
                for row, result in zip(rows, vectors, strict=True):
                    y = 1 - row[label]
                    info = stage_counts.setdefault(
                        "ai" if y else "real", {"total": 0, "ineligible": 0, "duplicate": 0}
                    )
                    info["total"] += 1
                    if result is None:
                        info["ineligible"] += 1
                        continue
                    key, original, jpeg = result
                    if key in seen:
                        info["duplicate"] += 1
                        continue
                    seen.add(key)
                    if external:
                        yield ("holdout" if holdout else "external"), y, original, "external"
                    elif test:
                        yield "test", y, original, "original"
                        if jpeg is not None:
                            yield "jpeg", y, jpeg, "jpeg"
                    else:
                        stage = (
                            "tune"
                            if int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) % 5 == 0
                            else "train"
                        )
                        yield stage, y, original, "original"
                        if jpeg is not None and stage == "train":
                            yield stage, y, jpeg, "jpeg"
