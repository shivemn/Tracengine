"""Compare Chromium captures and two JPEG passes for matched Wukong and COCO images."""

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine.detectors import predict, weights  # noqa: E402
from tracengine.vision import embedding  # noqa: E402
from v3_extract import (  # noqa: E402
    batches,
    decode,
    encode,
    fingerprint,
    image_features,
    manifest,
    prepare,
)


def social(rgb):
    for edge, quality in ((800, 85), (480, 72)):
        im = Image.fromarray(rgb)
        im.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        data = cv2.imencode(
            ".jpg", np.asarray(im)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality]
        )[1]
        rgb = cv2.imdecode(data, cv2.IMREAD_COLOR_RGB)
    return rgb


def score(images):
    old = weights("image", "v2")
    res = []
    for x in images:
        v = image_features(x)
        if v is None:
            return None
        res.append(predict(old, np.concatenate([v, embedding(x)]))[0])
    return res


def stress(folder, cache, path):
    cv2.setNumThreads(1)
    items = []
    for name in ("wukong.parquet", "coco2.parquet"):
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != manifest()[name]["sha256"]:
                raise ValueError(name)
        count = 0
        for batch in batches(folder / name, 700 if name.startswith("w") else 10000):
            for i, row in batch:
                rgb = decode(row["image"]["bytes"])
                if rgb is None or image_features(rgb) is None:
                    continue
                key = fingerprint(rgb)
                stem = path / f"{name}-{i}"
                Image.fromarray(rgb).save(str(stem) + ".input.png", compress_level=1)
                items.append((key, stem))
                count += 1
                if count == 150:
                    break
            if count == 150:
                break
        print(name, count, flush=True)
    subprocess.run(
        ["node", str(Path(__file__).resolve().parents[1] / "apps/web/capture.mjs"), str(path)],
        check=True,
    )
    data = []
    for key, stem in items:
        rgb = cv2.imread(str(stem) + ".input.png", cv2.IMREAD_COLOR_RGB)
        screen = cv2.imread(str(stem) + ".screen.png", cv2.IMREAD_COLOR_RGB)
        images = [rgb, screen, social(rgb)]
        baseline = score(images)
        if baseline is not None:
            data.append((key, baseline, [prepare(x) for x in images]))
    vectors = []
    for start in range(0, len(data), 12):
        vectors.append(encode([p for _, _, row in data[start : start + 12] for p in row]))
    np.savez(
        cache / "stress.npz",
        key=[x[0] for x in data],
        baseline=[x[1] for x in data],
        x=np.concatenate(vectors).reshape(len(data), 3, -1),
        total=len(items),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.cache) as tmp:
        stress(args.folder, args.cache, Path(tmp))
