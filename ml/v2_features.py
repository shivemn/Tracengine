"""Stream deterministic subsets to local caches. Never store raw image bytes in the cache."""

import argparse
import hashlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine.detectors import image_features  # noqa: E402
from tracengine.vision import embedding  # noqa: E402


def feature(rgb):
    v = image_features(rgb)
    if v is None:
        return None
    return np.concatenate((v, embedding(rgb)))


def sample(args):
    data, jpeg = args
    cv2.setNumThreads(1)
    with Image.open(io.BytesIO(data)) as im:
        if (
            im.width * im.height > 24_000_000
            or max(im.size) > 16000
            or getattr(im, "n_frames", 1) != 1
        ):
            return None
        im = ImageOps.exif_transpose(im)
        im.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        rgba = im.convert("RGBA")
        white = Image.new("RGB", rgba.size, "white")
        white.paste(rgba, mask=rgba.getchannel("A"))
        rgb = np.asarray(white)
    orig = feature(rgb)
    if orig is None:
        return None
    thumb = cv2.resize(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (16, 16), interpolation=cv2.INTER_AREA
    )
    key = np.packbits(thumb > thumb.mean()).tobytes().hex()
    alt = None
    if jpeg:
        ok, encoded = cv2.imencode(
            ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 72]
        )
        if ok:
            alt = feature(cv2.imdecode(encoded, cv2.IMREAD_COLOR_RGB))
    return key, orig, alt


def extract(folder, dest, name, spec, pool):
    path = folder / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(name)
    out = dest / (name + ".npz")
    if out.exists():
        return
    parquet = pq.ParquetFile(path)
    coco = name == "coco.parquet"
    challenge = name.startswith("s")
    j = name.startswith("j")
    test = coco or challenge or name in {"j0.parquet", "j1.parquet", "2.parquet"}
    label = "label" if j or challenge else "binary_label"
    count = parquet.metadata.num_rows
    # Limit feature extraction CPU. Selection by seeded index, before reading labels.
    n = count if test else min(count, 610 if j else 1850)
    rng = np.random.default_rng(106)
    selected = set(rng.choice(count, n, replace=False))
    start = 0
    records = []
    print("Processing", name, n, flush=True)
    for batch in parquet.iter_batches(batch_size=64):
        rows = [(i, row) for i, row in enumerate(batch.to_pylist(), start) if i in selected]
        start += len(batch)
        inputs = [
            (row["image"]["bytes"], (test and j) or (not test and i % 4 == 0)) for i, row in rows
        ]
        for (i, row), result in zip(rows, pool.map(sample, inputs, chunksize=2), strict=True):
            if result is None:
                continue
            key, vec, alt = result
            y = 0 if coco else row[label] if challenge else 1 - row[label]
            source = str(row["source"]) if challenge else ""
            records.append((key, y, vec, False, source))
            if alt is not None:
                records.append((key, y, alt, True, source))
    key, y, v, jpeg, source = zip(*records, strict=True)
    tmp = out.with_suffix(".part.npz")
    np.savez(tmp, key=key, y=y, x=v, jpeg=jpeg, total=n, source=source)
    tmp.replace(out)
    print("Saved", name, len(records), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    checks = json.loads(Path(__file__).with_name("corpus.json").read_text())
    checks.update(json.loads(Path(__file__).with_name("challenge.json").read_text()))
    with ProcessPoolExecutor(max_workers=6) as pool:
        for name, spec in checks.items():
            extract(args.folder, args.dest, name, spec, pool)


if __name__ == "__main__":
    main()
