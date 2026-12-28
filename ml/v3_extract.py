"""Deterministic image sampling and batched extraction for the v3 CPU experiment."""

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
from tracengine.dino import encode, prepare  # noqa: E402

GENERATORS = ("ADM", "MidJourney", "VQDM", "glide", "wukong")


def decode(data):
    try:
        return _decode(data)
    except (OSError, Image.DecompressionBombError):
        # A few upstream rows have unreadable image payloads. Count as ineligible.
        return None


def _decode(data):
    cv2.setNumThreads(1)
    with Image.open(io.BytesIO(data)) as im:
        if (
            im.width * im.height > 24000000
            or max(im.size) > 16000
            or getattr(im, "n_frames", 1) != 1
        ):
            return None
        im = ImageOps.exif_transpose(im)
        im.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        if im.mode == "RGB":
            rgb = np.asarray(im)
        else:
            rgba = im.convert("RGBA")
            white = Image.new("RGB", rgba.size, "white")
            white.paste(rgba, mask=rgba.getchannel("A"))
            rgb = np.asarray(white)
    return rgb


def fingerprint(rgb):
    thumb = cv2.resize(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (16, 16), interpolation=cv2.INTER_AREA
    )
    return np.packbits(thumb > thumb.mean()).tobytes().hex()


def process(data):
    rgb = decode(data)
    if rgb is None or image_features(rgb) is None:
        return None
    return fingerprint(rgb), prepare(rgb)


def manifest():
    specs = {}
    for file in ["corpus", "challenge", "genimage"]:
        specs.update(json.loads(Path(__file__).with_name(file + ".json").read_text()))
    return specs


def batches(path, cap):
    pqfile = pq.ParquetFile(path)
    n = pqfile.metadata.num_rows
    keep = set(np.random.default_rng(2026).choice(n, min(n, cap), replace=False))
    index = 0
    for batch in pqfile.iter_batches(batch_size=48):
        rows = [(i, item) for i, item in enumerate(batch.to_pylist(), index) if i in keep]
        index += len(batch)
        if rows:
            yield rows


def label(name, row):
    if name in GENERATORS:
        return 1, name
    if name.startswith("coco"):
        return 0, name
    if name.startswith("s"):
        return row["label"], row["source"]
    if name.startswith("j"):
        return 1 - row["label"], "julienlucas"
    return 1 - row["binary_label"], "rawal"


def extract(folder, dest, pool, file, spec):
    name = Path(file).stem
    out = dest / (name + ".npz")
    if out.exists():
        return
    path = folder / file
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(file)
    print("Processing", name, flush=True)
    cap = 700 if name in GENERATORS else 10000
    samples = []
    total = 0
    for rows in batches(path, cap):
        total += len(rows)
        features = pool.map(process, [row["image"]["bytes"] for i, row in rows], chunksize=2)
        selected = [
            (i, row, res) for (i, row), res in zip(rows, features, strict=True) if res is not None
        ]
        if selected:
            vectors = encode([res[1] for i, row, res in selected])
            for (i, row, (key, _)), vector in zip(selected, vectors, strict=True):
                y, s = label(name, row)
                samples.append((i, key, y, s, vector))
    index, key, y, source, x = zip(*samples, strict=True)
    tmp = out.with_suffix(".part.npz")
    np.savez(tmp, index=index, key=key, y=y, source=source, x=x, total=total)
    tmp.replace(out)
    print("Saved", name, len(samples), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for file, spec in manifest().items():
            extract(args.folder, args.dest, pool, file, spec)
