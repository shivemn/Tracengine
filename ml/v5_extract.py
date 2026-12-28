"""Deterministic SigLIP features and native spatial subbands for v5."""

import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from v4_extract import (
    DEV,
    TEST,
    chunks,
    decode,
    fingerprint,
    image_features,
    inputs,
    jpeg,
    manifest,
)
from v5_encoder import encode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine.signal5 import prepare  # noqa: E402


def augment(rgb, kind):
    if kind == "jpeg":
        return jpeg(jpeg(rgb, 800, 85), 480, 72)
    h, w = rgb.shape[:2]
    if kind == "crop":
        return cv2.resize(
            rgb[h // 8 : h - h // 8, w // 8 : w - w // 8], (w, h), interpolation=cv2.INTER_LINEAR
        )
    if kind == "resize":
        scale = min(0.8, 540 / max(h, w))
        return cv2.resize(
            rgb,
            (max(192, round(w * scale)), max(192, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    if kind == "feed":
        scale = max(416 / w, 384 / h)
        im = cv2.resize(rgb, (round(w * scale), round(h * scale)))
        top, left = (im.shape[0] - 384) // 2, (im.shape[1] - 416) // 2
        bg = np.full((464, 416, 3), 248, np.uint8)
        bg[40:424] = im[top : top + 384, left : left + 416]
        cv2.putText(bg, "Photos", (14, 26), 0, 0.55, (38, 42, 46), 1, cv2.LINE_AA)
        cv2.putText(bg, "Share", (14, 449), 0, 0.45, (70, 70, 80), 1, cv2.LINE_AA)
        return bg
    raise ValueError(kind)


def sample(job):
    name, blob = job
    rgb = decode(blob)
    if rgb is None or image_features(rgb) is None:
        return None
    key = fingerprint(rgb)
    seed = int(hashlib.sha256(key.encode()).hexdigest()[-8:], 16)
    if name in ("flickr", "flickrb") and seed % 3:
        return None
    views = [("original", prepare(rgb))]
    extras = []
    if name in DEV and seed % 3 == 0:
        extras = [("jpeg", "crop", "resize", "feed")[seed // 3 % 4]]
    elif name in ("nano", "oi", "wukong", "coco2") or name.startswith("s"):
        if seed % 5 == 0:
            extras = ["jpeg"]
            if name in ("nano", "oi"):
                extras += ["crop", "resize"]
    for kind in extras:
        copy = augment(rgb, kind)
        if image_features(copy) is not None:
            views.append((kind, prepare(copy)))
    return key, views


def store(dest, name, stream, pool):
    out = dest / (name + ".npz")
    if out.exists():
        return
    print("Start", name, flush=True)
    items = []
    for batch in chunks(stream):
        views = []
        for res in pool.map(sample, ((name, row[0]) for row in batch), chunksize=2):
            if res is not None:
                key, images = res
                views.extend((key, kind, im, grid) for kind, (im, grid) in images)
        if views:
            vec = encode([v[2] for v in views]).astype(np.float16)
            items.extend(
                (k, kind, grid, x) for (k, kind, _, grid), x in zip(views, vec, strict=True)
            )
    save(out, items)


def save(out, items):
    key, kind, grid, vec = zip(*items, strict=True)
    tmp = out.with_suffix(".part.npz")
    np.savez(tmp, key=key, kind=kind, grid=grid, vec=vec)
    tmp.replace(out)
    print("Saved", out.stem, len(items), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--shards", nargs="+", default=DEV + TEST, choices=DEV + TEST)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    specs = manifest()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name in args.shards:
            store(args.dest, name, inputs(args.folder, name, specs), pool)
