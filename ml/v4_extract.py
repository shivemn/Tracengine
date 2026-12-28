"""Build local v4 caches. Include frozen v3 scores for matched comparisons."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from v3_extract import batches, decode, encode, fingerprint, image_features, label, prepare

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine.detectors import weights  # noqa: E402
from tracengine.forensics import texture  # noqa: E402
from tracengine.v3_model import restore  # noqa: E402

OLD = ["j0", "j1", "2"] + [f"s{i}" for i in range(9)] + ["coco", "wukong", "coco2"]
NEW = ["nano", "oi", "flickr", "flickrb"]
DEV = [f"j{i}" for i in range(2, 11)] + [
    "0",
    "1",
    "3",
    "flux",
    "sdxl",
    "div",
    "imagen",
    "imagen1",
    "imagen2",
    "imagen3",
    "imagen4",
    "gpt",
]
TEST = OLD + NEW


def jpeg(rgb, edge, q):
    h, w = rgb.shape[:2]
    if max(h, w) > edge:
        scale = edge / max(h, w)
        rgb = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    jpg = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1]
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR_RGB)


def process(item):
    blob, mode = item
    rgb = decode(blob)
    if rgb is None or image_features(rgb) is None:
        return None
    key = fingerprint(rgb)
    seed = int(hashlib.sha256(key.encode()).hexdigest()[-8:], 16)
    views = [rgb]
    if mode == "dev" and seed % 3 == 0:
        edge, q = [(1800, 85), (640, 75), (480, 65)][seed // 3 % 3]
        views.append(jpeg(rgb, edge, q))
    if mode == "stress" and seed % 5 == 0:
        views.append(jpeg(jpeg(rgb, 800, 85), 480, 72))
    return key, [
        (prepare(view), texture(view))
        for i, view in enumerate(views)
        if not i or image_features(view) is not None
    ]


def rows(name, row):
    if name.startswith("imagen"):
        group = hashlib.sha256(row["prompt"].strip().lower().encode()).hexdigest()
        for side in ("1", "2"):
            yield row["image" + side]["bytes"], 1, row["model" + side], group
        return
    if name in ("flickr", "flickrb", "oi", "div", "flux", "sdxl", "nano"):
        y, source = int(name in ("flux", "sdxl", "nano")), name
    else:
        y, source = label(name, row)
    yield row["hr" if name == "div" else "image"]["bytes"], y, source, ""


def verify(path, spec):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"Digest mismatch: {path.name}")


def inputs(folder, name, specs):
    if name == "gpt":
        for path in sorted(k for k in specs if k.endswith(".png")):
            verify(folder / path, specs[path])
            yield (folder / path).read_bytes(), 1, "gpt", ""
        return
    path = folder / (name + ".parquet")
    verify(path, specs[path.name])
    cap = {"wukong": 700, "flux": 1200, "sdxl": 1200, "0": 1550, "1": 1550, "3": 1200}.get(
        name, 520 if name.startswith("j") and name in DEV else 10000
    )
    seen = set()
    for batch in batches(path, cap):
        for _, row in batch:
            for entry in rows(name, row):
                if name.startswith("imagen"):
                    digest = hashlib.sha256(entry[0]).digest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                yield entry


def chunks(stream):
    buf = []
    for item in stream:
        buf.append(item)
        if len(buf) == 48:
            yield buf
            buf = []
    if buf:
        yield buf


@torch.no_grad()
def extract(folder, dest, name, specs, pool, model):
    out = dest / (name + ".npz")
    if out.exists():
        return
    print("Start", name, flush=True)
    total = 0
    items = []
    mode = (
        "dev"
        if name in DEV
        else "stress"
        if name in ("nano", "wukong", "oi", "coco2") or name.startswith("s")
        else "test"
    )
    for batch in chunks(inputs(folder, name, specs)):
        total += len(batch)
        features = pool.map(process, ((row[0], mode) for row in batch), chunksize=2)
        valid = []
        for (_, y, src, group), res in zip(batch, features, strict=True):
            if res is None:
                continue
            key, views = res
            for i, (pair, local) in enumerate(views):
                valid.append((key, y, src, group or key, i, pair, local))
        if valid:
            vectors = encode([v[5] for v in valid])
            logits = model(torch.from_numpy(vectors)).numpy()
            for row, vec, logit in zip(valid, vectors, logits, strict=True):
                items.append((*row[:5], np.concatenate([vec[-816:], row[6], [logit]])))
    if not items:
        raise ValueError(f"No eligible samples in {name}")
    key, y, src, group, view, x = zip(*items, strict=True)
    tmp = out.with_suffix(".part.npz")
    np.savez(tmp, key=key, y=y, source=src, group=group, view=view, x=x, total=total)
    tmp.replace(out)
    print("Saved", name, len(items), total, flush=True)


def manifest():
    specs = {}
    for fname in ["corpus", "challenge", "genimage", "v4_sources"]:
        specs.update(json.loads(Path(__file__).with_name(fname + ".json").read_text()))
    return {k: v for k, v in specs.items() if Path(k).stem in TEST + DEV or k.endswith(".png")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        model = restore(weights("image", "v3"))
        for name in TEST + DEV:
            extract(args.folder, args.dest, name, manifest(), pool, model)
