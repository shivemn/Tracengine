"""Pinned inputs, paired sharing transforms and frozen feature cache for v6."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from v3_extract import batches, decode, fingerprint, image_features, label
from v4_extract import jpeg, verify
from v5_extra import camera, dresden, extra
from v5_extract import augment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine import dino  # noqa: E402
from tracengine.patches import multiscale  # noqa: E402

BASE = [f"j{i}" for i in range(2, 11)] + ["0", "1", "3"]
CAM = [f"cam{i}" for i in range(12, 18)]
DEV = BASE + ["flux6", "sdxl6", "real6", "retouch"] + CAM
LEGACY = ["j0", "j1", "2"] + [f"s{i}" for i in range(9)] + ["coco"]
CAM_TEST = [f"cam{i}" for i in range(18, 22)]
HOLD = CAM_TEST + ["phone", "nano6", "open6", "rv6", "editcheck", "mobius", "afhq"]
TEST = LEGACY + HOLD


def manifest():
    specs = {}
    for name in ["corpus", "challenge", "genimage", "v6_sources"]:
        specs.update(json.loads(Path(__file__).with_name(name + ".json").read_text()))
    files = json.loads(Path(__file__).with_name("v5_devices.json").read_text())
    for shard in DEV + TEST:
        if shard == "phone":
            continue
        name = shard + (".mds" if shard in CAM + CAM_TEST else ".parquet")
        files[name] = specs[name]
    return files


def stream(folder, name):
    if name == "phone":
        for rgb, src in extra(folder, name):
            yield rgb, 0, src
        return
    path = folder / (name + (".mds" if name in CAM + CAM_TEST else ".parquet"))
    verify(path, manifest()[path.name])
    if name in CAM + CAM_TEST:
        for rgb, _ in dresden(path):
            yield rgb, 0, "dresden" if name in CAM else "dresden_test"
    elif name in ("retouch", "editcheck"):
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=1, columns=["augmented"], use_threads=False
        ):
            yield camera(batch.to_pylist()[0]["augmented"]["bytes"]), 0, name
    else:
        limit = {
            "0": 1500,
            "1": 1500,
            "3": 1000,
            "flux6": 900,
            "sdxl6": 900,
            "real6": 1500,
            "rv6": 600,
            "mobius": 650,
            "afhq": 900,
        }.get(name, 580 if name in BASE else 10000)
        for batch in batches(path, limit):
            for _, row in batch:
                y, src = (
                    label(name, row)
                    if name in BASE + LEGACY
                    else (int(name in ("flux6", "sdxl6", "nano6", "rv6", "mobius")), name)
                )
                yield row["image"]["bytes"], int(y), src


def views(rgb, key, dev):
    seed = int(hashlib.sha256(key.encode()).hexdigest()[-8:], 16)
    yield "original", rgb
    if dev:
        # Every development image gets one paired JPEG view. Keep the pair together.
        q = (65, 75, 85, 92)[seed % 4]
        if seed % 3 == 0:
            yield "shared", jpeg(jpeg(rgb, 960, 90), 512, q)
        elif seed % 3 == 1:
            yield "shared", jpeg(rgb, 720, q)
        else:
            yield "shared", jpeg(rgb, 1800, q)
        if seed % 5 == 0:
            kind = ("crop", "resize", "feed")[(seed // 5) % 3]
            yield kind, jpeg(augment(rgb, kind), 800, 82)
    elif seed % 5 == 0:
        yield "shared", augment(rgb, "jpeg")


def prep(job):
    cv2.setNumThreads(1)
    blob, y, src, dev = job
    im = decode(blob) if isinstance(blob, bytes) else blob
    if im is None or image_features(im) is None:
        return []
    key = fingerprint(im)
    return [
        (key, y, src, kind, dino.prepare(view), multiscale(view))
        for kind, view in views(im, key, dev)
        if kind == "original" or image_features(view) is not None
    ]


@torch.no_grad()
def features(pairs):
    x = dino.encode(pairs)
    w = dino.backbone()
    cls = torch.nn.functional.layer_norm(
        torch.from_numpy(x[:, :384]), (384,), w["layernorm.weight"], w["layernorm.bias"], 1e-6
    )
    return np.column_stack([cls.numpy(), x[:, 1920:]])


def extract(folder, dest, name, pool):
    path = dest / (name + ".npz")
    if path.exists():
        return
    print("Start", name, flush=True)
    result = []
    total = 0
    for batch in batched(
        stream(folder, name),
        6 if name in CAM + CAM_TEST + ["phone", "retouch", "editcheck"] else 48,
    ):
        total += len(batch)
        items = [
            v
            for vs in pool.map(prep, ((*row, name in DEV) for row in batch), chunksize=2)
            for v in vs
        ]
        if not items:
            continue
        vec = features([v[4] for v in items])
        for (key, y, src, kind, _, patch), x in zip(items, vec, strict=True):
            result.append((key, y, src, kind, np.concatenate([x, patch]).astype(np.float16)))
    key, y, src, kind, x = zip(*result, strict=True)
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, key=key, y=y, src=src, kind=kind, x=x, total=total)
    tmp.replace(path)
    print("Done", name, total, len(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--shards", nargs="+", choices=DEV + TEST, default=DEV + TEST)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in args.shards:
            extract(args.folder, args.dest, name, pool)
