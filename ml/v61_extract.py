"""Additional training, camera and generator inputs for the v6.1 experiment."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from filelock import FileLock
from PIL import Image
from v5_extra import render
from v6_extract import (
    BASE,
    LEGACY,
    augment,
    batches,
    camera,
    decode,
    dino,
    dresden,
    features,
    fingerprint,
    image_features,
    jpeg,
    multiscale,
    stream,
    verify,
)

REUSE = ["j2", "j4", "j6", "j8", "j10", "0", "1"]
EXTRA = ["tiny0", "tiny1", "sd", "oi"]
CAM = [f"d{i}" for i in range(22, 33)]
EDITS = [f"edit{i}" for i in range(4)]
DEV = REUSE + EXTRA
NEW = ["wild", "sd15", "nano", "oie", "flux", "flux_coco"] + CAM + EDITS + ["phones"]
GEN = ("real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong")


def sources():
    return json.loads(Path(__file__).with_name("v61_sources.json").read_text())


def phones():
    return json.loads(Path(__file__).with_name("v61_phones.json").read_text())


def manifest():
    from v6_extract import DEV as parent_dev
    from v6_extract import manifest as parent_manifest

    files = {k: v for k, v in parent_manifest().items() if Path(k).stem in parent_dev + LEGACY}
    return files | sources() | phones()


def rows(folder, name):
    if name == "phones":
        for file, spec in sorted(phones().items()):
            verify(folder / file, spec)
            yield camera((folder / file).read_bytes()), 0, file.split("_")[1].split(".")[0]
        return
    if name in BASE + LEGACY:
        for i, item in enumerate(stream(folder, name)):
            if name in REUSE and i >= (470 if name.isnumeric() else 330):
                break
            yield item
        return
    path = folder / (name + (".mds" if name in CAM else ".parquet"))
    verify(path, sources()[path.name])
    if name in CAM:
        for rgb, device in dresden(path):
            yield rgb, 0, device
    elif name in EDITS:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=1, columns=["augmented"], use_threads=False
        ):
            yield camera(batch.to_pylist()[0]["augmented"]["bytes"]), 0, "fivek"
    else:
        cap = {
            "sd": 800,
            "oi": 1500,
            "wild": 1400,
            "sd15": 1400,
            "flux": 600,
            "flux_coco": 600,
            "oie": 2500,
        }.get(name, 1400)
        for batch in batches(path, cap):
            for _, row in batch:
                if name.startswith("tiny"):
                    y, src = row["label"], GEN[row["generator"]]
                elif name == "wild":
                    y, src = row["label"], row["source"]
                elif name == "sd15":
                    y, src = int(not row["is_real"]), "sd15"
                else:
                    y, src = int(name in ("sd", "nano", "flux", "flux_coco")), name
                yield row["image"]["bytes"], int(y), src


def pixels(blob):
    return decode(blob) if isinstance(blob, bytes) else blob


def share(im, seed):
    # Simulate different upload paths. None uses the evaluation quality pair.
    q = (62, 69, 78, 84)[(seed // 5) % 4]
    if seed % 5 == 0:
        return jpeg(augment(im, "feed"), 640, q)
    if seed % 5 == 1:
        im = augment(im, "crop")
    x = jpeg(im, (640, 768, 1024)[seed % 3], (86, 90, 96)[seed % 3])
    if seed % 5 == 2:
        x = jpeg(x, 570, 76)
    return jpeg(x, (384, 512, 600)[(seed // 11) % 3], q)


def prepare(job):
    item, dev, override = job
    blob, y, src = item
    im = pixels(blob)
    if im is None or image_features(im) is None:
        return []
    key = override or fingerprint(im)
    views = [("screen" if override else "original", im)]
    if not override:
        seed = int(hashlib.sha256(key.encode()).hexdigest()[-8:], 16)
        if dev:
            views.append(("shared", share(im, seed)))
        elif seed % 5 == 0:
            views.append(("shared", augment(im, "jpeg")))
    return [
        (key, y, src, k, dino.prepare(v), multiscale(v), v.shape[:2])
        for k, v in views
        if image_features(v) is not None
    ]


def screens(folder, name):
    # Browser captures use only local pixels. Bound Chromium's decoded cache.
    names = {
        "train_screen": EXTRA,
        "test_screen": ["j0", "2", "s1", "s4"],
        "control_screen": ["coco"],
    }[name]
    for source in names:
        selected = []
        for blob, y, src in rows(folder, source):
            rgb = pixels(blob)
            if rgb is not None and image_features(rgb) is not None:
                selected.append((blob, y, src, fingerprint(rgb)))
            if len(selected) == (100 if name == "control_screen" else 50):
                break
        for batch in batched(selected, 10):
            with tempfile.TemporaryDirectory() as temp:
                tmp = Path(temp)
                for i, (im, *_) in enumerate(batch):
                    Image.fromarray(pixels(im)).save(tmp / f"{i}.input.png", compress_level=1)
                for attempt in range(3):
                    try:
                        render(tmp)
                        break
                    except subprocess.CalledProcessError:
                        if attempt == 2:
                            raise
                        # Re-run exactly this batch with a fresh browser.
                        for stale in tmp.glob("*.screen.png"):
                            stale.unlink()
                for i, (_, label, src, k) in enumerate(batch):
                    yield (
                        (
                            cv2.imread(str(tmp / f"{i}.screen.png"), cv2.IMREAD_COLOR_RGB),
                            label,
                            src,
                        ),
                        False,
                        k,
                    )


def extract(folder, cache, name, pool):
    path = cache / (name + ".npz")
    if path.exists():
        return
    print("Start", name, flush=True)
    jobs = (
        screens(folder, name)
        if name.endswith("_screen")
        else ((row, name in DEV, None) for row in rows(folder, name))
    )
    total = 0
    result = []
    for batch in batched(jobs, 5 if name in CAM + EDITS + ["phones"] else 20):
        total += len(batch)
        items = [v for group in pool.map(prepare, batch, chunksize=2) for v in group]
        if not items:
            continue
        vec = features([r[4] for r in items])
        for (key, y, src, kind, _, tile, size), x in zip(items, vec, strict=True):
            result.append((key, y, src, kind, np.concatenate([x, tile]).astype(np.float16), size))
    if result:
        key, y, src, kind, x, size = zip(*result, strict=True)
    elif name in NEW and total:
        # Preserve a failed eligibility check in the benchmark denominator.
        from tracengine.v6_model import DIM

        key, y, src, kind = [], [], [], []
        x, size = np.empty((0, DIM), np.float16), np.empty((0, 2), int)
    else:
        raise ValueError("No eligible rows: " + name)
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, key=key, y=y, src=src, kind=kind, x=x, size=size, total=total)
    tmp.replace(path)
    print("Done", name, total, len(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("cache", type=Path)
    shards = DEV + LEGACY + NEW + ["train_screen", "test_screen", "control_screen"]
    parser.add_argument("--shards", nargs="+", choices=shards, default=shards)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in args.shards:
            with FileLock(args.cache / (name + ".lock")):
                extract(args.folder, args.cache, name, pool)
