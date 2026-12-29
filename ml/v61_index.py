"""Reconstruct the parent detector's exact development fingerprints, without scoring."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np
from train_v2 import ROOT, Fingerprints, split
from v6_extract import CAM, DEV, decode, fingerprint, image_features, stream


def key(row):
    blob = row[0]
    im = decode(blob) if isinstance(blob, bytes) else blob
    if im is not None and image_features(im) is not None:
        return fingerprint(im)


def build(folder, cache, names):
    cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name in names:
            out = cache / (name + ".index.npz")
            if out.exists():
                continue
            keys = []
            for batch in batched(stream(folder, name), 4 if name in CAM + ["retouch"] else 48):
                keys.extend(k for k in pool.map(key, batch, chunksize=2) if k)
            np.savez(out, key=keys)
            print("Indexed", name, len(keys), flush=True)


def parent(cache):
    record = json.loads((ROOT / "ml/v6_fit.json").read_text())
    seen = Fingerprints()
    retained = {}
    for name in DEV:
        with np.load(cache / (name + ".index.npz")) as z:
            keys = [str(k) for k in z["key"] if seen.accept(str(k))]
        if len(keys) != record["coverage"][name]["retained"]:
            raise ValueError("Parent membership changed in " + name)
        retained.update({k: split(k) for k in keys})
    return seen, retained


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--shards", nargs="+", choices=DEV, default=DEV)
    args = parser.parse_args()
    build(args.folder, args.cache, args.shards)
