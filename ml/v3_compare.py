"""Frozen v2 scores on v3 evaluation inputs. Existing v2 caches save CPU time."""

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine.detectors import predict, weights  # noqa: E402
from tracengine.vision import embedding  # noqa: E402
from v3_extract import batches, decode, fingerprint, image_features, manifest  # noqa: E402


def baseline(folder, cache, old):
    cv2.setNumThreads(1)
    params = weights("image", "v2")
    result = {}
    for name in ["j0", "j1", "2"] + [f"s{i}" for i in range(9)] + ["coco", "wukong", "coco2"]:
        print(name, flush=True)
        f = name + ".parquet"
        oldfile = old / (f + ".npz")
        if oldfile.exists():
            with np.load(oldfile, allow_pickle=False) as data:
                for k, x, j in zip(data["key"], data["x"], data["jpeg"], strict=True):
                    if not j:
                        result.setdefault(str(k), predict(params, x)[0])
        else:
            with (folder / f).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != manifest()[f]["sha256"]:
                    raise ValueError(name)
            for group in batches(folder / f, 700 if name == "wukong" else 10000):
                for _, row in group:
                    rgb = decode(row["image"]["bytes"])
                    if rgb is None:
                        continue
                    v = image_features(rgb)
                    if v is None:
                        continue
                    key = fingerprint(rgb)
                    if key not in result:
                        result[key] = predict(params, np.concatenate([v, embedding(rgb)]))[0]
    np.savez(cache / "previous.npz", key=list(result), score=list(result.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--old", type=Path, default=Path("artifacts/v2"))
    args = parser.parse_args()
    baseline(args.folder, args.cache, args.old)
