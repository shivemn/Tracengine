"""Exclude matches to legacy development images, including rows outside v4's sample."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v3_extract import decode, fingerprint, manifest  # noqa: E402
from v4_extract import verify  # noqa: E402

LEGACY = [f"j{i}" for i in range(2, 11)] + ["0", "1", "3"]


def key(blob):
    rgb = decode(blob)
    return fingerprint(rgb) if rgb is not None else None


def index(folder, dest):
    dest.mkdir(exist_ok=True, parents=True)
    specs = manifest()
    keys = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for shard in LEGACY:
            path = folder / (shard + ".parquet")
            verify(path, specs[path.name])
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["image"]):
                blobs = [r["image"]["bytes"] for r in batch.to_pylist()]
                keys.extend(k for k in pool.map(key, blobs, chunksize=4) if k)
            print(shard, len(keys), flush=True)
    np.savez(dest / "legacy.npz", key=keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    opts = parser.parse_args()
    index(opts.folder, opts.dest)
