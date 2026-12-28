"""Spot-check worker scores against offline features, with local request timing."""

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from fastapi.testclient import TestClient
from PIL import Image
from v2_features import sample

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine.detectors import predict, weights  # noqa: E402
from tracengine.main import app  # noqa: E402


def check(folder):
    times = []
    with TestClient(app, headers={"X-Tracengine": "1"}) as client:
        for shard in ["j0", "j1", "2", "s0", "s6", "coco"]:
            batch = next(pq.ParquetFile(folder / (shard + ".parquet")).iter_batches(batch_size=8))
            for row in batch.to_pylist():
                blob = row["image"]["bytes"]
                extracted = sample((blob, False))
                if extracted is None:
                    continue
                with Image.open(io.BytesIO(blob)) as im:
                    ext = im.format.lower()
                if ext not in ("jpeg", "png", "webp"):
                    continue
                start = time.perf_counter()
                res = client.post(
                    "/api/scans",
                    data={"kind": "image", "estimate": "1"},
                    files={"file": ("photo." + ext, blob)},
                )
                times.append(time.perf_counter() - start)
                res.raise_for_status()
                probe = res.json()["image_probe"]
                score, flag = predict(weights("image", "v2"), extracted[1])
                if (
                    probe["model"] != "image-v2"
                    or abs(probe["score"] - score) >= 1e-5
                    or probe["flag"] != flag
                ):
                    raise ValueError(f"Offline and API results differ on {shard}")
                print(f"{shard}: matched in {times[-1]:.3f} s")
                break
            else:
                raise ValueError(f"No eligible example in {shard}")
    print(f"Median local request time over {len(times)} scans: {np.median(times):.3f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
