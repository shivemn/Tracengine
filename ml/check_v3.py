"""Compare the Python training code with complete API scans on held-out inputs."""

import argparse
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from fastapi.testclient import TestClient
from PIL import Image
from v3_extract import decode, encode, image_features, prepare

os.environ["TRACENGINE_V3"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine.detectors import weights  # noqa: E402
from tracengine.main import app  # noqa: E402
from tracengine.v3_model import restore  # noqa: E402


@torch.no_grad()
def check(folder):
    times, errors = [], []
    params = weights("image", "v3")
    model = restore(params)
    with TestClient(app, headers={"X-Tracengine": "1"}) as client:
        for shard in ["j0", "j1", "2", "s0", "s6", "coco", "wukong", "coco2"]:
            batch = next(pq.ParquetFile(folder / (shard + ".parquet")).iter_batches(batch_size=12))
            for row in batch.to_pylist():
                blob = row["image"]["bytes"]
                rgb = decode(blob)
                if rgb is None or image_features(rgb) is None:
                    continue
                with Image.open(io.BytesIO(blob)) as im:
                    ext = im.format.lower()
                if ext not in ("jpeg", "png", "webp"):
                    continue
                expected = model(torch.from_numpy(encode([prepare(rgb)]))).sigmoid().item()
                start = time.perf_counter()
                res = client.post(
                    "/api/scans",
                    data={"kind": "image", "estimate": "1", "detector": "v3"},
                    files={"file": ("photo." + ext, blob)},
                )
                times.append(time.perf_counter() - start)
                res.raise_for_status()
                probe = res.json()["image_probe"]
                errors.append(abs(probe["score"] - expected))
                if (
                    probe["model"] != "image-v3"
                    or not errors[-1] < 1e-4
                    or probe["flag"] != (expected >= params["threshold"])
                ):
                    raise ValueError(
                        f"Offline and API results differ on {shard}: {probe}, {expected}"
                    )
                print(f"{shard}: matched in {times[-1]:.3f} s")
                break
            else:
                raise ValueError(f"No eligible example in {shard}")
    print(
        f"Median of {len(times)} scans: {np.median(times):.3f} s, max score error {max(errors):.2g}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
