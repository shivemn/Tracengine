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
from tracengine import main  # noqa: E402
from tracengine.detectors import weights  # noqa: E402
from tracengine.forensics import texture  # noqa: E402
from tracengine.v3_model import restore  # noqa: E402
from tracengine.v4_model import predict, unpack  # noqa: E402


@torch.no_grad()
def check(folder, version="v3"):
    main.V4 = version == "v4"
    main.V5 = version == "v5"
    times, errors, cached_errors = [], [], []
    withheld = 0
    params = weights("image", version)
    model = restore(weights("image", "v3"))
    shards = ["j0", "j1", "2", "s0", "s6", "coco", "wukong", "coco2"]
    if version in ("v4", "v5"):
        state = unpack(weights("image", "v4"))
        shards.extend(["nano", "oi", "flickr", "flickrb"])
    if version == "v5":
        from tracengine import v5_model
        from v5_encoder import encode as siglip

        head = v5_model.unpack(params)
    with TestClient(main.app, headers={"X-Tracengine": "1"}) as client:
        for shard in shards:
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
                pair = prepare(rgb)
                logit = model(torch.from_numpy(encode([pair])))
                expected = logit.sigmoid().item()
                if version in ("v4", "v5"):
                    expected = float(
                        predict(np.concatenate([pair[1], texture(rgb), logit.numpy()]), state)
                    )
                abstained = False
                if version == "v5":
                    pixels, grid = v5_model.prepare(rgb)
                    vec = siglip([pixels])
                    values = []
                    for v in (vec, vec.astype(np.float16)):
                        raw, dist = v5_model.features(v, grid[None], head)
                        p, skip = v5_model.decide(raw, dist, [expected], params)
                        values.append((float(p[0]), bool(skip[0])))
                    (expected, abstained), (cached, cache_skip) = values
                    cached_errors.append(abs(expected - cached))
                    if abstained != cache_skip or (expected >= params["threshold"]) != (
                        cached >= params["threshold"]
                    ):
                        raise ValueError("Cache precision changed the decision")
                start = time.perf_counter()
                res = client.post(
                    "/api/scans",
                    data={"kind": "image", "estimate": "1", "detector": version},
                    files={"file": ("photo." + ext, blob)},
                )
                times.append(time.perf_counter() - start)
                res.raise_for_status()
                probe = res.json()["image_probe"]
                if abstained:
                    if (
                        probe.get("status") != "abstained"
                        or probe["model"] != "image-v5"
                        or probe["score"] is not None
                        or probe["flag"] is not None
                    ):
                        raise ValueError("Missing abstention")
                    withheld += 1
                    break
                errors.append(abs(probe["score"] - expected))
                if (
                    probe["model"] != "image-" + version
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
    if cached_errors:
        print(f"Abstentions {withheld}, max cache error {max(cached_errors):.3g}")
    print(
        f"Median of {len(times)} scans: {np.median(times):.3f} s, max score error {max(errors, default=0):.2g}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--version", choices=["v3", "v4", "v5"], default="v3")
    args = parser.parse_args()
    check(args.folder, args.version)
