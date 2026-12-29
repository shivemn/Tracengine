"""Check offline v6 predictions against full subprocess-backed API scans."""

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from v6_extract import decode, features, image_features, prep, stream

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))

from tracengine import main, v6_model, v61_model  # noqa: E402
from tracengine.detectors import weights  # noqa: E402


def check(folder, version):
    main.V6 = version == "v6"
    main.V61 = version == "v6.1"
    model = v61_model if main.V61 else v6_model
    main.V3 = main.V4 = main.V5 = main.MODEL = False
    params = weights("image", version)
    state = model.unpack(params)
    errors = []
    times = []
    with TestClient(main.app, headers={"X-Tracengine": "1"}) as client:
        for name in ["j0", "j1", "2", "coco"] + [f"s{i}" for i in range(9)]:
            for blob, y, source in stream(folder, name):
                rgb = decode(blob)
                if rgb is None or image_features(rgb) is None:
                    continue
                with Image.open(io.BytesIO(blob)) as im:
                    ext = im.format.lower()
                if ext not in ("jpeg", "png", "webp"):
                    continue
                row = prep((blob, y, source, False))[0]
                x = np.concatenate([features([row[4]])[0], row[5]]).astype(np.float16)
                prob, skip = v6_model.decide(model.parts(x, state) @ state["mix"], params)
                start = time.perf_counter()
                response = client.post(
                    "/api/scans",
                    data={"kind": "image", "estimate": "1", "detector": version},
                    files={"file": ("photo." + ext, blob)},
                )
                times.append(time.perf_counter() - start)
                response.raise_for_status()
                probe = response.json()["image_probe"]
                if (
                    probe["model"] != "image-" + version
                    or probe["threshold"] != params["threshold"]
                ):
                    raise ValueError("Unexpected detector")
                if skip:
                    if (
                        probe["status"] != "abstained"
                        or probe["flag"] is not None
                        or probe["score"] is not None
                    ):
                        raise ValueError("Expected abstention")
                else:
                    if probe["status"] != "scored" or probe["flag"] != bool(
                        prob >= params["threshold"]
                    ):
                        raise ValueError("Decision mismatch")
                    errors.append(abs(float(prob) - probe["score"]))
                    if not errors[-1] < 0.002:
                        raise ValueError("Score mismatch")
                print(name, probe["status"], flush=True)
                break
            else:
                raise ValueError("No eligible example in " + name)
    print(
        f"{len(times)} scans, {len(errors)} scored, median {np.median(times):.3f}s, max error {max(errors, default=0):.3g}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--version", choices=["v6", "v6.1"], default="v6")
    args = parser.parse_args()
    check(args.folder, args.version)
