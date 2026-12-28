"""Render offline browser screenshots of unseen Nano Banana and Open Images examples."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from v4_extract import (
    decode,
    encode,
    fingerprint,
    image_features,
    inputs,
    manifest,
    prepare,
    restore,
    texture,
    weights,
)


@torch.no_grad()
def capture(folder, dest, path):
    samples = []
    cv2.setNumThreads(1)
    specs = manifest()
    for name in ("nano", "oi"):
        n = 0
        for blob, *_ in inputs(folder, name, specs):
            rgb = decode(blob)
            if rgb is None or image_features(rgb) is None:
                continue
            stem = path / f"{name}-{n}"
            Image.fromarray(rgb).save(str(stem) + ".input.png", compress_level=1)
            samples.append((fingerprint(rgb), stem))
            n += 1
            if n == 150:
                break
    print("Selected", len(samples), flush=True)
    subprocess.run(
        ["node", str(Path(__file__).resolve().parents[1] / "apps/web/capture.mjs"), str(path)],
        check=True,
    )
    model = restore(weights("image", "v3"))
    keys = []
    vectors = []
    for start in range(0, len(samples), 32):
        images = []
        for k, stem in samples[start : start + 32]:
            im = cv2.imread(str(stem) + ".screen.png", cv2.IMREAD_COLOR_RGB)
            if image_features(im) is None:
                continue
            keys.append(k)
            images.append(im)
        if images:
            encoded = encode([prepare(im) for im in images])
            logits = model(torch.from_numpy(encoded)).numpy()
            for vec, im, logit in zip(encoded, images, logits, strict=True):
                vectors.append(np.concatenate([vec[-816:], texture(im), [logit]]))
    np.savez(dest / "screens.npz", key=keys, x=vectors, selected=len(samples))
    print("Eligible", len(keys))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        capture(args.folder, args.dest, Path(temp))
