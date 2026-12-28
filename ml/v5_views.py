"""Replay resize and crop transformations for matched v4 comparisons."""

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from v4_extract import (
    decode,
    fingerprint,
    image_features,
    inputs,
    manifest,
    restore,
    texture,
    weights,
)
from v5_extract import augment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine import dino, v4_model  # noqa: E402


@torch.no_grad()
def run(folder, dest):
    cv2.setNumThreads(1)
    model = restore(weights("image", "v3"))
    state = v4_model.unpack(weights("image", "v4"))
    images = []
    records = []

    def flush():
        vectors = dino.encode([dino.prepare(rgb) for _, _, rgb in images])
        logits = model(torch.from_numpy(vectors)).numpy()
        x = np.stack(
            [
                np.concatenate([v[-816:], texture(rgb), [logit]])
                for v, logit, (_, _, rgb) in zip(vectors, logits, images, strict=True)
            ]
        )
        for (key, kind, _), score in zip(images, v4_model.predict(x, state), strict=True):
            records.append((key, kind, score))
        images.clear()

    for name in ("nano", "oi"):
        for blob, *_ in inputs(folder, name, manifest()):
            rgb = decode(blob)
            if rgb is None or image_features(rgb) is None:
                continue
            key = fingerprint(rgb)
            if int(hashlib.sha256(key.encode()).hexdigest()[-8:], 16) % 5:
                continue
            for kind in ("crop", "resize"):
                im = augment(rgb, kind)
                if image_features(im) is not None:
                    images.append((key, kind, im))
                if len(images) == 32:
                    flush()
    if images:
        flush()
    keys, kinds, scores = zip(*records, strict=True)
    np.savez(dest / "views.npz", key=keys, kind=kinds, old=scores)
    print(len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.folder, args.dest)
