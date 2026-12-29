"""Replay v5 on the legacy JPEG stress sample, before and after compression."""

import argparse
from pathlib import Path

import cv2
from v5_extra import extract
from v6_extract import LEGACY, decode, fingerprint, image_features, stream, views


def pairs(folder):
    for name in LEGACY:
        if name == "coco":
            continue
        print("Replay", name, flush=True)
        for blob, _, _ in stream(folder, name):
            rgb = decode(blob)
            if rgb is None or image_features(rgb) is None:
                continue
            key = fingerprint(rgb)
            copies = list(views(rgb, key, False))
            if len(copies) == 2 and image_features(copies[1][1]) is not None:
                for kind, im in copies:
                    yield im, key + "." + kind


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    extract(pairs(args.folder), args.cache / "reference.npz", screen=True)
