"""Extra development controls, unseen examples and matched browser captures."""

import argparse
import io
import json
import struct
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps
from v3_extract import batches
from v4_extract import (
    decode,
    fingerprint,
    image_features,
    inputs,
    manifest,
    restore,
    texture,
    verify,
    weights,
)
from v5_extract import encode, prepare

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine import dino, v4_model  # noqa: E402


def specs():
    return json.loads(Path(__file__).with_name("v5_sources.json").read_text())


def camera(blob):
    with Image.open(io.BytesIO(blob)) as im:
        if im.width * im.height > 50000000:
            return None
        im = ImageOps.exif_transpose(im)
        im.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        return np.asarray(im.convert("RGB"))


def dresden(path):
    # Read the first variable-length field (image bytes) of pinned MDS v2 records.
    with path.open("rb") as f:
        (count,) = struct.unpack("<I", f.read(4))
        if not 1 <= count <= 1000:
            raise ValueError("Unexpected MDS sample count")
        offsets = struct.unpack(f"<{count + 1}I", f.read(4 * (count + 1)))
        for a, b in zip(offsets, offsets[1:]):
            f.seek(a)
            size = struct.unpack("<7I", f.read(28))[0]
            if not 0 < size <= min(b - a - 28, 40000000):
                raise ValueError("Unexpected MDS record size")
            blob = f.read(size)
            with Image.open(io.BytesIO(blob)) as photo:
                device = str(photo.getexif().get(272, "")).rstrip("\x00 ")
            yield (
                camera(blob),
                "dslr" if device in {"NIKON D70", "NIKON D70s", "NIKON D200"} else "dresden_other",
            )


def extra(folder, name):
    if name in ("phone", "dresden"):
        filename = "v5_devices.json" if name == "phone" else "v5_dresden.json"
        for file, spec in sorted(
            json.loads(Path(__file__).with_name(filename).read_text()).items()
        ):
            path = folder / file
            verify(path, spec)
            if name == "phone":
                yield camera(path.read_bytes()), name
            else:
                yield from dresden(path)
        return
    path = folder / ("dped.tar.zst" if name == "dped" else name + ".parquet")
    verify(path, specs()[path.name])
    if name == "realvis":
        for batch in batches(path, 600):
            for _, row in batch:
                yield decode(row["image"]["bytes"]), name
    elif name == "dped":
        # Stream regular JPEG members. Never extract paths from the archive.
        with subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
                for member in archive:
                    if (
                        member.isfile()
                        and member.size <= 40000000
                        and member.name.lower().endswith(".jpg")
                    ):
                        category = Path(member.name).parent.name
                        blob = archive.extractfile(member).read()
                        yield camera(blob), "dped_" + category
            proc.stdout.read()
            if proc.wait():
                raise ValueError("Invalid archive")
    else:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=1 if name == "five" else 16,
            columns=["augmented" if name == "five" else "image"],
            use_threads=False,
        ):
            for row in batch.to_pylist():
                if name == "five":
                    yield camera(row["augmented"]["bytes"]), "five"
                else:
                    yield decode(row["image"]["bytes"]), name


def render(folder):
    subprocess.run(
        ["node", str(Path(__file__).resolve().parents[1] / "apps/web/capture.mjs"), str(folder)],
        check=True,
    )
    for path in sorted(folder.glob("*.input.png")):
        capture = path.with_name(path.name.replace(".input.png", ".screen.png"))
        if not capture.is_file():
            raise ValueError("Missing Chromium output")
        path.unlink()


def screens(folder, temp):
    # Recycle Chromium and release its decoded image cache every 25 inputs.
    for name in ("nano", "oi"):
        n = 0
        for blob, *_ in inputs(folder, name, manifest()):
            rgb = decode(blob)
            if rgb is None or image_features(rgb) is None:
                continue
            Image.fromarray(rgb).save(
                temp / (name + str(n) + "-" + fingerprint(rgb) + ".input.png"), compress_level=1
            )
            n += 1
            if n % 25 == 0:
                render(temp)
            if n == 150:
                break
        if n != 150:
            raise ValueError("Insufficient eligible screenshots")
    for path in sorted(temp.glob("*.screen.png")):
        yield cv2.imread(str(path), cv2.IMREAD_COLOR_RGB), path.name.split("-")[1].split(".")[0]


@torch.no_grad()
def extract(stream, out, screen=False):
    baseline = restore(weights("image", "v3"))
    state = v4_model.unpack(weights("image", "v4"))
    images = []
    result = []

    def flush():
        rgb = [i[0] for i in images]
        features = dino.encode([dino.prepare(im) for im in rgb])
        logits = baseline(torch.from_numpy(features)).numpy()
        v4 = np.stack(
            [
                np.concatenate([v[-816:], texture(im), [lgt]])
                for im, v, lgt in zip(rgb, features, logits, strict=True)
            ]
        )
        old = v4_model.predict(v4, state)
        pairs = [prepare(im) for im in rgb]
        vec = encode([p[0] for p in pairs]).astype(np.float16)
        for (im, source), v, (_, grid), score in zip(images, vec, pairs, old, strict=True):
            result.append((source if screen else fingerprint(im), source, grid, v, score))
        images.clear()

    total = 0
    for im, source in stream:
        total += 1
        if im is not None and image_features(im) is not None:
            images.append((im, source))
        if len(images) == 6:
            flush()
    if images:
        flush()
    key, src, grid, vec, old = zip(*result, strict=True)
    np.savez(out, key=key, source=src, grid=grid, vec=vec, old=old, total=total)
    print(out.name, total, len(key), set(src) if not screen else "", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--shards",
        nargs="+",
        default=["oi5", "fresh", "five", "dped", "realvis", "screens", "phone", "dresden"],
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.dest.mkdir(exist_ok=True, parents=True)
    for name in args.shards:
        out = args.dest / (name + ".npz")
        if out.exists():
            continue
        if name == "screens":
            with tempfile.TemporaryDirectory() as tmp:
                extract(screens(args.folder, Path(tmp)), out, True)
        else:
            extract(extra(args.folder, name), out)
