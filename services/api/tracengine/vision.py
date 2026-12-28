"""Frozen ViT-Tiny features. The reviewed encoder is installed at build time only."""

import hashlib
from functools import cache
from pathlib import Path

import cv2
import numpy as np

URL = "https://huggingface.co/timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k/resolve/7d3afdd0cf93ad84d986eb2d6bcc5812ebd0b106/model.safetensors"
DIGEST = "fecf81b492bd13ee7a5297cb74d1d417aac8bf7e1b7d96aed89c4691984587ed"
FILE = Path(__file__).resolve().parents[3] / "models/vit/model.safetensors"


def verified(raw):
    return hashlib.sha256(raw).hexdigest() == DIGEST


def install():
    from urllib.request import urlopen

    if FILE.exists() and verified(FILE.read_bytes()):
        return
    with urlopen(URL, timeout=120) as response:
        content = response.read(22_883_349)
    if not verified(content):
        raise ValueError("Unexpected ViT weights")
    FILE.parent.mkdir(exist_ok=True, parents=True)
    tmp = FILE.with_suffix(".part")
    tmp.write_bytes(content)
    tmp.replace(FILE)


@cache
def encoder():
    from safetensors.numpy import load

    raw = FILE.read_bytes()
    if not verified(raw):
        raise ValueError("Unexpected ViT weights")
    w = load(raw)
    pos = w["pos_embed"][0]
    w["pos"] = np.vstack(
        (
            pos[0],
            np.stack(
                [
                    cv2.resize(a.reshape(14, 14), (10, 10), interpolation=cv2.INTER_CUBIC).ravel()
                    for a in pos[1:].T
                ],
                axis=1,
            ),
        )
    )
    w["patch_embed.proj.weight"] = w["patch_embed.proj.weight"].reshape(192, -1)
    return w


def embedding(rgb):
    w = encoder()

    def dense(x, key):
        return x @ w[key + ".weight"].T + w[key + ".bias"]

    def norm(x, key):
        z = x - x.mean(1, keepdims=True)
        z *= 1 / np.sqrt((z * z).mean(1, keepdims=True) + 1e-6)
        return z * w[key + ".weight"] + w[key + ".bias"]

    # Input scaling follows the AugReg checkpoint. Retain a 10 by 10 patch grid.
    pixels = (
        cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1
    )
    patches = pixels.reshape(10, 16, 10, 16, 3).transpose(0, 2, 4, 1, 3).reshape(100, -1)
    x = np.vstack((w["cls_token"][0], dense(patches, "patch_embed.proj"))) + w["pos"]
    out = []
    for i in range(12):
        block = f"blocks.{i}."
        q, k, v = (
            dense(norm(x, block + "norm1"), block + "attn.qkv")
            .reshape(101, 3, 3, 64)
            .transpose(1, 2, 0, 3)
        )
        scores = (q @ k.transpose(0, 2, 1)) * 0.125
        scores -= scores.max(-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(-1, keepdims=True)
        x += dense((scores @ v).transpose(1, 0, 2).reshape(101, 192), block + "attn.proj")
        a = dense(norm(x, block + "norm2"), block + "mlp.fc1")
        # Tanh approximation to GELU
        a *= 0.5 * (1 + np.tanh(0.79788456 * a * (1 + 0.044715 * a * a)))
        x += dense(a, block + "mlp.fc2")
        if i in (2, 5, 9, 11):
            tokens = norm(x, "norm") if i == 11 else x
            out.extend((tokens[1:].mean(0), tokens[1:].std(0)))
    return np.concatenate([*out, tokens[0]])


if __name__ == "__main__":
    install()
