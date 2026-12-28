"""CPU-only DINOv2-S, with exposed final MLP activations for low-rank tuning."""

import hashlib
from functools import cache
from pathlib import Path

import cv2
import numpy as np

URL = "https://huggingface.co/facebook/dinov2-small/resolve/ed25f3a31f01632728cabb09d1542f84ab7b0056/model.safetensors"
SHA = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
FILE = Path(__file__).resolve().parents[3] / "models/dino/model.safetensors"


def verify(blob):
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("Unexpected DINOv2 checksum")


def install():
    from urllib.request import urlopen

    if FILE.exists():
        verify(FILE.read_bytes())
        return
    with urlopen(URL, timeout=160) as res:
        blob = res.read(88249961)
    verify(blob)
    FILE.parent.mkdir(exist_ok=True, parents=True)
    part = FILE.with_suffix(".part")
    part.write_bytes(blob)
    part.replace(FILE)


def spectral(rgb):
    """Local high-pass correlations, patch DCT and Fourier band energies at three scales."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    result = []
    for size in (128, 256, 384):
        a = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        residual = a - cv2.GaussianBlur(a, (5, 5), 1)
        power = (cv2.dct(residual) ** 2).reshape(8, size // 8, 8, size // 8).mean((1, 3))
        result.extend(np.log1p(power.ravel()))
        spec = cv2.dft(residual, flags=cv2.DFT_COMPLEX_OUTPUT)
        mag = np.log1p(cv2.magnitude(spec[:, :, 0], spec[:, :, 1]))
        result.extend(
            cv2.resize(mag[: size // 2, : size // 2], (8, 8), interpolation=cv2.INTER_AREA).ravel()
        )
        blocks = (
            residual.reshape(size // 8, 8, size // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
        )
        coeff = np.abs(basis() @ blocks @ basis().T)
        result.extend(np.log1p(coeff.mean(0).ravel()))
        result.extend(np.log1p(coeff.std(0).ravel()))
        for axis in (0, 1):
            b = residual if axis == 0 else residual.T
            energy = (b * b).mean() + 0.01
            for k in (1, 2, 3, 4, 6, 8, 12, 16):
                result.append((b[:, k:] * b[:, :-k]).mean() / energy)
    return np.array(result, dtype=np.float32)


@cache
def basis():
    return np.stack([cv2.dct(x[:, None])[:, 0] for x in np.eye(8, dtype=np.float32)], 1)


@cache
def backbone():
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load

    raw = FILE.read_bytes()
    verify(raw)
    w = load(raw)
    pos = w["embeddings.position_embeddings"]
    grid = pos[:, 1:].transpose(1, 2).reshape(1, 384, 37, 37)
    grid = F.interpolate(grid, size=(7, 7), mode="bicubic", align_corners=False, antialias=True)
    w["pos"] = torch.cat([pos[:, :1], grid.flatten(2).transpose(1, 2)], 1)
    for i in range(12):
        name = f"encoder.layer.{i}.attention.attention."
        for suffix in (".weight", ".bias"):
            w[name + "qkv" + suffix] = torch.cat(
                [w.pop(name + k + suffix) for k in ("query", "key", "value")]
            )
    return w


def prepare(rgb):
    pixels = cv2.resize(rgb, (98, 98), interpolation=cv2.INTER_AREA)
    return pixels, spectral(rgb)


def encode(pairs):
    import torch
    import torch.nn.functional as F

    w = backbone()

    def dense(x, key):
        return F.linear(x, w[key + ".weight"], w[key + ".bias"])

    def norm(x, key):
        return F.layer_norm(x, (384,), w[key + ".weight"], w[key + ".bias"], 1e-6)

    pixels, spectra = zip(*pairs, strict=True)
    x = torch.from_numpy(np.stack(pixels)).float() / 255
    x = (x - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    n = len(x)
    patch = "embeddings.patch_embeddings.projection."
    x = (
        F.conv2d(x.permute(0, 3, 1, 2), w[patch + "weight"], w[patch + "bias"], stride=14)
        .flatten(2)
        .transpose(1, 2)
    )
    x = torch.cat([w["embeddings.cls_token"].expand(n, -1, -1), x], 1) + w["pos"]
    pooled = []
    for i in range(12):
        name = f"encoder.layer.{i}."
        q, k, v = (
            dense(norm(x, name + "norm1"), name + "attention.attention.qkv")
            .view(n, 50, 3, 6, 64)
            .permute(2, 0, 3, 1, 4)
        )
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, 50, 384)
        x = x + dense(h, name + "attention.output.dense") * w[name + "layer_scale1.lambda1"]
        fc = F.gelu(dense(norm(x, name + "norm2"), name + "mlp.fc1"))
        x = x + dense(fc, name + "mlp.fc2") * w[name + "layer_scale2.lambda1"]
        if i in (3, 7, 10):
            patches = norm(x, name + "norm2")[:, 1:]
            pooled.extend([patches.mean(1), patches.std(1, correction=0)])
    return torch.cat([x[:, 0], fc[:, 0], *pooled, torch.from_numpy(np.stack(spectra))], 1).numpy()


if __name__ == "__main__":
    install()
