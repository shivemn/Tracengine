"""Single-image inference with the NumPy runtime. No PyTorch dependency in Docker."""

import base64
from functools import cache

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load

from . import dino
from .detectors import weights


def gelu(x):
    # Abramowitz and Stegun 7.1.26 for erf(x / sqrt(2)).
    t = 1 / (1 + 0.2316419 * np.abs(x))
    poly = (
        (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592
    ) * t
    return 0.5 * x * (1 + np.sign(x) * (1 - poly * np.exp(-0.5 * x * x)))


def load_cpu(params):
    if params["encoder_sha256"] != dino.SHA or params["version"] != "image-v3":
        raise ValueError("Wrong DINOv2 weights")
    if not 0 < params["threshold"] < 1:
        raise ValueError("Invalid review threshold")
    raw = dino.FILE.read_bytes()
    dino.verify(raw)
    w = load(raw)
    # Apply the separable antialiased interpolation coefficients used by training.
    resize = np.array(params["resize"], dtype=np.float32)
    pos = w["embeddings.position_embeddings"][0]
    grid = pos[1:].T.reshape(384, 37, 37)
    scaled = resize @ grid @ resize.T
    w["pos"] = np.vstack([pos[0], scaled.reshape(384, 49).T])
    patch = "embeddings.patch_embeddings.projection.weight"
    w[patch] = w[patch].reshape(384, -1)
    for i in range(12):
        name = f"encoder.layer.{i}.attention.attention."
        for suffix in (".weight", ".bias"):
            w[name + "qkv" + suffix] = np.concatenate(
                [w.pop(name + k + suffix) for k in ("query", "key", "value")]
            )
    try:
        adapter = load(base64.b64decode(params["adapter"], validate=True))
    except SafetensorError as err:
        raise ValueError("Unreadable v3 adapter") from err
    return w, adapter


@cache
def cpu():
    return load_cpu(weights("image", "v3"))


def forward(pair, w, adapter, *, logit=False, frozen=False):
    def dense(x, key):
        return x @ w[key + ".weight"].T + w[key + ".bias"]

    def norm(x, key):
        z = x - x.mean(-1, keepdims=True)
        return (
            z / np.sqrt((z * z).mean(-1, keepdims=True) + 1e-6) * w[key + ".weight"]
            + w[key + ".bias"]
        )

    pixels, spectral = pair
    x = pixels.astype(np.float32) / 255
    x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    patches = x.reshape(7, 14, 7, 14, 3).transpose(0, 2, 4, 1, 3).reshape(49, -1)
    x = (
        np.vstack(
            [w["embeddings.cls_token"][0], dense(patches, "embeddings.patch_embeddings.projection")]
        )
        + w["pos"]
    )
    pooled = []
    for i in range(12):
        name = f"encoder.layer.{i}."
        q, k, v = (
            dense(norm(x, name + "norm1"), name + "attention.attention.qkv")
            .reshape(50, 3, 6, 64)
            .transpose(1, 2, 0, 3)
        )
        scores = (q @ k.transpose(0, 2, 1)) * 0.125
        scores -= scores.max(-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(-1, keepdims=True)
        h = (scores @ v).transpose(1, 0, 2).reshape(50, 384)
        x += dense(h, name + "attention.output.dense") * w[name + "layer_scale1.lambda1"]
        fc = gelu(dense(norm(x, name + "norm2"), name + "mlp.fc1"))
        update = dense(fc, name + "mlp.fc2")
        if i == 11 and not frozen:
            update[0] += fc[0] @ adapter["down.weight"].T @ adapter["up.weight"].T
        x += update * w[name + "layer_scale2.lambda1"]
        if i in (3, 7, 10):
            patches = norm(x, name + "norm2")[1:]
            pooled.extend([patches.mean(0), patches.std(0)])
    vector = np.concatenate([norm(x[0], "layernorm"), *pooled, spectral])
    if frozen:
        return vector
    z = np.clip((vector - adapter["center"]) / adapter["scale"], -6, 6)
    value = float(adapter["readout.weight"][0] @ z + adapter["readout.bias"][0])
    if not np.isfinite(value):
        raise ValueError("Invalid image score")
    if logit:
        return value
    return 1 / (1 + np.exp(-float(np.clip(value, -50, 50))).item())


def score(rgb):
    return forward(dino.prepare(rgb), *cpu())
