"""CPU SigLIP adapter, frequency CNN and selective review. No online requests."""

import base64
import hashlib
from functools import cache
from pathlib import Path

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load, load_file

from . import model, v4_model
from .detectors import weights
from .signal5 import prepare


def parent_digest():
    return hashlib.sha256(
        Path(__file__).with_name("image_v4.json").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()


def unpack(params):
    if (
        params["version"] != "image-v5"
        or params["encoder"] != model.DIGESTS["model.safetensors"]
        or params["parent"] != parent_digest()
    ):
        raise ValueError("Mismatched v5 model")
    if not (
        0 < params["threshold"] < 1 and 0 < params["distance"] < 100 and 0 < params["margin"] < 1
    ):
        raise ValueError("Invalid abstention rule")
    mix = np.asarray(params["mix"], dtype=np.float64)
    if mix.shape != (3,) or not np.isfinite(mix).all() or (mix <= 0).any():
        raise ValueError("Invalid branch weights")
    raw = base64.b64decode(params["head"], validate=True)
    if hashlib.sha256(raw).hexdigest() != params["digest"]:
        raise ValueError("Invalid v5 head")
    try:
        return {k: v.astype(np.float32) for k, v in load(raw).items()}
    except SafetensorError as e:
        raise ValueError("Unreadable v5 head") from e


@cache
def backbone():
    path = model.ROOT / "model.safetensors"
    if not model.verified(path, model.DIGESTS[path.name]):
        raise ValueError("Unexpected SigLIP checkpoint")
    try:
        return load_file(path)
    except SafetensorError as e:
        raise ValueError("Unreadable SigLIP checkpoint") from e


def encode(pixels, w, position):
    def dense(x, key):
        return x @ w[key + ".weight"].T + w[key + ".bias"]

    def norm(x, key):
        z = x - x.mean(-1, keepdims=True)
        return (
            z / np.sqrt((z * z).mean(-1, keepdims=True) + 1e-6) * w[key + ".weight"]
            + w[key + ".bias"]
        )

    patches = (
        (pixels.astype(np.float32) / 127.5 - 1)
        .reshape(4, 16, 4, 16, 3)
        .transpose(0, 2, 4, 1, 3)
        .reshape(16, -1)
    )
    p = "vision_model.embeddings.patch_embedding"
    x = patches @ w[p + ".weight"].reshape(768, -1).T + w[p + ".bias"] + position
    pooled = []
    for i in range(12):
        p = f"vision_model.encoder.layers.{i}."
        y = norm(x, p + "layer_norm1")
        q, k, v = [
            dense(y, p + "self_attn." + s + "_proj").reshape(16, 12, 64).transpose(1, 0, 2)
            for s in "qkv"
        ]
        a = (q @ k.transpose(0, 2, 1)) * 0.125
        a -= a.max(-1, keepdims=True)
        np.exp(a, out=a)
        a /= a.sum(-1, keepdims=True)
        x += dense((a @ v).transpose(1, 0, 2).reshape(16, 768), p + "self_attn.out_proj")
        y = norm(x, p + "layer_norm2")
        if i in (3, 7, 10):
            pooled.extend([y.mean(0), y.std(0)])
        z = dense(y, p + "mlp.fc1")
        fc = 0.5 * z * (1 + np.tanh(0.7978845608 * (z + 0.044715 * z * z * z)))
        x += dense(fc, p + "mlp.fc2")
    return np.concatenate([x.mean(0), fc.mean(0), *pooled])


def conv(x, state, name):
    w = state[name + ".weight"]
    windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(-2, -1))
    n, _, h, width, _, _ = windows.shape
    values = (
        windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * width, -1) @ w.reshape(len(w), -1).T
    )
    return (
        np.maximum(values + state[name + ".bias"], 0).reshape(n, h, width, -1).transpose(0, 3, 1, 2)
    )


def features(vec, grid, state):
    x, fc, aux = np.split(vec.astype(np.float32), [768, 3840], axis=1)
    tuned = x + fc @ state["down.weight"].T @ state["up.weight"].T
    z = (np.concatenate([tuned, aux], 1) - state["center"]) / state["scale"]
    vision = (np.clip(z, -5, 5) @ state["readout.weight"].T + state["readout.bias"]).ravel()
    dist = np.sqrt(np.square(z).mean(1))
    y = (grid.astype(np.float32) - state["mu"]) / state["sigma"]
    y = conv(y, state, "first")
    y = y.reshape(len(y), y.shape[1], 11, 2, 11, 2).mean((3, 5))
    y = conv(y, state, "second")
    pooled = np.concatenate([y.mean((2, 3)), y.std((2, 3))], 1)
    cnn = (pooled @ state["out.weight"].T + state["out.bias"]).ravel()
    return np.stack([vision, cnn], axis=1), dist


def decide(raw, distance, old, params):
    base = np.clip(np.asarray(old, dtype=np.float64), 1e-6, 1 - 1e-6)
    logits = np.column_stack([raw, np.log(base / (1 - base))]) @ np.asarray(params["mix"])
    if not np.isfinite(logits).all() or not np.isfinite(distance).all():
        raise ValueError("Nonfinite v5 inference")
    t = params["threshold"]
    abstain = (distance > params["distance"]) | (
        np.abs(logits - np.log(t / (1 - t))) <= params["margin"]
    )
    return 1 / (1 + np.exp(-np.clip(logits, -40, 40))), abstain


def score(rgb):
    params = weights("image", "v5")
    state = unpack(params)
    old = v4_model.score(rgb)
    pixels, grid = prepare(rgb)
    vec = encode(pixels, backbone(), state["position"])
    raw, distance = features(vec[None], grid[None], state)
    values, abstain = decide(raw, distance, [old], params)
    return None if abstain[0] else float(values[0])
