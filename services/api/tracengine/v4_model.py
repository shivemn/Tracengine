"""CPU fusion of two residual classifiers with the frozen v3 transformer."""

import base64
import hashlib
from functools import cache
from pathlib import Path

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load

from . import dino, dino_cpu
from .detectors import weights
from .forensics import texture


def parent_digest():
    return hashlib.sha256(
        Path(__file__).with_name("image_v3.json").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()


def unpack(params):
    if params["version"] != "image-v4" or params["v3_sha256"] != parent_digest():
        raise ValueError("Mismatched detector")
    if not 0 < params["threshold"] < 1:
        raise ValueError("Invalid threshold")
    raw = base64.b64decode(params["head"], validate=True)
    if hashlib.sha256(raw).hexdigest() != params["head_sha256"]:
        raise ValueError("Invalid head")
    try:
        state = load(raw)
    except SafetensorError as exc:
        raise ValueError("Invalid tensors") from exc
    for name in ("full", "local"):
        state[name] = state[name].astype(np.float32) * state[name + "_step"]
    return state


def forest(x, state):
    # Complete binary trees. Duplicate shallow leaves at depth three so
    # inference always uses three comparisons, even on malformed inputs.
    matrix = np.atleast_2d(x)
    trees = state["splits"]
    idx = np.arange(len(trees))
    result = []
    for chunk in np.array_split(matrix, max(1, (len(matrix) + 255) // 256)):
        rows = np.arange(len(chunk))[:, None]
        node = np.zeros((len(chunk), len(trees)), dtype=np.int32)
        for _ in range(3):
            f = trees[idx, node]
            right = chunk[rows, f] > state["cutoffs"][idx, node]
            node = 2 * node + 1 + right
        result.append(state["leaves"][idx, node - 7].sum(axis=1) + state["bias"][0])
    return np.concatenate(result).reshape(x.shape[:-1])


def components(x, state):
    z = np.clip((x[..., :-1] - state["center"]) / state["scale"], -5, 5)
    parts = []
    for name in ("full", "local"):
        w = state[name]
        h = np.maximum(z[..., -w.shape[1] :] @ w.T + state[name + "_bias"], 0)
        parts.append(h @ state[name + "_out"] + state[name + "_intercept"][0])
    if "splits" in state:
        parts.append(forest(x, state))
    return np.stack([*parts, x[..., -1]], axis=-1)


def predict(x, state):
    logits = components(x, state) @ state["mix"]
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite prediction")
    return 1 / (1 + np.exp(-np.clip(logits.astype(np.float64), -40, 40)))


@cache
def head():
    return unpack(weights("image", "v4"))


def score(rgb):
    pair = dino.prepare(rgb)
    logit = dino_cpu.forward(pair, *dino_cpu.cpu(), logit=True)
    x = np.concatenate([pair[1], texture(rgb), np.float32([logit])])
    return float(predict(x, head()))
