"""CPU inference for the paired compression and multiscale detector."""

import base64
import hashlib
from functools import cache

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load

from . import dino, dino_cpu
from .detectors import weights
from .patches import multiscale

DIM = 5136
LOCAL = 2448


def unpack(params):
    if params["version"] != "image-v6" or params["encoder"] != dino.SHA:
        raise ValueError("Unexpected v6 encoder")
    if not (0 < params["threshold"] < 1 and 0 < params["margin"] < 1):
        raise ValueError("Invalid review rule")
    data = base64.b64decode(params["head"], validate=True)
    if hashlib.sha256(data).hexdigest() != params["sha256"]:
        raise ValueError("Corrupt v6 head")
    try:
        state = load(data)
    except SafetensorError as exc:
        raise ValueError("Invalid v6 tensors") from exc
    if not all(np.isfinite(x).all() for x in state.values()):
        raise ValueError("Nonfinite parameters")
    if (
        state["center"].shape != (DIM,)
        or state["scale"].shape != (DIM,)
        or (state["scale"] <= 0).any()
    ):
        raise ValueError("Invalid normalizer")
    for name, size in (("full", DIM), ("detail", LOCAL)):
        matrix = state[name]
        if matrix.ndim != 2 or matrix.shape[1] != size:
            raise ValueError("Invalid input width")
        state[name] = matrix.astype(np.float32) * state[name + "_step"]
    if state["mix"].shape != (3,) or min(state["mix"]) < 0 or not state["mix"].any():
        raise ValueError("Invalid ensemble")
    return state


def parts(x, state):
    z = np.clip((x.astype(np.float32) - state["center"]) / state["scale"], -5, 5)
    out = []
    for name in ("full", "detail"):
        m = state[name]
        hidden = np.maximum(z[..., -m.shape[1] :] @ m.T + state[name + "_bias"], 0)
        out.append(hidden @ state[name + "_out"] + state[name + "_intercept"][0])
    out.append(z @ state["linear"] + state["bias"][0])
    result = np.stack(out, axis=-1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite feature vector")
    return result


def decide(logits, params):
    t = params["threshold"]
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite score")
    prob = 1 / (1 + np.exp(-np.clip(np.asarray(logits, dtype=np.float64), -40, 40)))
    return prob, np.abs(logits - np.log(t / (1 - t))) <= params["margin"]


@cache
def head():
    return unpack(weights("image", "v6"))


def vector(rgb):
    frozen = dino_cpu.forward(dino.prepare(rgb), *dino_cpu.cpu(), frozen=True)
    return np.concatenate([frozen, multiscale(rgb)]).astype(np.float16)


def score(rgb):
    params = weights("image", "v6")
    state = head()
    score, skip = decide(parts(vector(rgb), state) @ state["mix"], params)
    return None if skip else float(score)
