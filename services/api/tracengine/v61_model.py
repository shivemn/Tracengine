"""Experimental contrastive head. Both versions share one frozen image encoding."""

import base64
import hashlib
from functools import cache
from pathlib import Path

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load

from . import dino, v6_model
from .detectors import weights

WIDTH = 32
DIM = v6_model.DIM


def parent_digest():
    raw = Path(__file__).with_name("image_v6.json").read_bytes()
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def unpack(params):
    if (
        params["version"] != "image-v6.1"
        or params["encoder"] != dino.SHA
        or params["parent_sha256"] != parent_digest()
    ):
        raise ValueError("Unexpected v6.1 dependencies")
    if not (0 < params["threshold"] < 1 and 0 < params["margin"] < 1):
        raise ValueError("Invalid decision rule")
    raw = base64.b64decode(params["head"], validate=True)
    if hashlib.sha256(raw).hexdigest() != params["sha256"]:
        raise ValueError("Corrupt v6.1 head")
    try:
        state = load(raw)
    except SafetensorError as exc:
        raise ValueError("Invalid v6.1 tensors") from exc
    shapes = dict(
        center=(DIM,),
        scale=(DIM,),
        linear=(DIM,),
        bias=(1,),
        matrix=(WIDTH, DIM),
        step=(WIDTH, 1),
        hidden=(WIDTH,),
        out=(WIDTH,),
        offset=(1,),
        mix=(3,),
    )
    if set(state) != set(shapes):
        raise ValueError("Unexpected v6.1 tensors")
    for name, shape in shapes.items():
        x = state[name]
        if (
            x.shape != shape
            or x.dtype != (np.int8 if name == "matrix" else np.float32)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid tensor " + name)
    if (
        min(state["mix"]) < 0
        or not state["mix"].any()
        or min(state["scale"]) <= 0
        or state["step"].min() <= 0
    ):
        raise ValueError("Invalid scales")
    state["matrix"] = state["matrix"] * state["step"]
    return state


def parts(x, state):
    base = v6_model.head()
    frozen = v6_model.parts(x, base) @ base["mix"]
    z = np.clip((x.astype(np.float32) - state["center"]) / state["scale"], -5, 5)
    hidden = np.maximum(z @ state["matrix"].T + state["hidden"], 0)
    contrastive = hidden @ state["out"] + state["offset"][0]
    linear = z @ state["linear"] + state["bias"][0]
    return np.stack([frozen, contrastive, linear], axis=-1)


@cache
def head():
    return unpack(weights("image", "v6.1"))


def score(rgb):
    state = head()
    logits = parts(v6_model.vector(rgb), state) @ state["mix"]
    prob, skip = v6_model.decide(logits, weights("image", "v6.1"))
    return None if skip else float(prob)
