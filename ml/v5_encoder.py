"""Batched frozen activations for low-rank adaptation of SigLIP-B's last projection."""

import sys
from functools import cache
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine import model  # noqa: E402


@cache
def backbone():
    file = model.ROOT / "model.safetensors"
    if not model.verified(file, model.DIGESTS[file.name]):
        raise ValueError("Invalid SigLIP weights")
    w = load_file(file)
    pe = w["vision_model.embeddings.position_embedding.weight"].T.reshape(1, 768, 14, 14)
    w["pos"] = (
        F.interpolate(pe, size=(4, 4), mode="bicubic", align_corners=False, antialias=True)
        .reshape(768, 16)
        .T
    )
    for i in range(12):
        prefix = f"vision_model.encoder.layers.{i}.self_attn."
        for s in (".weight", ".bias"):
            w[prefix + "qkv" + s] = torch.cat([w.pop(prefix + k + "_proj" + s) for k in "qkv"])
    return w


@torch.no_grad()
def encode(pixels):
    w = backbone()

    def dense(x, k):
        return F.linear(x, w[k + ".weight"], w[k + ".bias"])

    def norm(x, k):
        return F.layer_norm(x, (768,), w[k + ".weight"], w[k + ".bias"], 1e-6)

    p = "vision_model.embeddings.patch_embedding"
    x = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).float() / 127.5 - 1
    x = (
        F.conv2d(x, w[p + ".weight"], w[p + ".bias"], stride=16).flatten(2).transpose(1, 2)
        + w["pos"]
    )
    n = len(x)
    pooled = []
    for i in range(12):
        p = f"vision_model.encoder.layers.{i}."
        q, k, v = (
            dense(norm(x, p + "layer_norm1"), p + "self_attn.qkv")
            .reshape(n, 16, 3, 12, 64)
            .permute(2, 0, 3, 1, 4)
        )
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, 16, 768)
        x = x + dense(h, p + "self_attn.out_proj")
        mid = norm(x, p + "layer_norm2")
        if i in (3, 7, 10):
            pooled.extend([mid.mean(1), mid.std(1, correction=0)])
        fc = F.gelu(dense(mid, p + "mlp.fc1"), approximate="tanh")
        x = x + dense(fc, p + "mlp.fc2")
    return torch.cat([x.mean(1), fc.mean(1), *pooled], 1).numpy()
