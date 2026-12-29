"""Fit a shared-view contrastive classifier without opening benchmark caches."""

import argparse
import base64
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save
from torch import nn
from torch.nn import functional as F
from train_v2 import ROOT, split
from train_v6 import MARGIN, arrays, calibrate, development_hash, digest, linear, mine, quality
from v6_extract import LEGACY
from v61_extract import DEV, NEW, REUSE
from v61_index import parent

sys.path.insert(0, str(ROOT / "services/api"))
from tracengine import dino, v61_model  # noqa: E402

HEAD = ROOT / "services/api/tracengine/image_v6.1.json"
FIT = ROOT / "ml/v61_fit.json"


def load_data(cache, *, tests=False):
    seen, old = parent(cache)
    data = defaultdict(list)
    coverage = {}
    accepted = {}
    for name in DEV + (LEGACY + NEW if tests else []):
        with np.load(cache / (name + ".npz")) as z:
            x = z["x"]
            if x.shape != (len(z["y"]), v61_model.DIM) or not np.isfinite(x).all():
                raise ValueError("Invalid features in " + name)
            sizes = z["size"] if "size" in z else np.zeros((len(x), 2), int)
            c = coverage[name] = dict(input=int(z["total"]), eligible=0, retained=0)
            current = None
            for key, y, src, kind, vec, size in zip(
                z["key"], z["y"], z["src"], z["kind"], x, sizes, strict=True
            ):
                k = str(key)
                if kind == "original":
                    c["eligible"] += 1
                    keep = (k in old and k not in accepted) if name in REUSE else seen.accept(k)
                    current = k if keep else None
                    if keep:
                        c["retained"] += 1
                        stage = split(k) if name in DEV else name
                        accepted[k] = (stage, int(y), str(src))
                if current == k:
                    data[accepted[k][0]].append(
                        (vec, int(y), str(src), k, str(kind), tuple(map(int, size)))
                    )
    for screen in ["train_screen"] + (["test_screen", "control_screen"] if tests else []):
        with np.load(cache / (screen + ".npz")) as z:
            added = set()
            for k, y, src, x, size in zip(
                z["key"], z["y"], z["src"], z["x"], z["size"], strict=True
            ):
                if k not in accepted or k in added:
                    continue
                stage, label, source = accepted[k]
                if stage not in (["train"] if screen == "train_screen" else LEGACY):
                    continue
                if y != label or src != source or not np.isfinite(x).all():
                    continue
                data[stage].append((x, label, source, str(k), "screen", tuple(map(int, size))))
                added.add(k)
            coverage[screen] = dict(input=int(z["total"]), retained=len(added))
    return data, coverage


def unpack(rows):
    return arrays([r[:5] for r in rows])


def triplets(x, y, keys, kinds, sizes):
    # A paired upload is the positive. Choose visually similar opposite-label
    # originals, penalizing differences in both pixel dimensions.
    shared = {k: i for i, k in enumerate(keys) if kinds[i] == "shared"}
    orig = np.flatnonzero(kinds == "original")
    anchors = np.array([i for i in orig if keys[i] in shared])
    positives = np.array([shared[keys[i]] for i in anchors])
    if not np.array_equal(y[anchors], y[positives]):
        raise ValueError("Mislabeled pair")
    cls = x[:, :384]
    cls = cls / np.linalg.norm(cls, axis=1, keepdims=True).clip(1e-6)
    logsize = np.log(np.asarray(sizes, dtype=np.float32))
    negatives = np.empty_like(anchors)
    for label in (0, 1):
        candidates = orig[y[orig] != label]
        idx = np.flatnonzero(y[anchors] == label)
        for start in range(0, len(idx), 192):
            ix = idx[start : start + 192]
            a = anchors[ix]
            sim = cls[a] @ cls[candidates].T
            delta = np.abs(logsize[a, None, :] - logsize[candidates]).sum(-1)
            negatives[ix] = candidates[(sim - 0.18 * delta).argmax(axis=1)]
    return torch.from_numpy(np.stack([anchors, positives, negatives], axis=1))


def quantize(net):
    matrix, b, out, offset = [p.detach().numpy().copy() for p in net.parameters()]
    step = np.maximum(np.abs(matrix).max(1, keepdims=True), 1e-6) / 127
    return dict(
        matrix=np.rint(matrix / step).astype(np.int8),
        step=step,
        hidden=b,
        out=out.ravel(),
        offset=offset,
    )


def contrastive(z, y, wt, triples, vz, vy, vs, vk):
    net = nn.Sequential(
        nn.Dropout(0.18),
        nn.Linear(z.shape[1], v61_model.WIDTH),
        nn.ReLU(),
        nn.Dropout(0.22),
        nn.Linear(v61_model.WIDTH, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0013, weight_decay=0.03)
    inputs = torch.from_numpy(z)
    labels = torch.tensor(y, dtype=torch.float32)
    weights = torch.from_numpy(wt)
    history = []
    for epoch in range(18):
        order = torch.randperm(len(triples))
        batches = torch.randperm(len(y)).split(192)
        for ix, pairs in zip(batches, order.tensor_split(len(batches)), strict=True):
            opt.zero_grad()
            bce = F.binary_cross_entropy_with_logits(
                net(inputs[ix]).ravel(), labels[ix], weight=weights[ix]
            )
            features = F.normalize(net[:3](inputs[triples[pairs]]), dim=-1)
            loss = bce + 0.45 * F.triplet_margin_loss(*features.unbind(1), margin=0.35)
            loss.backward()
            opt.step()
        q = quantize(net)
        h = np.maximum(vz @ (q["matrix"] * q["step"]).T + q["hidden"], 0)
        score = quality(vy, vs, vk, h @ q["out"] + q["offset"][0])
        if not history or score > max(history):
            best = q
            selected = epoch + 1
        history.append(score)
        print(epoch + 1, score, flush=True)
    return best, dict(epoch=selected, validation=history, triplets=len(triples))


def export(state, threshold):
    raw = save(state)
    return dict(
        version="image-v6.1",
        encoder=dino.SHA,
        parent_sha256=v61_model.parent_digest(),
        threshold=threshold,
        margin=MARGIN,
        head=base64.b64encode(raw).decode(),
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def fit(data):
    torch.set_num_threads(2)
    torch.manual_seed(6101)
    x, y, src, key, kind = unpack(data["train"])
    vx, vy, vs, _, vk = unpack(data["validation"])
    triples = triplets(x, y, key, kind, [r[5] for r in data["train"]])
    center = x.mean(0)
    scale = x.std(0).clip(1e-5)
    z = np.clip((x - center) / scale, -5, 5)
    vz = np.clip((vx - center) / scale, -5, 5)
    del x
    wt, hard = mine(z, y, src, key)
    coef, bias = linear(z, y, wt)
    net, history = contrastive(z, y, wt, triples, vz, vy, vs, vk)
    state = dict(
        center=center, scale=scale, linear=coef, bias=bias, mix=np.ones(3, np.float32), **net
    )
    parts = v61_model.parts(vx, v61_model.unpack(export(state, 0.5)))
    scales = 3 / parts.std(0).clip(0.1)
    options = []
    for a in range(1, 10):
        for b in range(1, 11 - a):
            shares = np.float32([a, b, 10 - a - b]) / 10
            options.append((quality(vy, vs, vk, parts @ (scales * shares)), shares))
    metric, shares = max(options, key=lambda p: p[0])
    state["mix"] = scales * shares
    cx, cy, _, ck, cv = unpack(data["calibration"])
    logits = v61_model.parts(cx, v61_model.unpack(export(state, 0.5))) @ state["mix"]
    threshold, cal = calibrate(logits, cy, ck, cv)
    params = export(state, threshold)
    v61_model.unpack(params)
    return params, dict(
        hard_negatives=hard,
        selection=history,
        shares=shares.tolist(),
        validation=metric,
        threshold=threshold,
        calibration=cal,
    )


def main(cache):
    data, coverage = load_data(cache)
    params, record = fit(data)
    HEAD.write_text(json.dumps(params, separators=(",", ":")) + "\n")
    splits = {
        k: dict(
            views=dict(Counter(r[4] for r in rows)),
            sources=dict(Counter(f"{r[2]}-{r[1]}" for r in rows if r[4] == "original")),
        )
        for k, rows in data.items()
    }
    report = dict(
        sha256=digest(HEAD),
        development_sha256=development_hash(data),
        fit=record,
        splits=splits,
        coverage=coverage,
    )
    FIT.write_text(json.dumps(report, indent=2) + "\n")
    print(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    main(parser.parse_args().cache)
