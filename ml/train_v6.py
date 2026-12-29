"""Train only on development caches. Freeze calibration before the external tests."""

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
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.nn import functional as F
from train_v2 import ROOT, Fingerprints, split
from train_v4 import balanced, objective
from v6_extract import DEV, TEST

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine import dino, v6_model  # noqa: E402

HEAD = ROOT / "services/api/tracengine/image_v6.json"
FIT = ROOT / "ml/v6_fit.json"
MARGIN = 0.08


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_data(folder, *, tests=False):
    # No v3-v5 learned parameters are inputs to this fit. Development has priority
    # for deduplication, so its exact membership cannot depend on test images.
    data = defaultdict(list)
    seen = Fingerprints()
    coverage = {}
    for name in DEV + (TEST if tests else []):
        with np.load(folder / (name + ".npz")) as z:
            x = z["x"]
            if x.shape[1] != v6_model.DIM or not np.isfinite(x).all():
                raise ValueError(f"Invalid feature cache: {name}")
            c = coverage[name] = dict(input=int(z["total"]), eligible=0, retained=0)
            current = None
            for k, y, src, kind, vec in zip(z["key"], z["y"], z["src"], z["kind"], x, strict=True):
                if kind == "original":
                    c["eligible"] += 1
                    current = k if seen.accept(str(k)) else None
                    c["retained"] += int(current is not None)
                if k != current:
                    continue
                stage = split(str(k)) if name in DEV else name
                data[stage].append((vec, int(y), str(src), str(k), str(kind)))
    return data, coverage


def development_hash(data):
    h = hashlib.sha256()
    for stage in ("train", "validation", "calibration"):
        for x, *meta in data[stage]:
            h.update(json.dumps([stage, *meta]).encode())
            h.update(x.tobytes())
    return h.hexdigest()


def arrays(rows):
    x, y, source, key, kind = zip(*rows, strict=True)
    return (
        np.stack(x).astype(np.float32),
        np.array(y),
        np.array(source),
        np.array(key),
        np.array(kind),
    )


def linear(x, y, w):
    clf = LogisticRegression(alpha=250, max_iter=200, tol=1e-5, solver="lbfgs", random_state=61)
    clf.fit(x, y, sample_weight=w)
    return clf.coef_[0].astype(np.float32), clf.intercept_.astype(np.float32)


def mine(z, y, src, keys):
    # Out-of-fold pilot fits. Views of one original stay together, including
    # when selecting the hardest negatives within each collection.
    w = balanced(y, src, keys).numpy()
    folds = np.array([int(hashlib.sha256(k.encode()).hexdigest()[-10:], 16) % 3 for k in keys])
    oof = np.empty(len(y))
    for i in range(3):
        mask = folds == i
        coef, b = linear(z[~mask], y[~mask], w[~mask])
        oof[mask] = z[mask] @ coef + b[0]
    worst = defaultdict(dict)
    for k, s, score in zip(keys[y == 0], src[y == 0], oof[y == 0], strict=True):
        worst[s][k] = max(worst[s].get(k, -np.inf), score)
    hard = set()
    counts = {}
    for s, examples in sorted(worst.items()):
        n = max(1, len(examples) // 10)
        hard.update(sorted(examples, key=examples.get, reverse=True)[:n])
        counts[s] = dict(controls=len(examples), hard=n)
    w[np.isin(keys, list(hard))] *= 2.5
    w[y == 0] *= 0.5 * len(y) / w[y == 0].sum()
    return w, counts


def quality(y, src, kind, logits):
    scores = []
    for view in ("original", "shared"):
        mask = kind == view
        scores.append(objective(y[mask], src[mask], logits[mask]))
    return 0.65 * scores[0] + 0.35 * scores[1]


def network(z, y, weights, vz, vy, vs, vkind, name):
    d = v6_model.LOCAL if name == "detail" else v6_model.DIM
    x = torch.from_numpy(z[:, -d:].copy())
    wt = torch.from_numpy(weights)
    target = torch.tensor(y, dtype=torch.float32)
    net = nn.Sequential(
        nn.Dropout(0.22), nn.Linear(d, 32), nn.ReLU(), nn.Dropout(0.28), nn.Linear(32, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.03)
    history = []
    for epoch in range(16):
        net.train()
        for ix in torch.randperm(len(y)).split(192):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                net(x[ix]).flatten(), target[ix], weight=wt[ix]
            )
            loss.backward()
            opt.step()
        matrix, b, out, offset = [t.detach().numpy().copy() for t in net.parameters()]
        step = np.maximum(np.abs(matrix).max(1, keepdims=True), 1e-6) / 127
        q = np.rint(matrix / step).astype(np.int8)
        logits = (np.maximum(vz[:, -d:] @ (q * step).T + b, 0) @ out.T + offset).ravel()
        metric = float(quality(vy, vs, vkind, logits))
        if not history or metric > max(history):
            winner = {
                name: q,
                name + "_step": step,
                name + "_bias": b,
                name + "_out": out.ravel(),
                name + "_intercept": offset,
            }
            best = epoch + 1
        history.append(metric)
        print(name, epoch + 1, round(metric, 5), flush=True)
    return winner, dict(epoch=best, validation=[round(m, 6) for m in history])


def calibrate(logits, y, keys, kind):
    # One error budget per distinct control across all of its eligible views.
    worst = defaultdict(lambda: -np.inf)
    for k, value in zip(keys[y == 0], logits[y == 0], strict=True):
        worst[k] = max(worst[k], float(value))
    if len(worst) < 500:
        raise ValueError("Too few calibration controls")
    limit = int(0.008 * len(worst))
    boundary = max(0.0, sorted(worst.values(), reverse=True)[limit] + 1e-5)
    threshold = float(1 / (1 + np.exp(-boundary)))
    prob, skip = v6_model.decide(logits, dict(threshold=threshold, margin=MARGIN))
    flag = (prob >= threshold) & ~skip
    original = kind == "original"
    return threshold, dict(
        controls=len(worst),
        budget=limit,
        errors_any_view=len(set(keys[flag & (y == 0)])),
        tp=int((flag & original & (y == 1)).sum()),
        positives=int((original & (y == 1)).sum()),
        fp=int((flag & original & (y == 0)).sum()),
        abstained=int((original & skip).sum()),
    )


def fit(data):
    torch.set_num_threads(3)
    torch.manual_seed(641)
    x, y, src, keys, _ = arrays(data["train"])
    vx, vy, vs, _, vk = arrays(data["validation"])
    center = x.mean(0)
    scale = x.std(0).clip(1e-5)
    z = np.clip((x - center) / scale, -5, 5)
    vz = np.clip((vx - center) / scale, -5, 5)
    del x
    print("Mining", len(y), flush=True)
    wt, hard = mine(z, y, src, keys)
    coef, bias = linear(z, y, wt)
    state = {
        "center": center,
        "scale": scale,
        "linear": coef,
        "bias": bias,
        "mix": np.ones(3, np.float32),
    }
    history = {}
    for name in ("full", "detail"):
        net, history[name] = network(z, y, wt, vz, vy, vs, vk, name)
        state.update(net)

    def export(threshold):
        raw = save(state)
        return dict(
            version="image-v6",
            encoder=dino.SHA,
            threshold=threshold,
            margin=MARGIN,
            head=base64.b64encode(raw).decode(),
            sha256=hashlib.sha256(raw).hexdigest(),
        )

    parts = v6_model.parts(vx, v6_model.unpack(export(0.5)))
    scales = 3 / parts.std(0).clip(0.1)
    options = []
    for a in range(1, 10):
        for b in range(1, 11 - a):
            shares = np.float32([a, b, 10 - a - b]) / 10
            options.append((quality(vy, vs, vk, parts @ (scales * shares)), shares))
    metric, shares = max(options, key=lambda t: t[0])
    state["mix"] = scales * shares
    cx, cy, _, ck, cv = arrays(data["calibration"])
    restored = v6_model.unpack(export(0.5))
    logits = v6_model.parts(cx, restored) @ state["mix"]
    threshold, cal = calibrate(logits, cy, ck, cv)
    params = export(threshold)
    v6_model.unpack(params)
    return params, dict(
        hard_negatives=hard,
        selection=history,
        shares=shares.tolist(),
        validation=float(metric),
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
            sources=dict(Counter(r[2] + "-" + str(r[1]) for r in rows if r[4] == "original")),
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
