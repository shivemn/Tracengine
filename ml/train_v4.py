"""Train and validate residual heads, then set a single review threshold."""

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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from torch import nn
from train_v2 import ROOT, Fingerprints, split, summary
from v4_extract import DEV, OLD, TEST

sys.path.insert(0, str(ROOT / "services/api"))
from tracengine.v4_model import components, parent_digest, predict, unpack  # noqa: I001,E402

HEAD = ROOT / "services/api/tracengine/image_v4.json"


def stage(name, group):
    if name in DEV:
        return split(group)
    if name in ("j0", "j1"):
        return "julienlucas"
    if name == "2":
        return "rawal"
    if name.startswith("s"):
        return "synthbuster"
    if name in ("flickr", "flickrb"):
        return "flickr"
    return name


def dataset(cache):
    seen = Fingerprints()
    # Block all legacy development hashes for new holdouts, even v3 images
    # outside the subsample used by v4. Keep the original four tests intact.
    prior = Fingerprints()
    with np.load(cache / "legacy.npz") as z:
        for key in z["key"]:
            k = str(key)
            for i in range(0, 64, 8):
                prior.buckets[i, k[i : i + 8]].append(int(k, 16))
    data = defaultdict(list)
    counts = {}
    for name in TEST + DEV:
        with np.load(cache / (name + ".npz")) as z:
            x = z["x"]
            if x.shape[1] != 1363 or not np.isfinite(x).all():
                raise ValueError(name)
            c = counts[name] = dict(input=int(z["total"]), eligible=0, retained=0, copies=0)
            current = None
            for key, y, src, group, view, vec in zip(
                z["key"], z["y"], z["source"], z["group"], z["view"], x, strict=True
            ):
                k = str(key)
                if not view:
                    c["eligible"] += 1
                    allowed = name in DEV or name in OLD[:-2] or prior.accept(k)
                    current = k if allowed and seen.accept(k) else None
                if k != current:
                    continue
                c["copies" if view else "retained"] += 1
                s = stage(name, str(group))
                data[s].append((vec, int(y), str(src), k, int(view)))
    return data, counts


def arrays(rows):
    x, y, s, k, v = zip(*rows, strict=True)
    return np.stack(x), np.array(y), np.array(s), np.array(k), np.array(v)


def balanced(y, src, keys):
    # Equal class mass. Square-root source weighting reduces domination
    # by large collections while keeping rare generators from dominating.
    freq = Counter(keys)
    raw = np.array([1 / freq[k] for k in keys])
    for label in (0, 1):
        for name in set(src[y == label]):
            m = (src == name) & (y == label)
            raw[m] /= np.sqrt(raw[m].sum())
        raw[y == label] *= len(y) * 0.5 / raw[y == label].sum()
    return torch.tensor(raw, dtype=torch.float32)


def objective(y, src, scores):
    # Average standardized low-FPR partial AUC over sufficiently large sources.
    groups = [s for s in sorted(set(src[y == 1])) if ((src == s) & (y == 1)).sum() >= 15]
    auc = []
    for group in groups:
        m = (y == 0) | (src == group)
        auc.append(roc_auc_score(y[m], scores[m], max_fpr=0.02))
    return float(0.5 * np.mean(auc) + 0.5 * roc_auc_score(y, scores, max_fpr=0.02))


def train_head(x, y, weight, vx, vy, vs):
    model = nn.Sequential(
        nn.Dropout(0.15), nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Dropout(0.25), nn.Linear(32, 1)
    )
    optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.04)
    tx, ty = torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)
    history = []
    for epoch in range(20):
        model.train()
        for ix in torch.randperm(len(x)).split(128):
            optim.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(tx[ix]).flatten(), ty[ix], weight=weight[ix]
            )
            loss.backward()
            optim.step()
        model.eval()
        with torch.no_grad():
            w, b, out, bias = [p.detach().numpy().copy() for p in model.parameters()]
            step = np.maximum(np.abs(w).max(1, keepdims=True), 1e-6) / 127
            q = np.rint(w / step).astype(np.int8)
            pred = np.maximum(vx @ (q * step).T + b, 0) @ out[0] + bias[0]
            quality = objective(vy, vs, pred)
            if not history or quality > max(history):
                best = (q, step, b, out[0], bias)
                selected = epoch + 1
            history.append(quality)
    return best, dict(epoch=selected, partial_auc=[round(s, 6) for s in history])


def boosted(x, y, wt):
    model = HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=120,
        max_bins=64,
        learning_rate=0.09,
        early_stopping=False,
        l2_regularization=2.0,
        random_state=441,
    )
    model.fit(x, y, sample_weight=wt.numpy())
    n = len(model._predictors)
    # The pinned scikit-learn version stores numeric nodes in preorder.
    state = dict(
        splits=np.zeros((n, 7), dtype=np.int32),
        cutoffs=np.zeros((n, 7)),
        leaves=np.zeros((n, 8)),
        bias=model._baseline_prediction.ravel(),
    )

    def visit(nodes, i, tree, j):
        node = nodes[i]
        if j >= 7:
            state["leaves"][tree, j - 7] = node["value"]
            return
        if not node["is_leaf"]:
            state["splits"][tree, j] = node["feature_idx"]
            state["cutoffs"][tree, j] = node["num_threshold"]
        for side, offset in (("left", 1), ("right", 2)):
            visit(nodes, i if node["is_leaf"] else node[side], tree, 2 * j + offset)

    for t, (predictor,) in enumerate(model._predictors):
        visit(predictor.nodes, 0, t, 0)
    return state, model


def train(data):
    torch.set_num_threads(2)
    torch.manual_seed(441)
    x, y, src, keys, _ = arrays(data["train"])
    vx, vy, vs, _, _ = arrays(data["validation"])
    center = x[:, :-1].mean(0)
    scale = x[:, :-1].std(0).clip(1e-5)
    state = dict(center=center, scale=scale)
    history = {}
    wt = balanced(y, src, keys)
    z = np.clip((x[:, :-1] - center) / scale, -5, 5)
    vz = np.clip((vx[:, :-1] - center) / scale, -5, 5)
    for name, dim in (("full", 1362), ("local", 546)):
        vals, history[name] = train_head(z[:, -dim:], y, wt, vz[:, -dim:], vy, vs)
        for suffix, val in zip(["", "_step", "_bias", "_out", "_intercept"], vals, strict=True):
            state[name + suffix] = val
    trees, reference = boosted(x[:, :-1], y, wt)
    state.update(trees)
    raw = save(state)
    params = dict(
        version="image-v4",
        threshold=0.5,
        v3_sha256=parent_digest(),
        head=base64.b64encode(raw).decode(),
        head_sha256=hashlib.sha256(raw).hexdigest(),
    )
    parts = components(vx, unpack(params))
    np.testing.assert_allclose(parts[:, 2], reference.decision_function(vx[:, :-1]), atol=1e-6)
    # Validate the exact quantized inference path. Frozen v3 logits are
    # blended here only, never fitted to their own training examples.
    search = []
    for transformer in (0.15, 0.3, 0.45, 0.6):
        for tree in (0.0, 0.25, 0.5, 0.75, 1.0):
            for full in (0.0, 0.5, 1.0):
                rest = (1 - transformer) * (1 - tree)
                mix = np.float32(
                    [rest * full, rest * (1 - full), (1 - transformer) * tree, transformer]
                )
                quality = objective(vy, vs, parts @ mix)
                search.append((quality, mix))
    best, mix = max(search, key=lambda p: p[0])
    if not mix[2]:
        for key in trees:
            del state[key]
        mix = np.delete(mix, 2)
    state["mix"] = mix
    # Serialize the selected coefficients with the weights.
    raw = save(state)
    params.update(head=base64.b64encode(raw).decode(), head_sha256=hashlib.sha256(raw).hexdigest())
    cx, cy, _, ck, view = arrays(data["calibration"])
    prob = predict(cx, unpack(params))
    worst = defaultdict(float)
    for k, p in zip(ck[cy == 0], prob[cy == 0], strict=True):
        worst[k] = max(worst[k], float(p))
    neg = np.sort(list(worst.values()))[::-1]
    if len(neg) < 400:
        raise ValueError("Insufficient calibration photos")
    cut = max(0.5, float(neg[int(0.005 * len(neg))]) + 1e-6)
    if cut >= 1:
        raise ValueError("Saturated review cutoff")
    params["threshold"] = cut
    return params, dict(
        selection=history,
        validation_partial_auc=round(best, 6),
        mix=mix.tolist(),
        threshold=cut,
        calibration=summary(cy[view == 0], prob[view == 0], cut),
        worst_view_false_alarms=int((neg >= cut).sum()),
        controls=len(neg),
    )


def main(cache):
    data, counts = dataset(cache)
    params, fit = train(data)
    HEAD.write_text(json.dumps(params, separators=(",", ":")) + "\n")
    report = dict(
        fit=fit,
        coverage=counts,
        model_sha256=hashlib.sha256(HEAD.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        splits={},
    )
    for group, rows in data.items():
        report["splits"][group] = dict(
            originals=sum(1 for r in rows if not r[-1]),
            copies=sum(r[-1] for r in rows),
            sources=dict(Counter(f"{r[2]}-{r[1]}" for r in rows if not r[-1])),
        )
    (ROOT / "ml/v4_fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(fit, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    main(p.parse_args().cache)
