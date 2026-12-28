"""Fit low-rank SigLIP and frequency CNN branches without updating the evaluation sets."""

import argparse
import base64
import copy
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
from train_v2 import ROOT, Fingerprints, split
from train_v4 import arrays, balanced, objective
from train_v4 import dataset as prior_data
from train_v4 import stage as source_stage
from v4_extract import DEV, TEST, weights
from v5_encoder import backbone

sys.path.insert(0, str(ROOT / "services/api"))
from tracengine import model, v4_model, v5_model  # noqa: E402

HEAD = ROOT / "services/api/tracengine/image_v5.json"
EXTRA = ("dped", "five", "phone", "dresden", "fresh", "realvis", "screens")
DEVELOPMENT = ("train", "validation", "calibration")


def development_digest(data):
    digest = hashlib.sha256()
    for group in DEVELOPMENT:
        for x, grid, y, source, key, kind, old in data[group]:
            digest.update(json.dumps([group, y, source, key, kind, float(old)]).encode())
            digest.update(x.tobytes())
            digest.update(grid.tobytes())
    return digest.hexdigest()


def dataset(previous, cache, *, include_tests=False):
    # Keep the exact ordering and splits of retained v4 images, including
    # prompt groups and overlap exclusions. Each transformation inherits its key.
    prior, _ = prior_data(previous)
    head = v4_model.unpack(weights("image", "v4"))
    ref = {}
    seen = Fingerprints()
    for stage, items in prior.items():
        x, y, source, key, view = arrays(items)
        old = v4_model.predict(x, head)
        for k, label, src, alt, p in zip(key, y, source, view, old, strict=True):
            if not alt:
                if not seen.accept(str(k)):
                    raise ValueError("Unexpected legacy overlap")
                ref[str(k)] = (stage, int(label), str(src), float(p), {})
            elif stage not in ("train", "validation", "calibration"):
                ref[k][-1]["jpeg"] = float(p)
    del prior
    data = defaultdict(list)
    used = set()
    if include_tests:
        with np.load(cache / "views.npz") as z:
            for k, kind, p in zip(z["key"], z["kind"], z["old"], strict=True):
                if k in ref:
                    ref[k][-1][kind] = float(p)
    for shard in TEST + DEV if include_tests else DEV:
        with np.load(cache / (shard + ".npz")) as z:
            current = None
            for k, kind, x, grid in zip(z["key"], z["kind"], z["vec"], z["grid"], strict=True):
                if kind == "original":
                    current = None
                    if k in ref and k not in used:
                        owner = ref[k][0]
                        if (
                            owner in DEVELOPMENT
                            if shard in DEV
                            else owner == source_stage(shard, "")
                        ):
                            current = k
                            used.add(k)
                if current != k:
                    continue
                stage, y, src, old, alt = ref[k]
                if kind != "original":
                    if shard in DEV and stage != "train":
                        continue
                    old = 0.5 if stage == "train" else alt[kind]
                data[stage].append((x, grid, y, src, k, str(kind), old))
    expected = {
        k
        for k, r in ref.items()
        if (include_tests or r[0] in DEVELOPMENT)
        and (r[0] != "flickr" or int(hashlib.sha256(k.encode()).hexdigest()[-8:], 16) % 3 == 0)
    }
    if expected - used:
        raise ValueError("Missing old examples")
    # Also screen additions against unsampled early development files.
    with np.load(previous / "legacy.npz") as z:
        for k in z["key"]:
            for j in range(0, 64, 8):
                seen.buckets[j, k[j : j + 8]].append(int(k, 16))
    coverage = {}
    for shard in ("oi5",) + (EXTRA if include_tests else ()):
        with np.load(cache / (shard + ".npz")) as z:
            c = coverage[shard] = dict(input=int(z["total"]), eligible=len(z["key"]), retained=0)
            for k, src, x, grid, old in zip(
                z["key"], z["source"], z["vec"], z["grid"], z["old"], strict=True
            ):
                if shard == "screens":
                    if k not in ref or ref[k][0] not in ("nano", "oi"):
                        continue
                    stage, y, src, _, _ = ref[k]
                    kind = "screen"
                else:
                    if not seen.accept(str(k)):
                        continue
                    stage = split(k) if shard == "oi5" else str(src)
                    y = int(shard in ("fresh", "realvis"))
                    kind = "original"
                c["retained"] += 1
                data[stage].append((x, grid, y, str(src), k, kind, float(old)))
    return data, coverage


class Vision(nn.Module):
    def __init__(self, features):
        super().__init__()
        # Mean pooling commutes with the last linear projection. The update
        # to its pooled output is exactly up(down(mean(fc1_activations))).
        self.down = nn.Linear(3072, 4, bias=False)
        self.up = nn.Linear(4, 768, bias=False)
        nn.init.zeros_(self.up.weight)
        base = torch.cat([features[:, :768], features[:, 3840:]], dim=1)
        self.register_buffer("center", base.mean(0))
        self.register_buffer("scale", base.std(0, correction=0).clamp_min(1e-4))
        self.readout = nn.Linear(5376, 1)
        self.drop = nn.Dropout(0.45)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        last, mid, patch = torch.split(x, [768, 3072, 4608], dim=1)
        z = torch.cat([last + self.up(self.down(mid)), patch], 1)
        return self.readout(self.drop(((z - self.center) / self.scale).clamp(-5, 5))).ravel()


class FrequencyCNN(nn.Module):
    def __init__(self, grids):
        super().__init__()
        self.register_buffer("mu", grids.mean((0, 2, 3), keepdim=True))
        self.register_buffer("sigma", grids.std((0, 2, 3), correction=0, keepdim=True).clamp_min(1))
        self.first = nn.Conv2d(14, 16, 3)
        self.second = nn.Conv2d(16, 20, 3)
        self.drop = nn.Dropout(0.15)
        self.out = nn.Linear(40, 1)

    def forward(self, x):
        z = (x - self.mu) / self.sigma
        z = F.avg_pool2d(self.first(z).relu(), 2)
        z = self.second(z).relu()
        stats = torch.cat([z.mean((2, 3)), z.std((2, 3), correction=0)], dim=1)
        return self.out(self.drop(stats)).ravel()


def fit_branch(train, valid, branch):
    i = int(branch == "cnn")
    x, vx = [torch.from_numpy(np.stack([r[i] for r in rows])).float() for rows in [train, valid]]
    y, vy = [np.array([r[2] for r in rows]) for rows in (train, valid)]
    src, vs = [np.array([r[3] for r in rows]) for rows in (train, valid)]
    wt = balanced(y, src, [r[4] for r in train])
    target = torch.tensor(y, dtype=torch.float32)
    net = FrequencyCNN(x) if i else Vision(x)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003 if i else 0.0006, weight_decay=0.04)
    history = []
    for epoch in range(16):
        net.train()
        for ix in torch.randperm(len(x)).split(128):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(net(x[ix]), target[ix], weight=wt[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            logits = torch.cat([net(batch) for batch in vx.split(128)]).numpy()
        auc = objective(vy, vs, logits)
        if not history or auc > max(history):
            winner = copy.deepcopy(net)
            best = epoch + 1
        history.append(auc)
        print(branch, epoch + 1, round(auc, 5), flush=True)
    return winner, dict(epoch=best, partial_auc=[round(v, 6) for v in history])


def signals(rows, state):
    scores = []
    distances = []
    for i in range(0, len(rows), 64):
        block = rows[i : i + 64]
        x = np.stack([r[0] for r in block])
        grid = np.stack([r[1] for r in block])
        s, d = v5_model.features(x, grid, state)
        scores.append(s)
        distances.append(d)
    return np.vstack(scores), np.concatenate(distances), np.array([r[-1] for r in rows])


def train(data):
    torch.manual_seed(521)
    torch.set_num_threads(3)
    valid = data["validation"]
    vision, vs = fit_branch(data["train"], valid, "vision")
    cnn, cs = fit_branch(data["train"], valid, "cnn")
    state = {k: v.detach().numpy() for net in (vision, cnn) for k, v in net.state_dict().items()}
    state["position"] = backbone()["pos"].numpy().copy()
    raw = save(state)
    params = dict(
        version="image-v5",
        encoder=model.DIGESTS["model.safetensors"],
        parent=v5_model.parent_digest(),
        threshold=0.5,
        margin=0.12,
        distance=2.0,
        head=base64.b64encode(raw).decode(),
        digest=hashlib.sha256(raw).hexdigest(),
    )
    state = v5_model.unpack({**params, "mix": [1.0, 1.0, 1.0]})
    s, d, old = signals(valid, state)
    y = np.array([r[2] for r in valid])
    src = np.array([r[3] for r in valid])
    with torch.no_grad():
        for i, net in enumerate((vision, cnn)):
            z = torch.from_numpy(np.stack([r[i] for r in valid[:64]])).float()
            np.testing.assert_allclose(net(z).numpy(), s[:64, i], atol=2e-5, rtol=1e-5)
    # Normalize branch scales on validation before choosing blend weights.
    base = np.clip(old, 1e-6, 1 - 1e-6)
    scores = np.column_stack([s, np.log(base / (1 - base))])
    scales = 3 / np.maximum(scores.std(0), 0.1)
    options = []
    for vi in range(1, 9):
        for cn in range(1, 10 - vi):
            share = np.array([vi, cn, 10 - vi - cn]) / 10
            mix = share * scales
            options.append((objective(y, src, scores @ mix), mix, share))
    best, mix, share = max(options, key=lambda x: x[0])
    params.update(mix=mix.tolist(), distance=float(np.quantile(d, 0.995)))
    cal = data["calibration"]
    s, d, old = signals(cal, state)
    cy = np.array([r[2] for r in cal])
    prob, _ = v5_model.decide(s, d, old, params)
    neg = np.sort(prob[cy == 0])[::-1]
    if len(neg) < 600:
        raise ValueError("Insufficient negatives")
    params["threshold"] = max(0.5, float(neg[int(0.005 * len(neg))]) + 1e-6)
    v5_model.unpack(params)
    _, skip = v5_model.decide(s, d, old, params)
    flags = (prob >= params["threshold"]) & ~skip
    fit = dict(
        vision=vs,
        cnn=cs,
        adapter_norm=float((vision.up.weight @ vision.down.weight).detach().norm()),
        validation_auc=best,
        shares=share.tolist(),
        threshold=params["threshold"],
        distance=params["distance"],
        margin=params["margin"],
        calibration=dict(
            controls=len(neg),
            false_alarms=int(flags[cy == 0].sum()),
            positives=int(cy.sum()),
            tp=int(flags[cy == 1].sum()),
            abstained=int(skip.sum()),
        ),
    )
    return params, fit


def main(previous, cache):
    data, coverage = dataset(previous, cache)
    params, fit = train(data)
    HEAD.write_text(json.dumps(params, separators=(",", ":")) + "\n")
    report = dict(
        fit=fit,
        coverage=coverage,
        development_sha256=development_digest(data),
        sha256=hashlib.sha256(HEAD.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        splits={},
    )
    for name, rows in data.items():
        report["splits"][name] = dict(
            views=dict(Counter(r[5] for r in rows)),
            sources=dict(Counter(str(r[3]) + "-" + str(r[2]) for r in rows if r[5] == "original")),
        )
    (ROOT / "ml/v5_fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(fit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("previous", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    main(args.previous, args.cache)
