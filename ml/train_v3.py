"""Train and calibrate without reading test labels into model selection."""

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine import dino  # noqa: E402
from tracengine.v3_model import Adapter, resize_kernel, restore  # noqa: E402
from train_v2 import ROOT, Fingerprints, split, summary  # noqa: E402
from v3_extract import GENERATORS, manifest  # noqa: E402

KNOWN = ["julienlucas", "rawal"]
EVAL = ["julienlucas", "rawal", "synthbuster", "coco", "wukong", "coco2"]
HEAD = ROOT / "services/api/tracengine/image_v3.json"


def legacy_fingerprints(cache, original_tests):
    # Reconstruct v2 development sampling from the full v3 row indices so a
    # clean run needs no historical cache. Preserve v2's deduplication order.
    legacy = copy.deepcopy(original_tests)
    for name in [f"j{i}" for i in range(2, 11)] + ["0", "1"]:
        with np.load(cache / (name + ".npz"), allow_pickle=False) as file:
            n = int(file["total"])
            cap = 610 if name.startswith("j") else 1850
            selected = set(np.random.default_rng(106).choice(n, min(n, cap), replace=False))
            for index, key in zip(file["index"], file["key"], strict=True):
                if index in selected:
                    legacy.accept(str(key))
    return legacy


def dataset(cache):
    data = defaultdict(list)
    counts = {}
    seen = Fingerprints()
    test = ["j0", "j1", "2"] + [f"s{i}" for i in range(9)] + ["coco", "wukong", "coco2"]
    names = [Path(k).stem for k in manifest()]
    legacy = None
    for name in test + [n for n in names if n not in test]:
        if name == "wukong":
            legacy = legacy_fingerprints(cache, seen)
        with np.load(cache / (name + ".npz"), allow_pickle=False) as file:
            rows = file["x"]
            if rows.shape[1] != 5040 or not np.isfinite(rows).all():
                raise ValueError(name)
            counts[name] = dict(input=int(file["total"]), eligible=len(rows), retained=0)
            for key, y, src, vec in zip(file["key"], file["y"], file["source"], rows, strict=True):
                if name in ("wukong", "coco2") and not legacy.accept(str(key)):
                    continue
                if not seen.accept(str(key)):
                    continue
                counts[name]["retained"] += 1
                stage = (
                    ("synthbuster" if name.startswith("s") else str(src))
                    if name in test
                    else split(str(key))
                )
                data[stage].append((vec, int(y), str(src), str(key)))
    return data, counts


def arrays(rows):
    x, y, source, keys = zip(*rows, strict=True)
    return torch.from_numpy(np.stack(x)), np.asarray(y), np.asarray(source), keys


def balance(y, src):
    # Equal total mass by class. Within AI, half for four labeled generators
    # equally and half for two mixed-source collections equally.
    groups = Counter(zip(y, src, strict=True))
    mass = np.array(
        [
            (0.25 if not label else (0.125 if source in KNOWN else 0.0625)) / groups[label, source]
            for label, source in zip(y, src, strict=True)
        ]
    )
    if not np.isclose(mass.sum(), 1):
        raise ValueError("Missing training group")
    return torch.tensor(mass * len(y), dtype=torch.float32)


@torch.no_grad()
def infer(model, x):
    model.eval()
    return torch.cat([model(batch).sigmoid() for batch in x.split(256)]).numpy()


def validation(y, source, values):
    group_scores = []
    for group in KNOWN + list(GENERATORS[:-1]):
        selected = (y == 0) | (source == group)
        group_scores.append(roc_auc_score(y[selected], values[selected], max_fpr=0.05))
    return float(np.mean(group_scores))


def fit(data):
    torch.manual_seed(342)
    torch.set_num_threads(2)
    x, y, src, _ = arrays(data["train"])
    vx, vy, vsrc, _ = arrays(data["validation"])
    wt = balance(y, src)
    target = torch.tensor(y, dtype=torch.float32)
    model = Adapter()
    with torch.no_grad():
        raw = model.features(x)
        model.center.copy_(raw.mean(0))
        model.scale.copy_(raw.std(0, correction=0).clamp_min(1e-5))
    optim = torch.optim.AdamW(
        [
            dict(params=model.readout.parameters(), lr=0.001),
            dict(params=[model.up.weight, model.down.weight], lr=0.0006),
        ],
        weight_decay=0.03,
    )
    history = []
    best = -1
    for epoch in range(24):
        model.train()
        for ix in torch.randperm(len(x)).split(192):
            optim.zero_grad()
            score = model(x[ix])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                score, target[ix], weight=wt[ix]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
        auc = validation(vy, vsrc, infer(model, vx))
        history.append(round(auc, 6))
        if auc > best:
            best = auc
            winner = copy.deepcopy(model)
            chosen = epoch + 1
    cx, cy, csrc, _ = arrays(data["calibration"])
    p = infer(winner, cx)
    negatives = np.sort(p[cy == 0])[::-1]
    threshold = max(0.5, float(np.nextafter(negatives[int(0.005 * len(negatives))], np.float32(1))))
    if threshold >= 1 or np.mean(negatives >= threshold) > 0.005:
        raise ValueError("Could not meet calibration budget below saturation")
    params = dict(
        version="image-v3",
        encoder_sha256=dino.SHA,
        threshold=threshold,
        adapter=winner.export(),
        resize=resize_kernel(),
    )
    np.testing.assert_allclose(infer(restore(params), cx), p, atol=1e-6)
    change = float((winner.up.weight @ winner.down.weight).detach().norm())
    if not change > 0:
        raise ValueError("No transformer adaptation")
    return params, dict(
        validation_partial_auc=history,
        selected_epoch=chosen,
        update_norm=change,
        threshold=threshold,
        calibration=summary(cy, p, threshold),
        calibration_by_source={
            s: summary(cy[csrc == s], p[csrc == s], threshold) for s in sorted(set(csrc))
        },
    )


def main(cache):
    data, coverage = dataset(cache)
    params, metrics = fit(data)
    HEAD.write_text(json.dumps(params, separators=(",", ":")) + "\n")
    report = dict(
        coverage=coverage,
        training=metrics,
        counts={},
        model_sha256=hashlib.sha256(HEAD.read_bytes()).hexdigest(),
    )
    for name, rows in data.items():
        report["counts"][name] = dict(Counter(f"{s}-{y}" for _, y, s, _ in rows))
    (ROOT / "ml/v3_fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    main(parser.parse_args().cache)
