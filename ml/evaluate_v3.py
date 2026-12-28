"""Evaluate once the adapter, review threshold and evaluation protocol are fixed."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine.detectors import weights  # noqa: E402
from train_v3 import EVAL, HEAD, ROOT, arrays, dataset, infer, restore, summary  # noqa: E402


def wilson(k, n):
    z = 1.96
    p = k / n
    factor = 1 + z * z / n
    center = (p + z * z / (2 * n)) / factor
    radius = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / factor
    return [round(max(0, center - radius), 5), round(min(1, center + radius), 5)]


def switches(y, previous, current):
    """Paired counts distinguish newly introduced mistakes from corrected ones."""
    old = previous >= weights("image", "v2")["threshold"]
    new = current >= weights("image", "v3")["threshold"]
    return {
        "new_detections": int(((y == 1) & ~old & new).sum()),
        "lost_detections": int(((y == 1) & old & ~new).sum()),
        "new_false_alarms": int(((y == 0) & ~old & new).sum()),
        "resolved_false_alarms": int(((y == 0) & old & ~new).sum()),
    }


def compare(y, previous, current):
    output = {}
    for version, scores in [("v2", previous), ("v3", current)]:
        cutoff = weights("image", version)["threshold"]
        metrics = summary(y, scores, cutoff)
        for count, den, rate in [("tp", "positives", "recall"), ("fp", "negatives", "fpr")]:
            if metrics[den]:
                metrics[rate + "_wilson95"] = wilson(metrics[count], metrics[den])
        output[version] = metrics
    return output


def evaluate(cache):
    torch.set_num_threads(2)
    data, _ = dataset(cache)
    params = weights("image", "v3")
    model = restore(params)
    fit = json.loads((ROOT / "ml/v3_fit.json").read_text())
    if fit["model_sha256"] != hashlib.sha256(HEAD.read_bytes().replace(b"\r\n", b"\n")).hexdigest():
        raise ValueError("Results do not match the adapter")
    with np.load(cache / "previous.npz") as f:
        baseline = dict(zip(f["key"], f["score"], strict=True))
    report = {
        "model_sha256": fit["model_sha256"],
        "sets": {},
        "paired_changes": {},
        "synthbuster_sources": {},
        "stress": {},
    }
    groups = {}
    fresh = {}
    for group in EVAL:
        x, y, sources, keys = arrays(data[group])
        previous = np.array([baseline[k] for k in keys])
        current = infer(model, x)
        report["sets"][group] = compare(y, previous, current)
        groups[group] = (y, previous, current)
        if group == "synthbuster":
            for source in sorted(set(sources)):
                m = sources == source
                report["synthbuster_sources"][source] = compare(y[m], previous[m], current[m])
        if group in ("wukong", "coco2"):
            fresh.update(dict(zip(keys, y, strict=True)))
    for name, parts in [
        ("original_four", EVAL[:4]),
        ("new_holdout", EVAL[4:]),
        ("all_originals", EVAL),
    ]:
        matched = [np.concatenate(v) for v in zip(*(groups[g] for g in parts), strict=True)]
        report["sets"][name] = compare(*matched)
        report["paired_changes"][name] = switches(*matched)
    with np.load(cache / "stress.npz") as test:
        chosen = []
        labels = []
        for i, k in enumerate(test["key"]):
            if k in fresh:
                chosen.append(i)
                labels.append(fresh.pop(k))
        report["stress_sample"] = {
            "selected": int(test["total"]),
            "all_views_eligible": len(test["key"]),
            "unique_matched": len(chosen),
        }
        for index, mode in enumerate(("original", "chromium", "social")):
            z = torch.from_numpy(test["x"][chosen, index])
            report["stress"][mode] = compare(
                np.array(labels), test["baseline"][chosen, index], infer(model, z)
            )
    targets = [
        report["sets"][name]["v3"] for name in ["new_holdout", "synthbuster", "original_four"]
    ]
    report["meets_target"] = all(
        r["tp"] / r["positives"] >= 0.7 and r["fp"] / r["negatives"] < 0.01 for r in targets
    )
    (ROOT / "ml/image_v3_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["sets"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    evaluate(parser.parse_args().cache)
