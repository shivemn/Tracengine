"""Fit a CPU classifier on frozen ViT features with disjoint model and threshold selection."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/api"))
from tracengine.detectors import predict, weights  # noqa: E402
from tracengine.vision import DIGEST  # noqa: E402


class Fingerprints:
    """Keep the first of images within six bits of a retained luminance fingerprint."""

    def __init__(self):
        self.buckets = defaultdict(list)

    def accept(self, hexkey):
        value = int(hexkey, 16)
        # At most six changed bits must leave at least one of eight 32-bit chunks intact.
        groups = [(i, hexkey[i : i + 8]) for i in range(0, 64, 8)]
        if any((v ^ value).bit_count() <= 6 for part in groups for v in self.buckets[part]):
            return False
        for part in groups:
            self.buckets[part].append(value)
        return True


def split(key):
    i = int(hashlib.sha256(key.encode()).hexdigest()[:10], 16) % 100
    return "train" if i < 65 else "validation" if i < 80 else "calibration"


def assemble(cache):
    seen = Fingerprints()
    report = {}
    data = defaultdict(list)
    order = (
        ["j0", "j1", "2"]
        + ["s" + str(i) for i in range(9)]
        + ["coco"]
        + ["j" + str(i) for i in range(2, 11)]
        + ["0", "1"]
    )
    for name in order:
        domain = (
            "julienlucas"
            if name.startswith("j")
            else "synthbuster"
            if name.startswith("s")
            else "coco"
            if name == "coco"
            else "rawal"
        )
        fixed = domain if name in ("j0", "j1", "2", "coco") or domain == "synthbuster" else None
        with np.load(cache / (name + ".parquet.npz"), allow_pickle=False) as file:
            keys, y, x, jpeg = [file[k] for k in ["key", "y", "x", "jpeg"]]
            sources = file["source"] if domain == "synthbuster" else [domain] * len(keys)
            stats = report.setdefault(fixed or domain + "_development", Counter())
            stats["input"] += int(file["total"])
            stats["ineligible"] += int(file["total"]) - int((~jpeg).sum())
            keep = False
            for key, label, vec, alt, source in zip(keys, y, x, jpeg, sources, strict=True):
                if not alt:
                    keep = seen.accept(str(key))
                    stats["retained" if keep else "duplicate"] += 1
                if not keep:
                    continue
                stage = fixed or split(str(key))
                if alt and stage != "train":
                    if stage != "julienlucas":
                        continue
                    stage = "jpeg"
                data[stage].append((int(label), vec, str(source), bool(alt)))
    return data, report


def summary(y, scores, cut):
    is_ai = y == 1
    flags = scores >= cut
    tp = int(flags[is_ai].sum())
    fp = int(flags[~is_ai].sum())
    pos = int(is_ai.sum())
    neg = len(y) - pos
    result = dict(positives=pos, negatives=neg, tp=tp, fp=fp)
    if pos:
        result["recall"] = round(tp / pos, 5)
    if neg:
        result["fpr"] = round(fp / neg, 5)
    if pos and neg:
        result.update(
            auc=round(float(roc_auc_score(y, scores)), 5),
            accuracy=round((tp + neg - fp) / len(y), 5),
            balanced_accuracy=round((tp / pos + 1 - fp / neg) / 2, 5),
        )
    return result


def fit(data):
    y, x, source, _ = zip(*data["train"], strict=True)
    scale = StandardScaler()
    z = np.clip(scale.fit_transform(np.array(x)), -6, 6)
    sample_weights = compute_sample_weight(
        "balanced", [s + str(t) for s, t in zip(source, y, strict=True)]
    )
    val = data["validation"]
    vy, vx, vs, _ = map(np.asarray, zip(*val, strict=True))
    vz = np.clip(scale.transform(vx), -6, 6)
    candidates = {}
    results = {}
    # Select by average standardized partial AUC in the first 5% false positive range.
    for alpha in (10, 100, 1000, 10000):
        clf = LogisticRegression(alpha=alpha, max_iter=1000, tol=1e-6).fit(
            z, y, sample_weight=sample_weights
        )
        scores = clf.decision_function(vz)
        partial = [
            float(roc_auc_score(vy[vs == group], scores[vs == group], max_fpr=0.05))
            for group in sorted(set(vs))
        ]
        results[str(alpha)] = round(float(np.mean(partial)), 6)
        candidates[str(alpha)] = clf
    best = max(results, key=results.get)
    clf = candidates[best]
    params = dict(
        version="image-v2",
        encoder_sha256=DIGEST,
        center=scale.mean_.round(9).tolist(),
        scale=scale.scale_.round(9).tolist(),
        coef=clf.coef_[0].round(10).tolist(),
        intercept=float(clf.intercept_[0]),
        threshold=1.0,
    )
    np.testing.assert_allclose(
        [predict(params, v)[0] for v in vx], clf.predict_proba(vz)[:, 1], atol=1e-5
    )
    negatives = [predict(params, v)[0] for label, v, _, _ in data["calibration"] if not label]
    # Limit empirical false alarms to at most 0.75% of calibration negatives, including ties.
    rank = int(len(negatives) * 0.0075)
    params["threshold"] = max(0.5, float(np.nextafter(sorted(negatives, reverse=True)[rank], 1.0)))
    return params, dict(
        validation_partial_auc=results,
        selected_alpha=int(best),
        calibration_negatives=len(negatives),
        threshold=params["threshold"],
    )


def benchmark(cache):
    data, coverage = assemble(cache)
    params, fit_info = fit(data)
    old = weights("image")
    report = dict(coverage=coverage, fit=fit_info, counts={}, splits={})
    for name in [
        "train",
        "validation",
        "calibration",
        "julienlucas",
        "jpeg",
        "rawal",
        "synthbuster",
        "coco",
    ]:
        rows = data[name]
        y, x, sources, aug = map(np.asarray, zip(*rows, strict=True))
        report["counts"][name] = dict(
            rows=len(y), augmented=int(aug.sum()), ai=int(y.sum()), real=int((1 - y).sum())
        )
        if name in ("train", "validation"):
            continue
        results = {}
        for model in [old, params]:
            d = len(model["coef"])
            scores = np.array([predict(model, v[:d])[0] for v in x])
            cut = model["threshold"]
            m = summary(y, scores, cut)
            if name == "synthbuster":
                m["by_source"] = {
                    str(k): summary(y[sources == k], scores[sources == k], cut)
                    for k in sorted(set(sources))
                }
            results[model["version"]] = m
        report["splits"][name] = results
    out = ROOT / "services/api/tracengine/image_v2.json"
    out.write_text(json.dumps(params, separators=(",", ":"), allow_nan=False) + "\n")
    report["model_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    (ROOT / "ml/image_v2_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    benchmark(parser.parse_args().cache)
