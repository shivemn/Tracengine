"""Matched evaluations at fixed cutoffs. No threshold tuning on test examples."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from evaluate_v3 import wilson
from train_v4 import HEAD, ROOT, arrays, dataset, predict, summary, unpack
from v4_extract import weights

SETS = {
    "julienlucas": ["julienlucas"],
    "rawal": ["rawal"],
    "synthbuster": ["synthbuster"],
    "coco": ["coco"],
    "wukong_coco": ["wukong", "coco2"],
    "nano_open_images": ["nano", "oi"],
    "flickr": ["flickr"],
}
ORIGINAL = ["julienlucas", "rawal", "synthbuster", "coco"]
ALL = [name for members in SETS.values() for name in members]


def compare(rows, state, cut):
    x, y, *_ = arrays(rows)
    old = 1 / (1 + np.exp(-np.clip(x[:, -1].astype(np.float64), -40, 40)))
    current = predict(x, state)
    result = {}
    for version, scores, threshold in [
        ("v3", old, weights("image", "v3")["threshold"]),
        ("v4", current, cut),
    ]:
        stats = summary(y, scores, threshold)
        for n, d, k in [("tp", "positives", "recall"), ("fp", "negatives", "fpr")]:
            if stats[d]:
                stats[k + "_wilson95"] = wilson(stats[n], stats[d])
        result[version] = stats
    return result


def passes(stats):
    return (not stats["positives"] or 10 * stats["tp"] >= 7 * stats["positives"]) and 100 * stats[
        "fp"
    ] < stats["negatives"]


def evaluate(cache):
    data, _ = dataset(cache)
    params = weights("image", "v4")
    state = unpack(params)
    digest = hashlib.sha256(HEAD.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    fit = json.loads((ROOT / "ml/v4_fit.json").read_text())
    if digest != fit["model_sha256"]:
        raise ValueError("Adapter changed after fitting")

    def evaluate_rows(rows):
        return compare(rows, state, params["threshold"])

    def originals(members):
        return [row for name in members for row in data[name] if not row[-1]]

    sets = {name: evaluate_rows(originals(names)) for name, names in SETS.items()}
    failed = [k for k, v in sets.items() if not passes(v["v4"])]
    sets["original_four"] = evaluate_rows(originals(ORIGINAL))
    sets["all_originals"] = evaluate_rows(originals(ALL))
    sb = originals(["synthbuster"])
    by_generator = {
        s: evaluate_rows([r for r in sb if r[2] == s]) for s in sorted({r[2] for r in sb})
    }
    stress = {}
    for name, parts in SETS.items():
        alt = [r for g in parts for r in data[g] if r[-1]]
        if not alt:
            continue
        keys = {r[3] for r in alt}
        base = [r for r in originals(parts) if r[3] in keys]
        if [r[3] for r in base] != [r[3] for r in alt]:
            raise ValueError("Unpaired view")
        stress[name] = dict(original=evaluate_rows(base), jpeg=evaluate_rows(alt))
    fresh = {r[3]: r for r in originals(["nano", "oi"])}
    with np.load(cache / "screens.npz") as z:
        pairs = []
        for k, x in zip(z["key"], z["x"], strict=True):
            if k in fresh:
                orig = fresh.pop(k)
                pairs.append((orig, (x, *orig[1:])))
        screenshots = dict(
            selected=int(z["selected"]),
            eligible=len(z["key"]),
            original=evaluate_rows([r[0] for r in pairs]),
            chromium=evaluate_rows([r[1] for r in pairs]),
        )
    report = dict(
        model_sha256=digest,
        sets=sets,
        synthbuster_sources=by_generator,
        compression=stress,
        screenshots=screenshots,
        required=list(SETS),
        failed=failed,
        meets_target=not failed,
    )
    (ROOT / "ml/image_v4_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(sets, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    evaluate(parser.parse_args().cache)
