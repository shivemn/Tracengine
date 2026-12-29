"""Evaluate v6 with its frozen cutoff and a matched two-pass JPEG comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate_v5 import metrics, passes
from tracengine import v5_model
from tracengine.detectors import weights
from train_v6 import FIT, HEAD, ROOT, arrays, development_hash, digest, load_data, v6_model
from v6_extract import HOLD, LEGACY

GROUPS = {
    "julienlucas": ["j0", "j1"],
    "rawal": ["2"],
    "synthbuster": [f"s{i}" for i in range(9)],
    "coco": ["coco"],
    "nano_open": ["nano6", "open6"],
    "realvis": ["rv6"],
    "fivek": ["editcheck"],
    "phone": ["phone"],
    "dresden": [f"cam{i}" for i in range(18, 22)],
    "mobius_afhq": ["mobius", "afhq"],
}
MATCHED = ("julienlucas", "rawal", "synthbuster")


def reference(folder):
    params = weights("image", "v5")
    state = v5_model.unpack(params)
    with np.load(folder / "reference.npz") as file:
        vec, grid, old, keys = (file[k] for k in ("vec", "grid", "old", "key"))
    result = {}
    for i in range(0, len(keys), 64):
        s = slice(i, i + 64)
        raw, dist = v5_model.features(vec[s], grid[s], state)
        prob, skip = v5_model.decide(raw, dist, old[s], params)
        for k, a, b in zip(keys[s], prob >= params["threshold"], skip, strict=True):
            result.setdefault(k, (a and not b, b))
    return result


def summarize(rows, prior=None):
    if not rows:
        raise ValueError("Empty evaluation cell")
    y = np.array([r[0] for r in rows])
    flags, skip = map(
        np.asarray,
        zip(*(r[4:] if prior is None else prior[r[2] + "." + r[3]] for r in rows), strict=True),
    )
    return metrics(y, flags, skip)


def paired(rows, ref=None):
    base = {r[2]: r for r in rows if r[3] == "original"}
    transformed = [r for r in rows if r[3] == "shared"]
    originals = [base[r[2]] for r in transformed]
    if len({r[2] for r in transformed}) != len(transformed) or any(
        a[:3] != b[:3] for a, b in zip(originals, transformed, strict=True)
    ):
        raise ValueError("Invalid pair")
    pair = dict(original=summarize(originals), jpeg=summarize(transformed))
    if ref is not None:
        pair.update(v5_original=summarize(originals, ref), v5_jpeg=summarize(transformed, ref))
    return pair


def run(folder):
    fit = json.loads(FIT.read_text())
    data, coverage = load_data(folder, tests=True)
    if digest(HEAD) != fit["sha256"] or development_hash(data) != fit["development_sha256"]:
        raise ValueError("Check model and development data integrity")
    ref = reference(folder)
    params = weights("image", "v6")
    state = v6_model.unpack(params)
    results = {}
    for name in LEGACY + HOLD:
        x, y, source, key, kind = arrays(data[name])
        p, skip = v6_model.decide(v6_model.parts(x, state) @ state["mix"], params)
        results[name] = list(
            zip(y, source, key, kind, (p >= params["threshold"]) & ~skip, skip, strict=True)
        )

    def rows(names, original=True):
        return [r for k in names for r in results[k] if not original or r[3] == "original"]

    sets = {k: summarize(rows(names)) for k, names in GROUPS.items()}
    failed = [k for k, m in sets.items() if not passes(m)]
    stress = {
        k: paired(rows(names, False), ref if k in MATCHED else None) for k, names in GROUPS.items()
    }
    stress["matched"] = paired(rows([s for k in MATCHED for s in GROUPS[k]], False), ref)
    sets["original_four"] = summarize(rows(LEGACY))
    sets["supplemental"] = summarize(rows(HOLD))
    sets["all"] = summarize(rows(LEGACY + HOLD))
    sb = rows(GROUPS["synthbuster"])
    sources = {
        name: summarize([r for r in sb if r[1] == name]) for name in sorted({r[1] for r in sb})
    }
    report = dict(
        sha256=digest(HEAD),
        required=list(GROUPS),
        failed=failed,
        meets_target=not failed,
        jpeg_failed=[k for k in GROUPS if not passes(stress[k]["jpeg"])],
        sets=sets,
        paired=stress,
        synthbuster_sources=sources,
        coverage={k: coverage[k] for k in LEGACY + HOLD},
    )
    (ROOT / "ml/image_v6_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Failed", failed)
    for k, v in sets.items():
        print(
            k,
            v["tp"],
            v["positives"],
            v["recall"],
            v["fp"],
            v["negatives"],
            v["fpr"],
            v["abstained"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    run(parser.parse_args().cache)
