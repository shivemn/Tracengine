"""Score the fixed v5 release candidate and v4 baseline on identical inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from evaluate_v3 import wilson
from evaluate_v4 import SETS
from train_v5 import HEAD, ROOT, dataset, development_digest, signals, v5_model, weights

NEW = ["fresh", "realvis", "dped_camera", "dped_kvadra", "five", "phone", "dslr", "dresden_other"]
GROUPS = {**SETS, **{k: [k] for k in NEW}}


def metrics(y, flagged, skip):
    if np.any(skip & flagged):
        raise ValueError("An abstention cannot be a flag")
    counts = dict(abstained=int(skip.sum()), coverage=round(float((~skip).mean()), 6))
    for label, total, hits, rate in [
        (1, "positives", "tp", "recall"),
        (0, "negatives", "fp", "fpr"),
    ]:
        group = y == label
        n = int(group.sum())
        scored = int((~skip & group).sum())
        k = int((flagged & group).sum())
        counts[total] = n
        counts["scored_" + total] = scored
        counts[hits] = k
        counts[rate] = round(k / n, 6) if n else None
        counts[rate + "_wilson95"] = wilson(k, n) if n else None
        counts["conditional_" + rate] = round(k / scored, 6) if scored else None
        counts["conditional_" + rate + "_wilson95"] = wilson(k, scored) if scored else None
    return counts


def passes(stats):
    pos, neg = stats["positives"], stats["negatives"]
    return (
        pos + neg > 0
        and stats["abstained"] * 10 <= pos + neg
        and stats["tp"] * 10 >= 7 * pos
        and (neg == 0 or stats["fp"] * 100 < stats["scored_negatives"])
    )


def evaluate(previous, cache):
    data, coverage = dataset(previous, cache, include_tests=True)
    params = weights("image", "v5")
    state = v5_model.unpack(params)
    digest = hashlib.sha256(HEAD.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    fit = json.loads((ROOT / "ml/v5_fit.json").read_text())
    if digest != fit["sha256"] or development_digest(data) != fit["development_sha256"]:
        raise ValueError("Model or evaluation inputs changed after training")
    cutoff = weights("image", "v4")["threshold"]
    records = {}
    for members in GROUPS.values():
        for name in members:
            rows = data[name]
            raw, dist, old = signals(rows, state)
            prob, skip = v5_model.decide(raw, dist, old, params)
            records[name] = [
                (r[2], r[3], r[4], r[5], a, b, c)
                for r, a, b, c in zip(
                    rows, old >= cutoff, (prob >= params["threshold"]) & ~skip, skip, strict=True
                )
            ]

    def compare(rows):
        if not rows:
            raise ValueError("Empty evaluation set")
        y, _, _, _, old, new, skip = map(np.asarray, zip(*rows, strict=True))
        return dict(v4=metrics(y, old, np.zeros_like(skip)), v5=metrics(y, new, skip))

    def selected(parts, kind="original"):
        return [r for p in parts for r in records[p] if r[3] == kind]

    sets = {k: compare(selected(parts)) for k, parts in GROUPS.items()}
    failed = [name for name, pair in sets.items() if not passes(pair["v5"])]
    sets["prior_originals"] = compare(selected([g for groups in SETS.values() for g in groups]))
    sets["new_originals"] = compare(selected(NEW))
    sets["all_originals"] = compare(selected(records))
    sb = selected(["synthbuster"])
    sources = {s: compare([r for r in sb if r[1] == s]) for s in sorted({r[1] for r in sb})}
    stress = {}
    for name, parts in SETS.items():
        originals = {r[2]: r for r in selected(parts)}
        for kind in ("jpeg", "resize", "crop", "screen"):
            alt = selected(parts, kind)
            if not alt:
                continue
            base = [originals[r[2]] for r in alt]
            if len(set(r[2] for r in alt)) != len(alt) or any(
                a[:3] != b[:3] for a, b in zip(base, alt, strict=True)
            ):
                raise ValueError("Unpaired transformed example")
            stress[name + "_" + kind] = dict(original=compare(base), transformed=compare(alt))
    if len(stress) != 6:
        raise ValueError("Missing transformation benchmark")
    report = dict(
        model_sha256=digest,
        coverage=coverage,
        sets=sets,
        required=list(GROUPS),
        failed=failed,
        meets_target=not failed,
        synthbuster_sources=sources,
        stress=stress,
    )
    (ROOT / "ml/image_v5_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(sets["all_originals"], indent=2), failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("previous", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    evaluate(args.previous, args.cache)
