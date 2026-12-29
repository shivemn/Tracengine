"""Score both frozen models on the same deduplicated originals and matched views."""

import argparse
import json
from pathlib import Path

from evaluate_v5 import passes
from evaluate_v6 import GROUPS as PRIOR
from evaluate_v6 import summarize
from tracengine import v6_model, v61_model
from tracengine.detectors import weights
from train_v61 import FIT, HEAD, ROOT, development_hash, digest, load_data, unpack
from v6_extract import LEGACY
from v61_extract import CAM, EDITS, NEW

GROUPS = {k: PRIOR[k] for k in ("julienlucas", "rawal", "synthbuster", "coco")}
GROUPS.update(
    wildfake=["wild"],
    genimage_sd15=["sd15"],
    nano_open=["nano", "oie"],
    flux=["flux"],
    flux_coco=["flux_coco"],
    dresden=CAM,
    fivek=EDITS,
    phones=["phones"],
)


def paired(rows, view):
    original = {r[2]: r for r in rows if r[3] == "original"}
    changed = [r for r in rows if r[3] == view]
    matching = [original[r[2]] for r in changed]
    if len(set(r[2] for r in changed)) != len(changed) or any(
        a[:3] != b[:3] for a, b in zip(changed, matching, strict=True)
    ):
        raise ValueError("Invalid pair")
    return dict(original=summarize(matching), transformed=summarize(changed))


def evaluate(data, version, model):
    params = weights("image", version)
    state = model.unpack(params)
    results = {}
    for name in LEGACY + NEW:
        if not data[name]:
            results[name] = []
            continue
        x, y, src, key, kind = unpack(data[name])
        p, skip = v6_model.decide(model.parts(x, state) @ state["mix"], params)
        results[name] = list(
            zip(y, src, key, kind, (p >= params["threshold"]) & ~skip, skip, strict=True)
        )

    def rows(names, original=True):
        return [r for k in names for r in results[k] if not original or r[3] == "original"]

    sets = {k: summarize(rows(names)) if rows(names) else None for k, names in GROUPS.items()}
    failed = [k for k, m in sets.items() if m is None or not passes(m)]
    for k, names in [("legacy", LEGACY), ("additional", NEW), ("all", LEGACY + NEW)]:
        sets[k] = summarize(rows(names))
    stress = {
        k: paired(rows(names, False), "shared")
        for k, names in GROUPS.items()
        if any(r[3] == "shared" for r in rows(names, False))
    }
    stress["all"] = paired(rows(LEGACY + NEW, False), "shared")
    screen = paired(rows(LEGACY, False), "screen")
    sources = {}
    for group in ("synthbuster", "wildfake", "phones", "dresden"):
        cell = rows(GROUPS[group])
        sources[group] = {
            src: summarize([r for r in cell if r[1] == src]) for src in sorted({r[1] for r in cell})
        }
    return dict(
        threshold=params["threshold"],
        failed=failed,
        meets_target=not failed,
        sets=sets,
        jpeg=stress,
        browser=screen,
        sources=sources,
    )


def run(folder):
    fit = json.loads(FIT.read_text())
    data, coverage = load_data(folder, tests=True)
    if digest(HEAD) != fit["sha256"] or development_hash(data) != fit["development_sha256"]:
        raise ValueError("Model or development inputs changed")
    report = dict(
        sha256=digest(HEAD),
        parent_sha256=v61_model.parent_digest(),
        required=list(GROUPS),
        coverage={k: coverage[k] for k in LEGACY + NEW + ["test_screen", "control_screen"]},
    )
    for version, model in [("v6", v6_model), ("v6.1", v61_model)]:
        result = report[version] = evaluate(data, version, model)
        print(version, "Failed", result["failed"])
        for k, r in result["sets"].items():
            if r is None:
                print(k, "No retained inputs")
                continue
            print(
                k,
                r["tp"],
                r["positives"],
                r["recall"],
                r["fp"],
                r["negatives"],
                r["fpr"],
                r["abstained"],
            )
    (ROOT / "ml/image_v61_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    run(parser.parse_args().cache)
