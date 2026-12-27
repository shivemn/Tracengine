"""Fit independent Tracengine probes. See docs/benchmarks.md for data and methodology."""

import argparse
import ast
import hashlib
import json
import sys
from itertools import chain
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "services/api"
sys.path.insert(0, str(API))
from tracengine.detectors import predict, python_features  # noqa: E402


def split(key):
    bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 65 else "tune" if bucket < 80 else "test"


def verify(file, expected):
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Unexpected dataset digest for " + str(file))


def python_rows(folder):
    file = folder / "code.parquet"
    verify(file, "dbb4324d8b7af04d20898ca506d50f2866b028f4b9e2b969ba5dedd85bf34dea")
    seen = set()
    groups = {}
    for row in pq.read_table(file, columns=["task_name", "label", "code", "source"]).to_pylist():
        source = row["code"].replace("\xa0", " ")
        if source.lstrip().startswith("```"):
            source = "\n".join(source.strip().splitlines()[1:]).split("```")[0]
        if len(source) > 64000:
            continue
        try:
            tree = ast.parse(source)
            key = hashlib.sha256(ast.dump(tree).encode()).digest()
        except (ValueError, SyntaxError, RecursionError):
            continue
        features = python_features(source, tree)
        if key in seen or features is None:
            continue
        seen.add(key)
        groups.setdefault((row["source"], row["task_name"]), [[], []])[
            int(row["label"] == "Ai_generated")
        ].append((features, source))
    rng = np.random.default_rng(854)
    for (source, task), classes in sorted(groups.items()):
        take = min(map(len, classes))
        for label, items in enumerate(classes):
            for i in rng.permutation(len(items))[:take]:
                features, original = items[i]
                stage = split(task)
                yield stage, label, features, source
                # Stress the style model with comments removed and spacing canonicalized.
                try:
                    normalized = ast.unparse(ast.parse(original))
                    vector = python_features(normalized, ast.parse(normalized))
                except (ValueError, SyntaxError, RecursionError):
                    continue
                if vector is not None:
                    yield stage + "_normalized", label, vector, source


def metrics(params, data):
    labels = np.array([x[1] for x in data])
    scores = np.array([predict(params, x[2])[0] for x in data])
    flags = scores >= params["threshold"]
    real = labels == 0
    return dict(
        positives=int(labels.sum()),
        negatives=int(real.sum()),
        tp=int(flags[~real].sum()),
        fp=int(flags[real].sum()),
        recall=round(float(flags[~real].mean()), 4),
        fpr=round(float(flags[real].mean()), 4),
        auc=round(float(roc_auc_score(labels, scores)), 4),
    )


def linear_model(x, y):
    scale = StandardScaler().fit(x)
    clf = LogisticRegression(class_weight="balanced", alpha=2.5, max_iter=1500).fit(
        np.clip(scale.transform(x), -6, 6), y
    )
    return dict(
        version="image-v1",
        center=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        coef=clf.coef_[0].tolist(),
        intercept=float(clf.intercept_[0]),
        threshold=1.0,
    )


def boosted_model(kind, x, y):
    image = kind == "image"
    boost = GradientBoostingClassifier(
        n_estimators=160 if image else 110,
        max_depth=3,
        learning_rate=0.09,
        max_features="sqrt" if image else None,
        min_samples_leaf=15,
        random_state=39,
    )
    boost.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
    assert np.isclose(boost.init_.class_prior_[0], 0.5)
    trees = []
    for stage in boost.estimators_:
        t = stage[0].tree_
        trees.append(
            [
                [
                    int(t.feature[i]),
                    float(t.threshold[i]),
                    int(t.children_left[i]),
                    int(t.children_right[i]),
                ]
                if t.children_left[i] >= 0
                else [float(t.value[i, 0, 0] * boost.learning_rate)]
                for i in range(t.node_count)
            ]
        )
    params = dict(version=kind + "-v1", trees=trees, bias=0.0, threshold=1.0)
    np.testing.assert_allclose(
        [predict(params, f)[0] for f in x], boost.predict_proba(x)[:, 1], atol=1e-6
    )
    return params


def train(kind, rows, coverage=None):
    data = list(rows)
    tr = [x for x in data if x[0] == "train"]
    tune = [x for x in data if x[0] == "tune"]
    test = [x for x in data if x[0] == "test"]
    originals = len(tr)
    if kind == "python":
        tr.extend(t for t in data if t[0] == "train_normalized")
    x = np.stack([t[2] for t in tr])
    y = np.array([t[1] for t in tr])
    candidates = {"boosted": boosted_model(kind, x, y)}
    if kind == "image":
        candidates["linear"] = linear_model(x, y)
    validation = {}
    for name, params in candidates.items():
        negatives = [predict(params, t[2])[0] for t in tune if not t[1]]
        params["threshold"] = max(0.5, float(np.quantile(negatives, 0.99, method="higher")))
        validation[name] = metrics(params, tune)
    selected = max(
        validation, key=lambda name: (validation[name]["auc"], validation[name]["recall"])
    )
    params = candidates[selected]
    report = {
        "train": len(tr),
        "tune": len(tune),
        "threshold": params["threshold"],
        "test": metrics(params, test),
    }
    if kind == "image":
        report.update(selected=selected, validation=validation, coverage=coverage)
        report["train_originals"] = sum(t[3] == "original" for t in tr)
        known = {t[2].tobytes() for t in data if t[0] != "holdout"}
        holdout = [t for t in data if t[0] == "holdout"]
        fresh = [t for t in holdout if t[2].tobytes() not in known]
        report["holdout_known_vectors"] = len(holdout) - len(fresh)
        report["holdout"] = metrics(params, fresh)
        report["comparison"] = {}
        for name, candidate in candidates.items():
            report["comparison"][name] = {
                "threshold": candidate["threshold"],
                "test": metrics(candidate, test),
                "external": metrics(candidate, [t for t in data if t[0] == "external"]),
            }
        for stage in ["jpeg", "external"]:
            report[stage] = metrics(params, [t for t in data if t[0] == stage])
    else:
        report["train_originals"] = originals
        report["normalized"] = metrics(params, [t for t in data if t[0] == "test_normalized"])
        report["validation"] = validation["boosted"]
        report["normalized_validation"] = metrics(
            params, [t for t in data if t[0] == "tune_normalized"]
        )
    for name in sorted(set(x[3] for x in test) if kind == "python" else []):
        part = [t for t in test if t[3] == name]
        if len(set(t[1] for t in part)) == 2:
            report[name] = metrics(params, part)
    (API / "tracengine" / f"{kind}_v1.json").write_text(
        json.dumps(params, separators=(",", ":")) + "\n"
    )
    (ROOT / "ml" / f"{kind}_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["python", "image"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.kind == "python":
        train(args.kind, python_rows(args.folder))
    else:
        from image_data import image_rows

        counts = {}

        rows = chain(image_rows(args.folder, counts), image_rows(args.folder, counts, holdout=True))
        train(args.kind, rows, counts)
