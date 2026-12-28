"""Shared feature extraction and data-only, CPU inference. No ML framework at runtime."""

import ast
import json
import math
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np


@cache
def weights(kind, version="v1"):
    return json.loads(
        Path(__file__).with_name(f"{kind}_{version}.json").read_text(encoding="utf-8")
    )


def predict(params, features):
    if "trees" in params:
        features = np.asarray(features, dtype=np.float32).tolist()
        margin = params["bias"]
        for tree in params["trees"]:
            index = 0
            while len(tree[index]) > 1:
                column, threshold, left, right = tree[index]
                index = left if features[column] <= threshold else right
            margin += tree[index][0]
    else:
        x = (np.asarray(features) - params["center"]) / params["scale"]
        margin = float(np.clip(x, -6, 6) @ params["coef"] + params["intercept"])
    score = 1 / (1 + math.exp(-max(-50, min(50, margin))))
    return score, score >= params["threshold"]


def python_features(text, tree):
    """Style and structure only. Never use a literal, disclosure keyword, task or author ID."""
    if len(text) > 64000 or len(text.splitlines()) > 800:
        return None
    lines = [s for s in text.splitlines() if s.strip()]
    n = len(lines)
    if n < 10:
        return None
    nodes = list(ast.walk(tree))
    types = Counter(type(x).__name__ for x in nodes)
    names = [x.id for x in nodes if isinstance(x, ast.Name)]
    if len(nodes) < 45 or not names:
        return None
    sizes = [len(s) for s in lines]
    indents = [len(s) - len(s.lstrip()) for s in lines]
    result = [
        math.log(n),
        len(nodes) / n,
        len(lines) / len(text.splitlines()),
        np.mean(sizes),
        np.std(sizes),
        max(sizes),
        np.mean(indents),
        max(indents),
        sum(i % 4 != 0 for i in indents) / n,
        len(set(names)) / len(names),
        np.mean(list(map(len, names))),
        sum(len(s) == 1 for s in names) / len(names),
        sum("_" in s for s in names) / len(names),
        sum(s.lstrip().startswith("#") for s in lines) / n,
    ]
    for symbol in (" = ", "==", ": ", ", ", " + ", " - ", " * ", " / ", '"', "'", "#", ";", "\t"):
        result.append(text.count(symbol) / n)
    for tag in (
        "If",
        "Return",
        "For",
        "While",
        "ListComp",
        "Dict",
        "Set",
        "Tuple",
        "List",
        "Assign",
        "AugAssign",
        "AnnAssign",
        "Subscript",
        "Slice",
        "BinOp",
        "BoolOp",
        "Compare",
        "Call",
        "Name",
        "Expr",
        "Try",
        "Raise",
        "Assert",
        "Attribute",
        "FunctionDef",
        "Import",
        "ImportFrom",
        "ClassDef",
        "Constant",
        "Lambda",
        "JoinedStr",
        "Break",
        "Continue",
        "GeneratorExp",
        "With",
        "Starred",
        "keyword",
        "arg",
    ):
        result.append(types[tag] / len(nodes))
    return np.asarray(result, dtype=float)


def image_features(rgb):
    """Texture, colour, local residual and frequency statistics from one normalized crop."""
    import cv2

    h, w = rgb.shape[:2]
    side = min(h, w)
    if side < 192 or max(h, w) > side * 3:
        return None
    top, left = (h - side) // 2, (w - side) // 2
    x = cv2.resize(
        rgb[top : top + side, left : left + side], (160, 160), interpolation=cv2.INTER_AREA
    )
    # Suppress small/flat inputs such as poster art and UI screenshots.
    quant = x.reshape(-1, 3).astype(np.int32) // 16
    hist = np.bincount(quant @ np.array([256, 16, 1], dtype=np.int32))
    if hist.max() > 0.32 * hist.sum() or np.count_nonzero(hist) < 48:
        return None
    ycc = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    if ycc[:, :, 0].std() < 10:
        return None
    out = []
    for channel in cv2.split(ycc):
        smooth = cv2.GaussianBlur(channel, (5, 5), 1.2)
        noise = channel - smooth
        grad = np.abs(np.diff(channel, axis=1))
        out.extend([np.log1p(channel.std()), np.log1p(grad.mean()), np.mean(grad == 0)])
        for k in (1, 2, 3, 4, 8):
            out.append(np.mean(noise[:, :-k] * noise[:, k:]) / (0.01 + np.mean(noise**2)))
        for field in (noise, cv2.Laplacian(channel, cv2.CV_32F)):
            energy = np.abs(field)
            out.extend(np.log1p([energy.mean(), energy.std()]))
            local = cv2.resize(energy, (10, 10), interpolation=cv2.INTER_AREA)
            out.extend(np.log1p(np.percentile(local, [10, 50, 90])))
        power = cv2.dct(channel)
        for y in range(0, 160, 32):
            for x0 in range(0, 160, 32):
                cell = power[y : y + 32, x0 : x0 + 32]
                if x0 or y:
                    out.append(np.log1p(np.abs(cell).mean()))
    return np.asarray(out, dtype=float)
