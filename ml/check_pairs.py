"""Deterministic geometry smoke checks on synthetic patterns, not a photo benchmark."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine.images import compare  # noqa: E402


def check(n=200):
    rng = np.random.default_rng(972)
    errors = []
    false_matches = 0
    for _ in range(n):
        base = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        x, y = rng.integers([10, 10], [180, 140])
        w, h = rng.integers([6, 6], [98, 86])
        submitted = base.copy()
        submitted[y : y + h, x : x + w] = 255
        result = compare(base, submitted)
        if result:
            errors.append(abs(result[0]["percent"] - 100 * w * h / (240 * 320)))
        false_matches += int(
            compare(base, rng.integers(0, 256, base.shape, dtype=np.uint8)) is not None
        )
    return {
        "edited_pairs": n,
        "aligned": len(errors),
        "unrelated_pairs": n,
        "false_matches": false_matches,
        "median_area_error_pp": round(float(np.median(errors)), 4) if errors else None,
    }


if __name__ == "__main__":
    r = check()
    print(json.dumps(r, indent=2))
    if r["aligned"] != 200 or r["false_matches"] or r["median_area_error_pp"] > 2:
        sys.exit(1)
