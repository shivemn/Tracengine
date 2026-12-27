"""Synthetic copy-move regression on the first 120 external negatives."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/api"))
from tracengine.manipulation import inspect_copy_move  # noqa: E402
from train import verify  # noqa: E402


def check(folder):
    cv2.setNumThreads(1)
    file = folder / "0.parquet"
    verify(
        file, json.loads(Path(__file__).with_name("corpus.json").read_text())[file.name]["sha256"]
    )
    counts = {s: Counter() for s in ("untouched", "copied", "jpeg")}
    batch = next(pq.ParquetFile(file).iter_batches(batch_size=120))
    for row in batch.to_pylist():
        assert row["binary_label"] == 1
        x = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        if min(x.shape[:2]) < 320:
            continue
        x = cv2.resize(x, (480, 400))
        for stage in counts:
            img = x.copy()
            if stage != "untouched":
                img[210:362, 260:412] = img[30:182, 40:192]
                if stage == "jpeg":
                    img = cv2.imdecode(
                        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1],
                        cv2.IMREAD_COLOR,
                    )
            r, _ = inspect_copy_move(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            counts[stage][r["status"]] += 1
            if r["status"] == "candidate" and stage != "untouched":
                a, b = r["regions"]
                if (b[0] - a[0], b[1] - a[1]) == (220, 180):
                    counts[stage]["correct_offset"] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    data = check(parser.parse_args().folder)
    report = json.dumps(data, indent=2) + "\n"
    print(report)
    Path(__file__).with_name("copy_move_benchmark.json").write_text(report)
