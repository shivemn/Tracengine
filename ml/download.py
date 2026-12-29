"""Fetch only the pinned public benchmark files and verify bytes before use."""

import argparse
import json
from pathlib import Path

import requests
from train import verify

CODE = {
    "url": "https://huggingface.co/datasets/serafeimdossas/ai-code-detection/resolve/8ef63892e892c84e6dea2e71456354d7e882aa1b/data/ai_code_detection.parquet",
    "sha256": "dbb4324d8b7af04d20898ca506d50f2866b028f4b9e2b969ba5dedd85bf34dea",
}


def fetch(folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, spec in files.items():
        path = folder / name
        if path.exists():
            verify(path, spec["sha256"])
            continue
        print("Fetching", name, flush=True)
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            with requests.get(spec["url"], stream=True, timeout=90) as response:
                response.raise_for_status()
                with tmp.open("wb") as dest:
                    for chunk in response.iter_content(1024 * 1024):
                        dest.write(chunk)
            verify(tmp, spec["sha256"])
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["image", "python", "v2", "v3", "v4", "v5", "v6", "v61"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.kind == "v61":
        from v61_extract import manifest

        fetch(args.folder, manifest())
        raise SystemExit
    if args.kind == "v6":
        from v6_extract import manifest

        fetch(args.folder, manifest())
        raise SystemExit
    if args.kind in ("v4", "v5"):
        from v4_extract import manifest

        fetch(args.folder, manifest())
        if args.kind == "v5":
            for file in ("v5_sources.json", "v5_devices.json", "v5_dresden.json"):
                fetch(args.folder, json.loads(Path(__file__).with_name(file).read_text()))
        raise SystemExit
    if args.kind == "v3":
        fetch(args.folder, json.loads(Path(__file__).with_name("genimage.json").read_text()))
    if args.kind in ("v2", "v3"):
        fetch(args.folder, json.loads(Path(__file__).with_name("challenge.json").read_text()))
    fetch(
        args.folder,
        {"code.parquet": CODE}
        if args.kind == "python"
        else json.loads(Path(__file__).with_name("corpus.json").read_text()),
    )
