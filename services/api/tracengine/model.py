"""Optional research probe. No upload ever goes to the model registry."""

import hashlib
import os
import sys
from functools import cache
from pathlib import Path

REPO = "Ateeqq/ai-vs-human-image-detector"
REV = "60e82406916921b823616bee33397baab38af3f0"
DIGESTS = {
    "config.json": "4ae0303aff5c84eaeabc3721ccc931a8b2968ed8e1d1a1285159242bf2a36da0",
    "model.safetensors": "ab0b8cad7462a047ff4e2888cb4f11b1abe568d73ce07a2649a3f1541f73675f",
}
ROOT = Path(os.environ.get("TRACENGINE_MODEL_DIR", "models/siglip"))


def verified(path, expected):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def download():
    from urllib.request import urlopen

    ROOT.mkdir(parents=True, exist_ok=True)
    for name, digest in DIGESTS.items():
        target = ROOT / name
        if target.is_file() and verified(target, digest):
            continue
        temp = target.with_suffix(".part")
        try:
            url = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"
            with urlopen(url, timeout=180) as response, temp.open("wb") as dest:
                while chunk := response.read(1024 * 1024):
                    dest.write(chunk)
                    if dest.tell() > 372_000_000:
                        raise RuntimeError("Unexpected model size")
            if not verified(temp, digest):
                raise RuntimeError("Unexpected model digest")
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)


@cache
def load():
    if not all(verified(ROOT / n, h) for n, h in DIGESTS.items()):
        raise ValueError("Unexpected model files")
    import torch
    from transformers import SiglipForImageClassification

    torch.set_num_threads(2)
    classifier, info = SiglipForImageClassification.from_pretrained(
        ROOT, local_files_only=True, use_safetensors=True, output_loading_info=True
    )
    if info["missing_keys"] or info["mismatched_keys"] or classifier.config.id2label[0] != "ai":
        raise ValueError("Model does not match pinned architecture")
    return classifier.eval()


def score(img):
    import numpy as np
    import torch
    from PIL import Image

    x = Image.fromarray(img).resize((224, 224), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.array(x, dtype=np.float32)).permute(2, 0, 1) / 127.5 - 1
    with torch.inference_mode():
        return float(load()(pixel_values=tensor.unsqueeze(0)).logits.softmax(-1)[0, 0])


def classify(img):
    if min(img.shape[:2]) < 224:
        return "Skipped. Both image dimensions must be at least 224 px."
    # Flat poster art and screenshots are outside our photo use case. This
    # cheap eligibility filter also skips some photos with a large plain field.
    import numpy as np

    pixels = img.reshape(-1, 3)
    sample = pixels[:: max(1, len(pixels) // 40000)].astype(np.uint16) // 16
    counts = np.bincount(sample @ np.array([256, 16, 1], dtype=np.int32))
    if counts.max() / counts.sum() > 0.32 or np.count_nonzero(counts) < 48:
        return "Skipped. Large flat areas or very few colors make the photo model unreliable."
    try:
        value = score(img)
    except (OSError, ValueError, ImportError, RuntimeError):
        return "Unavailable. Check the optional CPU package and pinned weights."
    return (
        f"SigLIP AI-class score {value:.4f} on a 0–1 scale. Experimental, uncalibrated and unsuitable for decisions. "
        "This is neither an AI percentage nor a measure of local edits."
    )


if __name__ == "__main__" and sys.argv[1:] == ["download"]:
    download()
