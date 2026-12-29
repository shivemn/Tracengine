"""Offline provenance checks and reference-based, overlap-aware image comparison."""

import base64
import io
import re

import c2pa
import cv2
import numpy as np
from PIL import Image, ImageOps

from . import vision
from .core import clean, report, require
from .detectors import image_features, predict, weights
from .manipulation import inspect_copy_move

cv2.setNumThreads(1)
Image.MAX_IMAGE_PIXELS = 24_000_000
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}


def credentials(data, fmt):
    """Read original bytes. Keep signer trust distinct from action assertions."""
    settings = {
        "verify": {"verify_trust": True, "remote_manifest_fetch": False, "ocsp_fetch": False}
    }
    try:
        with c2pa.Context.from_dict(settings) as ctx:
            reader = c2pa.Reader.try_create("image/" + fmt.lower(), io.BytesIO(data), context=ctx)
            if reader is None:
                return "Absent", []
            with reader:
                state = reader.get_validation_state()
                manifest = reader.get_active_manifest() or {}
                actions = []
                for a in manifest.get("assertions", []):
                    if a.get("label", "").startswith("c2pa.actions"):
                        for entry in a["data"]["actions"][:20]:
                            typ = entry.get("digitalSourceType", "").rsplit("/", 1)[-1]
                            actions.append(
                                clean(entry.get("action", "")) + (" · " + clean(typ) if typ else "")
                            )
                return {
                    "Valid": "Valid, signer untrusted",
                    "Trusted": "Trusted",
                    "Invalid": "Invalid",
                }.get(state, "Unverified"), actions[:20]
    except (c2pa.C2paError, TypeError, KeyError, ValueError, AttributeError):
        return "Unreadable", []


def decode(name, data):
    ext = name.lower().rsplit(".", 1)[-1]
    with Image.open(io.BytesIO(data), formats=list(set(FORMATS.values()))) as im:
        require(im.format == FORMATS.get("." + ext), "Image type and extension must match.")
        require(
            im.width * im.height <= 24_000_000 and min(im.size) >= 8 and max(im.size) <= 16000,
            "Use a still image up to 24 MP and 16,000 pixels per side.",
        )
        require(getattr(im, "n_frames", 1) == 1, "Animated files are not supported.")
        fmt = im.format
        size = im.size
        tags = im.getexif()
        software = clean(tags.get(305) or im.info.get("Software") or "")
        markers = []
        for k, v in im.info.items():
            if isinstance(v, str) and (
                k.lower() in ("parameters", "workflow", "prompt")
                or re.search(
                    r"trainedAlgorithmicMedia|stable diffusion|midjourney|comfyui|dall-e",
                    v[:20000],
                    re.I,
                )
            ):
                markers.append(clean(k, 35))
        im = ImageOps.exif_transpose(im)
        im.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        rgba = im.convert("RGBA")
        white = Image.new("RGB", rgba.size, "white")
        white.paste(rgba, mask=rgba.getchannel("A"))
        return np.asarray(white), fmt, size, software, markers


def preview(array):
    buffer = io.BytesIO()
    im = Image.fromarray(array)
    im.thumbnail((1000, 850))
    im.save(buffer, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def align(ref, img):
    """Prefer same framing. Estimate a similarity transform for cropped/rotated copies."""
    h, w = img.shape[:2]
    rh, rw = ref.shape[:2]
    a, b = gray(ref), gray(img)
    if abs((rw / rh) / (w / h) - 1) < 0.005:
        direct = cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA)
        delta = cv2.absdiff(gray(direct), b)
        if np.array_equal(direct, img) or (
            (delta <= 12).mean() > 0.82
            and (
                np.mean(np.all(direct == img, axis=2)) > 0.8
                or (
                    np.std(b) > 2
                    and np.std(gray(direct)) > 2
                    and cv2.matchTemplate(b, gray(direct), cv2.TM_CCOEFF_NORMED)[0, 0] > 0.80
                )
            )
        ):
            return direct, np.ones((h, w), bool), "Same framing"
    detector = cv2.ORB_create(nfeatures=3500)
    ka, da = detector.detectAndCompute(a, None)
    kb, db = detector.detectAndCompute(b, None)
    if da is None or db is None or min(len(da), len(db)) < 15:
        return None
    matches = [
        m
        for m, n in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
        if m.distance < 0.72 * n.distance
    ]
    if len(matches) < 15:
        return None
    src = np.float32([ka[m.queryIdx].pt for m in matches])
    dst = np.float32([kb[m.trainIdx].pt for m in matches])
    matrix, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5
    )
    if matrix is None or inliers.sum() < 12 or inliers.mean() < 0.5:
        return None
    support = cv2.contourArea(cv2.convexHull(dst[inliers.ravel().astype(bool)]))
    if support < 0.08 * w * h:
        return None
    warped = cv2.warpAffine(ref, matrix, (w, h))
    mask = cv2.warpAffine(np.ones((rh, rw), np.uint8) * 255, matrix, (w, h)) == 255
    if mask.mean() < 0.3 or np.median(cv2.absdiff(gray(warped), b)[mask]) > 24:
        return None
    return warped, mask, "Feature alignment"


def compare(ref, img, threshold=26):
    result = align(ref, img)
    if result is None:
        return None
    base, mask, method = result

    def blur(x):
        return cv2.GaussianBlur(x, (3, 3), 0.7)

    changed = (cv2.absdiff(blur(base), blur(img)).max(axis=2) > threshold) & mask
    overlay = img.copy()
    overlay[changed] = [244, 49, 83]
    overlay[~mask] //= 3
    base[~mask] = 0
    pixels = int(changed.sum())
    area = int(mask.sum())
    return (
        dict(
            method=method,
            threshold=threshold,
            changed=pixels,
            assessed=area,
            total=int(mask.size),
            percent=round(100 * pixels / area, 3),
            coverage=round(100 * area / mask.size, 2),
        ),
        base,
        overlay,
    )


def assess_image(img, report, detector="v2"):
    """No network in a scan. Missing native encoder supports the legacy scorer only."""
    if detector not in ("v2", "v3", "v4", "v5", "v6", "v6.1"):
        raise ValueError("Unknown image detector")
    base = image_features(img)
    label = "Tracengine image model"
    if base is None:
        report["findings"].append(
            [
                label,
                "Skipped. Input too small, flat, low contrast or outside supported proportions.",
            ]
        )
        return
    if detector in ("v3", "v4", "v5", "v6", "v6.1"):
        try:
            if detector == "v6.1":
                from .v61_model import score as score_image
            elif detector == "v6":
                from .v6_model import score as score_image
            elif detector == "v5":
                from .v5_model import score as score_image
            elif detector == "v4":
                from .v4_model import score as score_image
            else:
                from .dino_cpu import score as score_image

            params = weights("image", detector)
            score = score_image(img)
            if score is None:
                report["image_probe"] = {
                    "model": params["version"],
                    "status": "abstained",
                    "score": None,
                    "flag": None,
                    "threshold": params["threshold"],
                }
                report["findings"].append(
                    [
                        label,
                        (
                            f"image-{detector} abstained. The score was too close to the review threshold. Origin remains unresolved."
                            if detector in ("v6", "v6.1")
                            else "image-v5 abstained. The image falls outside familiar examples or too close to the review threshold. Origin remains unresolved."
                        ),
                    ]
                )
                report["limits"].append(
                    "No score was issued. Check provenance or request the original photo."
                )
                return
            flag = score >= params["threshold"]
        except (OSError, ImportError, IndexError, KeyError, TypeError, ValueError, RuntimeError):
            report["findings"].append(
                [
                    label,
                    f"Image {detector} unavailable. Check the local encoder, adapter and CPU dependencies.",
                ]
            )
            return
    elif not vision.FILE.is_file():
        params = weights("image")
        vector = base
        report["limits"].append("The v2 encoder is absent. This scan used the older v1 model.")
    else:
        try:
            params = weights("image", "v2")
            if params["encoder_sha256"] != vision.DIGEST:
                raise ValueError("Mismatched image model")
            vector = np.concatenate((base, vision.embedding(img)))
        except (ImportError, OSError, KeyError, ValueError):
            report["findings"].append(
                [label, "Unavailable. Check the v2 encoder and model installation."]
            )
            return
    if detector == "v2":
        score, flag = predict(params, vector)
    report["image_probe"] = {
        "model": params["version"],
        "score": score,
        "threshold": params["threshold"],
        "flag": flag,
    }
    if detector in ("v5", "v6", "v6.1"):
        report["image_probe"]["status"] = "scored"
    if detector == "v6.1":
        report["limits"].append(
            "Noncommercial research only. V6.1 missed 43% of AI images and flagged 44 of 259 real WildFake photos in testing. Verify the original source."
        )
    if detector == "v6":
        report["limits"].append(
            "Research preview. V6 flagged 248 of 259 real WildFake photos. It also missed many compressed AI images. Verify the original source."
        )
    if detector == "v5":
        report["limits"].append(
            "Research preview. V5 missed nearly half of AI images in testing and flagged 2 of 37 professionally edited photos. Check the original and its source before acting."
        )
    if detector == "v4":
        report["limits"].append(
            "V4 missed many compressed images and falsely flagged 11 of 188 real photos in the Synthbuster Plus benchmark. Check the original and its provenance before acting."
        )
    outcome = "Review suggested" if flag else "Inconclusive"
    report["findings"].append(
        [
            label,
            f"{outcome}. {params['version']} score {score:.4f} on a 0–1 scale. Review threshold {params['threshold']:.4f}.",
        ]
    )
    report["limits"].append(
        "The score is uncalibrated. This photo model can miss generated images and flag real ones. It cannot measure AI usage or verify authenticity."
    )


def analyze(name, data, reference=None, threshold=26, model=False, estimate=False, detector="v2"):
    img, fmt, (w, h), software, markers = decode(name, data)
    state, actions = credentials(data, fmt)
    r = report(
        "image",
        "Image inspected",
        "Check the recorded history and compare a reference to locate visible edits.",
    )
    r["metrics"] = [["Resolution", f"{w} × {h}"], ["Format", fmt], ["C2PA", state]]
    r["findings"].append(
        [
            "Content credentials",
            "Recorded actions: " + ", ".join(actions)
            if actions
            else "No readable actions. Missing credentials cannot establish origin.",
        ]
    )
    if actions:
        r["limits"].append(
            "These are claims from the file. Check signer trust and scope. A signed export does not establish the full creation history."
        )
    r["findings"].append(["Editing software", software or "No software tag found."])
    if markers:
        r["findings"].append(
            [
                "Possible generation metadata",
                ", ".join(markers[:6]) + " fields contain possible workflow clues.",
            ]
        )
    r["limits"].append(
        "Ordinary metadata can be changed or removed. No software tag or model score proves authorship."
    )
    r["previews"] = [["Submitted", preview(img)]]
    if estimate:
        assess_image(img, r, detector)
    if reference is None:
        evidence, overlay = inspect_copy_move(img)
        r["copy_move"] = evidence
        if overlay is not None:
            r["previews"].insert(0, ["Repeated regions", preview(overlay)])
            r["title"] = "Repeated texture found"
            r["summary"] = (
                "Review both marked regions. Similar patches may result from a copy or natural repetition."
            )
            note = f"{evidence['matched_points']} matching points support a shared offset. The boxes cannot establish which region came first."
        elif evidence["status"] == "insufficient detail":
            note = "Inconclusive. Too little distinctive detail to test for duplicated regions."
        else:
            note = "No strong matching patches found. Small, rotated or rescaled copies and other edits may go undetected."
        r["findings"].append(["Copy-move check", note])
    if model:
        from .model import classify

        r["findings"].append(["Experimental AI classifier", classify(img)])
    if reference:
        ref = decode(*reference)[0]
        pair = compare(ref, img, threshold)
        if pair is None:
            r.update(
                title="Alignment inconclusive",
                summary="The copies could not be reliably matched. No change percentage is available.",
            )
            r["previews"].append(["Reference", preview(ref)])
        else:
            v, base, overlay = pair
            r["comparison"] = v
            r.update(
                title="Visible differences" if v["changed"] else "No differences above tolerance",
                summary=f"{v['changed']:,} of {v['assessed']:,} overlapping analysis pixels exceed tolerance {threshold}/255.",
            )
            r["metrics"] = [
                ["Changed area", str(v["percent"]) + "%"],
                ["Overlap", str(v["coverage"]) + "%"],
                ["C2PA", state],
            ]
            r["previews"] = [
                ["Differences", preview(overlay)],
                ["Submitted", preview(img)],
                ["Aligned reference", preview(base)],
            ]
            r["findings"].insert(
                0,
                [
                    v["method"],
                    f"{fmt} · {w} × {h}. Red marks differences. Darkened areas lack a match.",
                ],
            )
            r["limits"].append(
                "Differences may reflect compression or registration. Counts use blurred RGB previews up to 1,800 px on white. Changed area is not an AI percentage."
            )
    return r
