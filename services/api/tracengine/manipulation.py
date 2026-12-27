"""Localize candidate copy-moves using matched texture and a shared translation."""

from collections import defaultdict

import cv2
import numpy as np


def inspect_copy_move(rgb):
    h, w = rgb.shape[:2]
    if min(h, w) < 128:
        return {"status": "insufficient detail"}, None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detector = cv2.ORB_create(nfeatures=2800, fastThreshold=12, edgeThreshold=19)
    points, desc = detector.detectAndCompute(gray, None)
    if desc is None or len(points) < 50:
        return {"status": "insufficient detail"}, None
    votes = defaultdict(list)
    used = set()
    for i, neighbors in enumerate(cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc, desc, k=4)):
        other = [m for m in neighbors if m.trainIdx != i]
        m = other[0]
        if m.distance > 42 or m.distance >= 0.78 * other[1].distance:
            continue
        pair = tuple(sorted((i, m.trainIdx)))
        if pair in used:
            continue
        used.add(pair)
        a, b = sorted([np.rint(points[k].pt).astype(int).tolist() for k in pair])
        dx, dy = b[0] - a[0], b[1] - a[1]
        if max(dx, abs(dy)) >= 40:
            votes[dx, dy].append(a)
    for (dx, dy), support in sorted(votes.items(), key=lambda x: -len(x[1]))[:5]:
        if len(support) < 6 or cv2.contourArea(cv2.convexHull(np.int32(support))) < 160:
            continue
        # Validate the proposed translation on local pixel neighborhoods. Textureless
        # backgrounds cannot establish a match, even if two regions are identical.
        top = max(0, -dy)
        a = gray[top : min(h, h - dy), : w - dx].astype(np.float32)
        b = gray[top + dy : min(h, h + dy), dx:].astype(np.float32)
        local = cv2.blur(a, (11, 11))
        variance = cv2.blur(a * a, (11, 11)) - local * local
        similar = (cv2.blur(cv2.absdiff(a, b), (11, 11)) < 9) & (variance > 140)
        mask = cv2.morphologyEx(
            similar.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)
        )
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            continue
        ids = labels[tuple((np.int32(support) - [0, top]).T[::-1])]
        ids = np.bincount(ids, minlength=n)
        ids[0] = 0
        primary = int(np.argmax(ids))
        if ids[primary] < 5:
            continue
        x, y, rw, rh, area = map(int, stats[primary])
        if area < 1024 or min(rw, rh) < 24 or area > h * w * 0.40:
            continue
        y += top
        boxes = [[x, y, rw, rh], [x + dx, y + dy, rw, rh]]
        overlay = rgb.copy()
        for box in boxes:
            x0, y0, bw, bh = box
            cv2.rectangle(
                overlay, (x0, y0), (x0 + bw - 1, y0 + bh - 1), (255, 52, 91), max(2, w // 350)
            )
        return {
            "status": "candidate",
            "regions": boxes,
            "analysis_size": [w, h],
            "matched_points": int(ids[primary]),
        }, overlay
    return {"status": "no strong match"}, None
