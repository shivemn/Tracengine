"""Native pixel-grid residual statistics for the v4 image detector."""

import cv2
import numpy as np


def texture(rgb):
    h, w = rgb.shape[:2]
    size = min(h, w, 320) // 32 * 32
    if size < 64:
        raise ValueError("Crop too small")
    top, left = (h - size) // 16 * 8, (w - size) // 16 * 8
    tile = rgb[top : top + size, left : left + size]
    gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY).astype(np.float32)
    r, g, b = cv2.split(tile.astype(np.float32))
    values = []
    for plane in (gray, r - g, b - g):
        residual = cv2.Laplacian(plane, cv2.CV_32F)
        flat = np.abs(residual)
        blocks = flat.reshape(size // 16, 16, size // 16, 16).mean((1, 3))
        values.extend(np.log1p(np.percentile(blocks, [1, 5, 10, 25, 50, 75, 90, 95, 99])))
        values.extend([np.log1p(flat.mean()), np.log1p(flat.std())])
        energy = (residual * residual).mean() + 0.01
        # Measure repeated patterns and phase-dependent detail on both axes.
        for a in (residual, residual.T):
            line = np.abs(a).mean(0)
            for k in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16):
                values.append((a[:, k:] * a[:, :-k]).mean() / energy)
            for k in (2, 4, 8, 16, 32):
                phase = line.reshape(-1, k).mean(0) / (line.mean() + 0.01)
                values.extend([phase.std(), phase.min(), phase.max()])
            band = np.abs(np.fft.rfft(line - line.mean())) / (line.sum() + 0.01)
            for chunk in np.array_split(band[1:], 5):
                values.extend((chunk.mean(), chunk.max()))
        # Co-occurrence of neighboring quantized residuals.
        v = np.clip(residual, -3, 3).astype(np.int32) + 3
        for d in (1, 2):
            pairs = np.bincount((v[:, d:] * 7 + v[:, :-d]).ravel(), minlength=49)
            pairs += np.bincount((v[d:] * 7 + v[:-d]).ravel(), minlength=49)
            values.extend(np.sqrt(pairs / pairs.sum()))
    hp = [cv2.Laplacian(ch, cv2.CV_32F) for ch in (r, g, b)]
    for a, b in ((hp[0], hp[1]), (hp[1], hp[2]), (hp[0], hp[2])):
        scale = np.sqrt(((a * a).mean() + 0.01) * ((b * b).mean() + 0.01))
        for shift in (0, 1, 2):
            values.append((a * np.roll(b, shift, axis=1)).mean() / scale)
    return np.array(values, dtype=np.float32)
