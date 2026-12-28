"""Inputs for the CPU SigLIP adapter and the spatial frequency CNN."""

import cv2
import numpy as np

from .dino import basis


def prepare(rgb):
    # Local Haar subbands and block DCT amplitudes on the unresampled crop.
    h, w = rgb.shape[:2]
    i, j = (h - 192) // 16 * 8, (w - 192) // 16 * 8
    crop = rgb[i : i + 192, j : j + 192]
    lum = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    patch = lum.reshape(24, 8, 24, 8).transpose(0, 2, 1, 3)
    coeff = np.abs(basis() @ patch @ basis().T)
    bands = []
    for y, x in [(0, 0), (0, 4), (4, 0), (4, 4)]:
        block = coeff[:, :, y : y + 4, x : x + 4].copy()
        if not x + y:
            block[:, :, 0, 0] = 0
        bands.extend([block.mean((2, 3)), block.max((2, 3))])
    r, g, b = cv2.split(crop.astype(np.float32))
    for plane in (lum, r - g, b - g):
        a, c = plane[::2], plane[1::2]
        for d in (a - c, a + c):
            detail = np.abs(d[:, ::2] - d[:, 1::2])
            bands.append(detail.reshape(24, 4, 24, 4).mean((1, 3)))
    grid = np.log1p(np.stack(bands))
    return cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA), np.rint(grid * 32).clip(
        0, 255
    ).astype(np.uint8)
