"""V6 local texture at the native and half-resolution pixel grids."""

import cv2
import numpy as np


def regions(rgb):
    h, w = rgb.shape[:2]
    edge = min(256, h, w) // 16 * 16
    # Keep the 8-pixel grid aligned. Sample the center and four off-axis tiles.
    i, j = (h - edge) // 16 * 8, (w - edge) // 16 * 8
    center = rgb[i : i + edge, j : j + edge]
    tiles = []
    for a, b in [(1, 1), (1, 5), (5, 1), (5, 5)]:
        i, j = (h - 128) * a // 48 * 8, (w - 128) * b // 48 * 8
        tiles.append(rgb[i : i + 128, j : j + 128])
    half = cv2.resize(rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    n = min(256, *half.shape[:2]) // 16 * 16
    i, j = (h // 2 - n) // 16 * 8, (w // 2 - n) // 16 * 8
    return center, np.concatenate(tiles, axis=0), half[i : i + n, j : j + n]


def statistics(tile):
    # Only differences internal to an 8x8 block enter the phase/energy estimates.
    h, w = tile.shape[:2]
    p = tile.astype(np.float32)
    lum = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
    chroma = p[:, :, 0] + p[:, :, 2] - 2 * p[:, :, 1]
    values = []
    for plane in (lum, chroma):
        # Mixed second derivative, soft-clipped to limit strong scene edges.
        a = plane.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
        r = a[:, :, 1:, 1:] + a[:, :, :-1, :-1] - a[:, :, 1:, :-1] - a[:, :, :-1, 1:]
        scale = np.abs(r).mean((2, 3))
        values.extend(np.log1p(np.percentile(scale, [2, 10, 25, 50, 75, 90, 98])))
        r = r / (scale[:, :, None, None] + 1.0)
        phase = np.abs(r).mean((0, 1))
        values.extend((phase / (phase.mean() + 1e-4)).ravel())
        # Cross-block correlations at distances where upsampling artifacts recur.
        for x in (r, r.swapaxes(0, 1)):
            for d in (1, 2, 3, 4):
                corr = x[d:] * x[:-d]
                values.extend([corr.mean(), corr.mean((0, 1)).std(), np.abs(corr).mean()])
        hp = cv2.Laplacian(plane, cv2.CV_32F)
        hp = hp / (np.abs(hp) + 4.0)
        spec = cv2.dft(hp, flags=cv2.DFT_COMPLEX_OUTPUT)
        power = cv2.magnitude(spec[:, :, 0], spec[:, :, 1])
        power /= power.mean() + 1e-5
        # Relative strengths and local contrast of the 8x8 frequency lattice.
        bins = power[:: h // 8, :: w // 8]
        bg = cv2.blur(power, (5, 5))[:: h // 8, :: w // 8]
        values.extend(np.log1p(bins).ravel())
        values.extend((bins / (bg + 0.01)).ravel())
        values.extend(
            cv2.resize(power[: h // 2, : w // 2], (8, 8), interpolation=cv2.INTER_AREA).ravel()
        )
    return np.asarray(values, np.float32)


def multiscale(rgb):
    return np.concatenate([statistics(region) for region in regions(rgb)])
