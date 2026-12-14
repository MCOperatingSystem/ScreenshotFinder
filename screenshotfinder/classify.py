"""Recognises which random variant a block face in a screenshot shows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .variants import equivalence_groups


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 H with dst ~ H @ src for 4+ point pairs (DLT)."""
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    a = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    b = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy


def rectify(img: np.ndarray, corners, size: int = 16, supersample: int = 4) -> np.ndarray:
    """Cuts a face out of an image into a size x size patch.

    `corners` are the image positions of the patch's top-left, top-right,
    bottom-right and bottom-left corners in canonical orientation (see
    variants.py). Each output texel averages supersample^2 samples.
    """
    img = np.asarray(img, dtype=np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    src = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float64)
    H = homography(src, np.asarray(corners, dtype=np.float64))
    n = size * supersample
    g = (np.arange(n) + 0.5) / supersample
    cc, rr = np.meshgrid(g, g)
    pts = np.stack([cc.ravel(), rr.ravel(), np.ones(cc.size)])
    m = H @ pts
    x = (m[0] / m[2]).reshape(n, n) - 0.5
    y = (m[1] / m[2]).reshape(n, n) - 0.5
    s = bilinear(img[..., :3], x, y)
    return s.reshape(size, supersample, size, supersample, 3).mean(axis=(1, 3))


def _lum(p: np.ndarray) -> np.ndarray:
    l = p[..., 0] * 0.299 + p[..., 1] * 0.587 + p[..., 2] * 0.114
    l = l - l.mean()
    n = np.linalg.norm(l)
    return l / n if n > 1e-9 else l


@dataclass
class FaceGuess:
    groups: list[list[int]]   # variant groups that look identical on this face
    scores: list[float]       # correlation per group, best first
    best: list[int]           # variants of the best group
    margin: float             # best score minus runner-up (confidence)
    informative: bool         # False when every variant looks the same here


def classify_patch(patch: np.ndarray, variant_patches: list) -> FaceGuess:
    """Compares a rectified patch against each variant's rendering of the same face.

    Uses brightness-normalised correlation so face shading, biome tint and
    smooth lighting barely matter.
    """
    groups = equivalence_groups(variant_patches)
    q = _lum(patch)
    scored = sorted(
        ((float((q * _lum(variant_patches[g[0]])).sum()), g) for g in groups),
        key=lambda t: -t[0],
    )
    scores = [s for s, _ in scored]
    margin = scores[0] - scores[1] if len(scores) > 1 else 0.0
    return FaceGuess([g for _, g in scored], scores, scored[0][1], margin, len(groups) > 1)


def classify_face(img, corners, variant_patches: list, size: int = 16) -> FaceGuess:
    return classify_patch(rectify(img, corners, size), variant_patches)
