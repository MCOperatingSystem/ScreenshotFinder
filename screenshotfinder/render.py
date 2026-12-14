"""Draws a block scene from a camera, used to check a rebuild against the screenshot."""

from __future__ import annotations

import numpy as np

from .classify import homography
from .geometry import Camera, face_corners_image
from .variants import NORMAL

# The game's fixed per-direction shading.
SHADE = {"up": 1.0, "down": 0.5, "north": 0.8, "south": 0.8, "west": 0.6, "east": 0.6}


def visible_faces(cam: Camera, blocks: dict):
    """Faces of `blocks` ({(x,y,z): anything}) that are not hidden by a neighbour and face the camera."""
    out = []
    for pos in blocks:
        for face, n in NORMAL.items():
            nb = (pos[0] + n[0], pos[1] + n[1], pos[2] + n[2])
            if nb in blocks or not cam.faces_camera(pos, face):
                continue
            out.append((pos, face))
    return out


def render(cam: Camera, faces, patch_of, background=(0.5, 0.7, 1.0), return_depth: bool = False):
    """Renders faces with a z-buffer.

    `faces`: list of (block_pos, face). `patch_of(pos, face)` returns the RGB
    patch to draw. Returns the image (H, W, 3) and a face id map (-1 = sky).
    """
    h, w = cam.height, cam.width
    img = np.empty((h, w, 3), dtype=np.float32)
    img[:] = background
    zbuf = np.full((h, w), np.inf, dtype=np.float32)
    ids = np.full((h, w), -1, dtype=np.int32)
    f, _, _ = cam.basis()
    eye = np.array([cam.x, cam.y, cam.z])
    for i, (pos, face) in enumerate(faces):
        corners = face_corners_image(cam, pos, face)
        if corners is None:
            continue
        patch = patch_of(pos, face)
        if patch is None:
            continue
        size = patch.shape[0]
        x0, y0 = np.floor(corners.min(axis=0)).astype(int)
        x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x0 >= x1 or y0 >= y1:
            continue
        src = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float64)
        Hinv = np.linalg.inv(homography(src, corners))
        xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        m = Hinv @ np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
        c = m[0] / m[2]
        r = m[1] / m[2]
        inside = (c >= 0) & (c < size) & (r >= 0) & (r < size) & (m[2] > 0)
        if not inside.any():
            continue
        # Depth along the view direction, from the face plane.
        n = np.array(NORMAL[face], dtype=np.float64)
        p0 = np.asarray(pos, dtype=np.float64) + 0.5 + n * 0.5
        _, rr, uu = cam.basis()
        k = cam.focal
        dirs = (f[:, None] + rr[:, None] * ((xs.ravel() - w / 2) / k) - uu[:, None] * ((ys.ravel() - h / 2) / k))
        denom = n @ dirs
        t = ((p0 - eye) @ n) / np.where(np.abs(denom) < 1e-12, 1e-12, denom)
        yy = ys.ravel()[inside].astype(int)
        xx = xs.ravel()[inside].astype(int)
        tt = t[inside].astype(np.float32)
        closer = tt < zbuf[yy, xx]
        yy, xx, tt = yy[closer], xx[closer], tt[closer]
        ci = np.clip(c[inside][closer].astype(int), 0, size - 1)
        ri = np.clip(r[inside][closer].astype(int), 0, size - 1)
        zbuf[yy, xx] = tt
        img[yy, xx] = patch[ri, ci] * SHADE[face]
        ids[yy, xx] = i
    if return_depth:
        return img, ids, zbuf
    return img, ids


def compare(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Brightness-normalised correlation of two images inside a mask (1 = identical)."""
    if mask.sum() < 4:
        return 0.0
    la = (a[..., :3] @ [0.299, 0.587, 0.114])[mask]
    lb = (b[..., :3] @ [0.299, 0.587, 0.114])[mask]
    la = la - la.mean()
    lb = lb - lb.mean()
    d = np.linalg.norm(la) * np.linalg.norm(lb)
    return float((la * lb).sum() / d) if d > 1e-9 else 0.0
