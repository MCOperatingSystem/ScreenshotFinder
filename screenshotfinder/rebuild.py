"""Rebuilds the blocks seen in a screenshot and turns them into solver clues.

Given the camera and which block sits where, every visible face of a block
with random variants is cut out, matched against all variants, and the
choice is checked by drawing the rebuilt scene and comparing it with the
screenshot face by face. Only faces that pass that check become clues.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .assets import Assets
from .classify import classify_face
from .geometry import Camera, face_corners_image
from .render import SHADE, compare, render, visible_faces
from .variants import face_table


@dataclass
class FaceResult:
    pos: tuple
    face: str
    block: str
    allowed: list[int]
    margin: float
    verify: float
    accepted: bool


@dataclass
class Rebuild:
    textures: list[dict] = field(default_factory=list)
    faces: list[FaceResult] = field(default_factory=list)
    origin: tuple = (0, 0, 0)
    verify_score: float = 0.0
    chosen: dict = field(default_factory=dict)   # (pos, face) -> drawn patch of the recognised variant


def rebuild(img: np.ndarray, cam: Camera, blocks: dict, assets: Assets, min_margin: float = 0.05,
            min_verify: float = 0.6, min_pixels: int = 64, only_faces: tuple | None = None,
            occluders: set | None = None, min_texels: int = 48, corners_of: dict | None = None,
            read: dict | None = None) -> Rebuild:
    """`blocks`: {(x, y, z): "minecraft:stone" or ("minecraft:grass_block", "snowy=false")}.

    Positions may be relative; the solver works on offsets from `origin`.
    `occluders`: more solid block positions (say the ground under the tops);
    they only hide parts of faces. `corners_of`: {position: picture corners of its
    top} measured texel by texel (texels.py); used instead of the camera's. Faces cut by the screen edge or partly
    hidden are read from their visible texels (at least `min_texels`).
    """
    img = np.asarray(img, dtype=np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    tables = {}

    def table(spec):
        name, state = (spec, None) if isinstance(spec, str) else spec
        if (name, state) not in tables:
            t = face_table(assets, name, state)
            tables[(name, state)] = next(iter(t.values())) if t else None
        return name, tables[(name, state)]

    solid = dict.fromkeys(occluders or ())
    solid.update(blocks)
    every = visible_faces(cam, solid)
    faces = [f for f in every if f[0] in blocks and (not only_faces or f[1] in only_faces)]
    # Draw once with a flat colour to learn which pixels each face owns (everything else only hides).
    mine = set(faces)
    order = faces + [f for f in every if f not in mine]
    _, ids = render(cam, order, lambda p, f: np.ones((1, 1, 3), dtype=np.float32))
    h, w = ids.shape
    origin = min(blocks)
    out = Rebuild(origin=origin)
    chosen: dict = {}
    for i, (pos, face) in enumerate(faces):
        name, t = table(blocks[pos])
        if t is None:
            continue
        patches = t["faces"][face]
        if all(p is None for p in patches):
            continue
        owned = ids == i
        if owned.sum() < min_pixels:
            continue
        corners = face_corners_image(cam, pos, face)
        if face == "up" and corners_of and pos in corners_of:
            corners = np.asarray(corners_of[pos], dtype=np.float64)
        if corners is None:
            continue
        mask = _visible_texels(corners, ids, i)
        if mask.sum() < min_texels:
            continue
        if face == "up" and read and pos in read:
            best, margin = list(read[pos]), 1.0
        else:
            guess = classify_face(img, corners, patches, mask=mask)
            if not guess.informative:
                continue
            best, margin = guess.best, guess.margin
        variant = best[0]
        chosen[(pos, face)] = patches[variant]
        # Verify: draw only this face with the chosen variant and compare its pixels.
        drawn, _ = render(cam, [(pos, face)], lambda p, f: patches[variant])
        score = compare(drawn, img, owned)
        ok = margin >= min_margin and (score >= min_verify or margin >= 1.0)
        out.faces.append(FaceResult(pos, face, name, best, margin, score, ok))
        if ok:
            out.textures.append({
                "dx": pos[0] - origin[0], "dy": pos[1] - origin[1], "dz": pos[2] - origin[2],
                "weights": t["weights"], "allowed": best, "label": f"{name} {face}",
            })
    out.chosen = chosen
    if chosen:
        # Only the pixels where the chosen faces really show (not hidden behind other ground).
        drawn, _ = render(cam, list(chosen), lambda p, f: chosen[(p, f)])
        shown = np.isin(ids, [order.index(k) for k in chosen])
        out.verify_score = compare(drawn, img, shown)
    return out


def _visible_texels(corners, ids, i, size: int = 16) -> np.ndarray:
    """(size, size) mask of the face's texels whose centre is on screen and owned by face i."""
    from .classify import homography

    h, w = ids.shape
    src = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float64)
    H = homography(src, np.asarray(corners, dtype=np.float64))
    g = np.arange(size) + 0.5
    cc, rr = np.meshgrid(g, g)
    m = H @ np.stack([cc.ravel(), rr.ravel(), np.ones(cc.size)])
    x = np.floor(m[0] / m[2]).astype(int)
    y = np.floor(m[1] / m[2]).astype(int)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (m[2] > 0)
    vis = np.zeros(cc.size, dtype=bool)
    vis[ok] = ids[y[ok], x[ok]] == i
    return vis.reshape(size, size)
