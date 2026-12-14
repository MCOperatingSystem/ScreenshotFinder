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
            min_verify: float = 0.6, min_pixels: int = 64, only_faces: tuple | None = None) -> Rebuild:
    """`blocks`: {(x, y, z): "minecraft:stone" or ("minecraft:grass_block", "snowy=false")}.

    Positions may be relative; the solver works on offsets from `origin`.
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

    faces = visible_faces(cam, blocks)
    if only_faces:
        faces = [f for f in faces if f[1] in only_faces]
    # Draw once with a flat colour to learn which pixels each face owns.
    _, ids = render(cam, faces, lambda p, f: np.ones((1, 1, 3), dtype=np.float32))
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
        guess = classify_face(img, corners, patches)
        if not guess.informative:
            continue
        variant = guess.best[0]
        chosen[(pos, face)] = patches[variant]
        # Verify: draw only this face with the chosen variant and compare its pixels.
        drawn, _ = render(cam, [(pos, face)], lambda p, f: patches[variant])
        score = compare(drawn, img, owned)
        ok = guess.margin >= min_margin and score >= min_verify
        out.faces.append(FaceResult(pos, face, name, guess.best, guess.margin, score, ok))
        if ok:
            out.textures.append({
                "dx": pos[0] - origin[0], "dy": pos[1] - origin[1], "dz": pos[2] - origin[2],
                "weights": t["weights"], "allowed": guess.best, "label": f"{name} {face}",
            })
    out.chosen = chosen
    if chosen:
        drawn, ids2 = render(cam, list(chosen), lambda p, f: chosen[(p, f)])
        out.verify_score = compare(drawn, img, ids2 >= 0)
    return out
