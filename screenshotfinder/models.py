"""Any block model as textured quads, and a small renderer for them.

Used for plants (crossed quads with transparent pixels), which the full-cube
code in variants.py does not cover.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .assets import Assets
from .classify import homography
from .geometry import Camera
from .variants import NORMAL, default_rect, rot_matrix


@dataclass
class Quad:
    corners: np.ndarray    # (4, 3) world points: TL, TR, BR, BL of the texture
    texture: np.ndarray    # RGBA (H, W, 4)
    uv: np.ndarray         # (4, 2) texture pixel coordinates matching the corners
    normal: np.ndarray
    tint: bool


def _corner(face: str, u: float, v: float, f, t) -> np.ndarray:
    return np.array({
        "up": (u, t[1], v),
        "down": (u, f[1], 16 - v),
        "north": (16 - u, 16 - v, f[2]),
        "south": (u, 16 - v, t[2]),
        "west": (f[0], 16 - v, u),
        "east": (t[0], 16 - v, 16 - u),
    }[face], dtype=np.float64)


def _element_rotation(rot: dict | None):
    if not rot:
        return np.eye(3), np.zeros(3), np.ones(3)
    a = math.radians(rot.get("angle", 0))
    c, s = math.cos(a), math.sin(a)
    axis = rot["axis"]
    if axis == "x":
        m = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    elif axis == "y":
        m = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    else:
        m = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    scale = np.ones(3)
    if rot.get("rescale"):
        k = 1 / math.cos(math.radians(45)) if abs(rot.get("angle", 0)) == 45 else 1 / max(abs(c), 1e-6)
        scale = np.array([1.0 if axis == "x" else k, 1.0 if axis == "y" else k, 1.0 if axis == "z" else k])
    return m, np.asarray(rot.get("origin", [8, 8, 8]), dtype=np.float64), scale


_CACHE: dict = {}


def model_quads(assets: Assets, model_name: str, pos, offset=(0.0, 0.0, 0.0), xrot: int = 0, yrot: int = 0) -> list[Quad]:
    """World-space quads of a model placed at block `pos` plus a render offset (blocks)."""
    key = (id(assets), model_name, xrot, yrot)
    if key not in _CACHE:
        _CACHE[key] = _local_quads(assets, model_name, xrot, yrot)
    base = np.asarray(pos, dtype=np.float64) + np.asarray(offset, dtype=np.float64)
    return [Quad(q.corners + base, q.texture, q.uv, q.normal, q.tint) for q in _CACHE[key]]


def _local_quads(assets: Assets, model_name: str, xrot: int, yrot: int) -> list[Quad]:
    model = assets.model(model_name)
    R = rot_matrix(xrot, yrot)
    base = np.zeros(3)
    quads = []
    for el in model["elements"]:
        f, t = el["from"], el["to"]
        m, origin, scale = _element_rotation(el.get("rotation"))
        for face, fd in el.get("faces", {}).items():
            tex_name = assets.resolve_texture(model, fd["texture"])
            if tex_name is None:
                continue
            tex = assets.texture(tex_name)
            th, tw = tex.shape[:2]
            dr = default_rect(face, f, t)
            u1, v1, u2, v2 = dr
            pts = [_corner(face, u, v, f, t) for u, v in ((u1, v1), (u2, v1), (u2, v2), (u1, v2))]
            a1, b1, a2, b2 = fd.get("uv", dr)
            uvs = [(a1, b1), (a2, b1), (a2, b2), (a1, b2)]
            k = int(fd.get("rotation", 0)) // 90 % 4
            uvs = uvs[-k:] + uvs[:-k] if k else uvs   # texture turned clockwise
            world = []
            for p in pts:
                p = m @ ((p - origin) * 1.0) + origin
                p = (p - origin) * scale + origin if el.get("rotation") else p
                p = R @ (p - 8.0) + 8.0
                world.append(base + p / 16.0)
            world = np.array(world)
            n = np.cross(world[1] - world[0], world[3] - world[0])
            n /= np.linalg.norm(n) + 1e-12
            # Face normals point out of the face; fix orientation from the face name.
            want = R @ (m @ np.array(NORMAL[face], dtype=np.float64))
            if n @ want < 0:
                n = -n
            uv = np.array([[u / 16 * tw, v / 16 * th] for u, v in uvs])
            quads.append(Quad(world, tex, uv, n, "tintindex" in fd))
    return quads


def render_quads(cam: Camera, quads: list[Quad], img: np.ndarray, zbuf: np.ndarray, tint=None,
                 mask: np.ndarray | None = None, box=None) -> None:
    """Draws quads into img/zbuf in place (alpha-tested, back faces culled).

    With `box` = (x0, y0, x1, y1) the arrays cover only that part of the picture.
    """
    h, w = cam.height, cam.width
    bx0, by0, bx1, by1 = box if box is not None else (0, 0, w, h)
    eye = np.array([cam.x, cam.y, cam.z])
    f, rr, uu = cam.basis()
    k = cam.focal
    for q in quads:
        if (eye - q.corners[0]) @ q.normal <= 0:
            continue
        px, depth = cam.project(q.corners)
        if (depth <= 0.05).any():
            continue
        x0, y0 = np.floor(px.min(axis=0)).astype(int)
        x1, y1 = np.ceil(px.max(axis=0)).astype(int)
        x0, y0, x1, y1 = max(x0, bx0), max(y0, by0), min(x1, bx1), min(y1, by1)
        if x0 >= x1 or y0 >= y1:
            continue
        Hinv = np.linalg.inv(homography(q.uv, px))
        xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        m = Hinv @ np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
        u = m[0] / m[2]
        v = m[1] / m[2]
        th, tw = q.texture.shape[:2]
        umin, umax = q.uv[:, 0].min(), q.uv[:, 0].max()
        vmin, vmax = q.uv[:, 1].min(), q.uv[:, 1].max()
        inside = (u >= umin) & (u < umax) & (v >= vmin) & (v < vmax)
        if not inside.any():
            continue
        ui = np.clip(u[inside].astype(int), 0, tw - 1)
        vi = np.clip(v[inside].astype(int), 0, th - 1)
        texel = q.texture[vi, ui]
        keep = texel[:, 3] > 0.1
        if not keep.any():
            continue
        dirs = f[:, None] + rr[:, None] * ((xs.ravel()[inside] - w / 2) / k) - uu[:, None] * ((ys.ravel()[inside] - h / 2) / k)
        t = ((q.corners[0] - eye) @ q.normal) / (q.normal @ dirs)
        yy = ys.ravel()[inside].astype(int)[keep] - by0
        xx = xs.ravel()[inside].astype(int)[keep] - bx0
        tt = t[keep].astype(np.float32)
        closer = tt < zbuf[yy, xx]
        yy, xx, tt = yy[closer], xx[closer], tt[closer]
        rgb = texel[keep][closer, :3]
        if q.tint and tint is not None:
            rgb = rgb * tint
        zbuf[yy, xx] = tt
        img[yy, xx] = rgb
        if mask is not None:
            mask[yy, xx] = True
