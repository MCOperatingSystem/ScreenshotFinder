"""How each random model variant of a block looks on each face.

A block such as stone lists several models in its blockstate and the game
picks one per position. We render every face of every variant into a small
patch in a fixed "canonical" orientation, so a face cut out of a screenshot
can be compared against them.

Canonical orientation of a face patch (col, row in 0..16, row going down):

  up:    col = x,      row = z        (seen from above, north at the top)
  down:  col = x,      row = 16 - z
  north: col = 16 - x, row = 16 - y   (seen from outside the block)
  south: col = x,      row = 16 - y
  west:  col = z,      row = 16 - y
  east:  col = 16 - z, row = 16 - y

This is the game's own default UV layout, so an unrotated full cube shows each
texture exactly as it is stored in the PNG.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .assets import Assets

FACES = ("down", "up", "north", "south", "west", "east")
NORMAL = {
    "down": (0, -1, 0),
    "up": (0, 1, 0),
    "north": (0, 0, -1),
    "south": (0, 0, 1),
    "west": (-1, 0, 0),
    "east": (1, 0, 0),
}
FROM_NORMAL = {v: k for k, v in NORMAL.items()}

# Default plains grass/foliage tint, only used when drawing previews.
DEFAULT_TINT = np.array([0x91, 0xBD, 0x59], dtype=np.float32) / 255.0


def face_point(face: str, c: float, r: float) -> np.ndarray:
    """Canonical patch coordinates -> point on the face of a 0..16 cube."""
    if face == "up":
        return np.array([c, 16.0, r])
    if face == "down":
        return np.array([c, 0.0, 16 - r])
    if face == "north":
        return np.array([16 - c, 16 - r, 0.0])
    if face == "south":
        return np.array([c, 16 - r, 16.0])
    if face == "west":
        return np.array([0.0, 16 - r, c])
    return np.array([16.0, 16 - r, 16 - c])


def default_uv(face: str, p) -> tuple[float, float]:
    x, y, z = p
    return {
        "up": (x, z),
        "down": (x, 16 - z),
        "north": (16 - x, 16 - y),
        "south": (x, 16 - y),
        "west": (z, 16 - y),
        "east": (16 - z, 16 - y),
    }[face]


def default_rect(face: str, f, t) -> tuple[float, float, float, float]:
    """The game's automatic UV rectangle for an element face without "uv"."""
    return {
        "down": (f[0], 16 - t[2], t[0], 16 - f[2]),
        "up": (f[0], f[2], t[0], t[2]),
        "north": (16 - t[0], 16 - t[1], 16 - f[0], 16 - f[1]),
        "south": (f[0], 16 - t[1], t[0], 16 - f[1]),
        "west": (f[2], 16 - t[1], t[2], 16 - f[1]),
        "east": (16 - t[2], 16 - t[1], 16 - f[2], 16 - f[1]),
    }[face]


def rot_matrix(xrot: int, yrot: int) -> np.ndarray:
    """Blockstate rotation: x first, then y; y=90 turns north into east."""
    def rx(k):
        m = np.eye(3)
        for _ in range(k):
            m = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]) @ m  # up -> north
        return m

    def ry(k):
        m = np.eye(3)
        for _ in range(k):
            m = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]) @ m  # north -> east
        return m

    return ry((yrot // 90) % 4) @ rx((xrot // 90) % 4)


@dataclass
class Variant:
    model: str
    x: int = 0
    y: int = 0
    weight: int = 1
    uvlock: bool = False


def random_variants(assets: Assets, block: str, state: str | None = None) -> dict[str, list[Variant]]:
    """Blockstate keys of `block` that have more than one model to pick from."""
    bs = assets.blockstate(block)
    out = {}
    for key, val in bs.get("variants", {}).items():
        if state is not None and key != state:
            continue
        if isinstance(val, list) and len(val) > 1:
            out[key] = [Variant(v["model"], v.get("x", 0), v.get("y", 0), v.get("weight", 1), v.get("uvlock", False)) for v in val]
    return out


def all_random_blocks(assets: Assets) -> dict[str, list[str]]:
    out = {}
    for b in assets.blocks():
        try:
            keys = list(random_variants(assets, b))
        except Exception:
            continue
        if keys:
            out[b] = keys
    return out


def _is_full(el) -> bool:
    return list(el["from"]) == [0, 0, 0] and list(el["to"]) == [16, 16, 16]


def render_face(assets: Assets, var: Variant, world_face: str, size: int = 16, tint=DEFAULT_TINT) -> np.ndarray | None:
    """RGB patch (size, size, 3) of a world face of a variant; None if the face is not a full square."""
    model = assets.model(var.model)
    rot = rot_matrix(var.x, var.y)
    inv = rot.T
    model_face = FROM_NORMAL[tuple(int(round(v)) for v in inv @ np.array(NORMAL[world_face]))]
    layers = []
    for el in model["elements"]:
        if not _is_full(el) or model_face not in el.get("faces", {}):
            continue
        layers.append((el, el["faces"][model_face]))
    if not layers:
        return None
    out = np.zeros((size, size, 3), dtype=np.float32)
    for el, fd in layers:
        tex_name = assets.resolve_texture(model, fd["texture"])
        if tex_name is None:
            continue
        tex = assets.texture(tex_name)
        th, tw = tex.shape[:2]
        dr = default_rect(model_face, el["from"], el["to"])
        u1, v1, u2, v2 = fd.get("uv", dr)
        frot = int(fd.get("rotation", 0)) // 90 % 4
        layer = np.zeros((size, size, 4), dtype=np.float32)
        for row in range(size):
            for col in range(size):
                c = (col + 0.5) * 16 / size
                r = (row + 0.5) * 16 / size
                p = face_point(world_face, c, r)
                pm = inv @ (p - 8.0) + 8.0
                du, dv = default_uv(model_face, pm)
                tu = (du - dr[0]) / (dr[2] - dr[0])
                tv = (dv - dr[1]) / (dr[3] - dr[1])
                for _ in range(frot):  # texture turned clockwise by 90
                    tu, tv = tv, 1 - tu
                u = u1 + tu * (u2 - u1)
                v = v1 + tv * (v2 - v1)
                px = min(tw - 1, max(0, int(u / 16 * tw)))
                py = min(th - 1, max(0, int(v / 16 * th)))
                layer[row, col] = tex[py, px]
        rgb = layer[..., :3]
        if "tintindex" in fd:
            rgb = rgb * tint
        a = layer[..., 3:4]
        out = out * (1 - a) + rgb * a
    return out


def face_table(assets: Assets, block: str, state: str | None = None, size: int = 16):
    """{state: {face: [patch or None per variant]}} plus the variants' weights."""
    table = {}
    for key, vars_ in random_variants(assets, block, state).items():
        faces = {f: [render_face(assets, v, f, size) for v in vars_] for f in FACES}
        table[key] = {"weights": [v.weight for v in vars_], "faces": faces}
    return table


def equivalence_groups(patches: list, tol: float = 1e-4) -> list[list[int]]:
    """Variant indices that look identical on this face, grouped."""
    groups: list[list[int]] = []
    for i, p in enumerate(patches):
        if p is None:
            continue
        for g in groups:
            if np.abs(patches[g[0]] - p).max() <= tol:
                g.append(i)
                break
        else:
            groups.append([i])
    return groups
