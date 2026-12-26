"""Finds the block grid of flat ground in a screenshot, given the camera angles.

1. Edge pixels are sorted by the axis they run along (x, y or z vanishing point).
2. Assuming a horizontal surface, every pixel maps to a point on it whose
   coordinates scale with the eye's height H above that surface. Texture
   texels are 1/16 block, so x-edges (lines along z) sit at x = n/16 and
   z-edges at z = n/16. Scanning H for the strongest such periodicity gives the
   height of each flat surface and the grid phase to 1/16 block.
3. The remaining 16 x 16 choices of where block borders fall (and the four
   possible yaws, which look the same) are settled by cutting out the blocks
   and matching them against every variant of every random-variant block:
   only the true grid makes every cell look like a real block texture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .camera_estimate import _axes_in_camera, _gray
from .classify import rectify
from .geometry import Camera
from .parallel import run_parallel
from .variants import Variant, equivalence_groups, random_variants, render_face


@dataclass
class Plane:
    height: float          # eye height above the surface, blocks
    phase_x: float         # texel grid phase (fraction of a texel) along x
    phase_z: float
    strength: float


@dataclass
class GroundFit:
    camera: Camera                      # eye in scene coordinates; the surface is y = 0
    blocks: dict = field(default_factory=dict)   # {(x, -1, z): block} of recognised top faces
    score: float = 0.0
    yaw_turn: int = 0


def _edges(img: np.ndarray):
    from scipy import ndimage

    g = ndimage.gaussian_filter(_gray(img), 0.7)
    gx = ndimage.sobel(g, axis=1)
    gy = ndimage.sobel(g, axis=0)
    mag = np.hypot(gx, gy)
    jxx = ndimage.gaussian_filter(gx * gx, 1.5)
    jyy = ndimage.gaussian_filter(gy * gy, 1.5)
    jxy = ndimage.gaussian_filter(gx * gy, 1.5)
    theta = np.mod(0.5 * np.arctan2(2 * jxy, jxx - jyy), np.pi)   # gradient direction (y down)
    h, w = g.shape
    d = np.round(theta / (np.pi / 4)).astype(int) % 4
    pad = np.pad(mag, 1)
    nms = np.zeros_like(mag, dtype=bool)
    for k, (oy, ox) in enumerate([(0, 1), (1, 1), (1, 0), (1, -1)]):
        a = pad[1 + oy:1 + oy + h, 1 + ox:1 + ox + w]
        b = pad[1 - oy:1 - oy + h, 1 - ox:1 - ox + w]
        nms |= (d == k) & (mag >= a) & (mag >= b)
    strong = nms & (mag > max(0.04, np.quantile(mag[nms], 0.3)))
    ys, xs = np.nonzero(strong)
    if ys.size > 25000:
        # Plenty for the statistics; keeps big screenshots fast.
        keep = np.random.default_rng(0).choice(ys.size, 25000, replace=False)
        ys, xs = ys[keep], xs[keep]
    # Unit edge direction in image coordinates with y up (perpendicular to the gradient).
    t = theta[ys, xs]
    ex, ey = np.sin(t), np.cos(t)
    return xs + 0.5 - w / 2, -(ys + 0.5 - h / 2), ex, ey


def _surface_edges(img: np.ndarray, yaw: float, pitch: float, fov: float, edges=None):
    """Surface coordinates (per unit eye height) of texel-border edge pixels.

    Returns (u of edges marking x = n/16, v of edges marking z = n/16), with
    the eye at x = z = 0 and the surface assumed horizontal below it.
    """
    h = np.asarray(img).shape[0]
    foc = (h / 2) / math.tan(math.radians(fov) / 2)
    px, py, ex, ey = edges if edges is not None else _edges(img)
    axes = _axes_in_camera(np.array([yaw]), np.array([pitch]))[0]   # rows: world axes in camera coords
    resid = []
    for a in range(3):
        dx, dy, dz = axes[a]
        vx = foc * dx - px * dz
        vy = foc * dy - py * dz
        resid.append(np.abs(ex * vy - ey * vx) / (np.hypot(vx, vy) + 1e-9))
    resid = np.array(resid)
    along = np.argmin(resid, axis=0)
    good = resid.min(axis=0) < 0.05
    world = axes @ np.stack([px, py, np.full_like(px, foc)])
    down = world[1] < -1e-6 * foc
    with np.errstate(divide="ignore", invalid="ignore"):
        u = world[0] / -world[1]
        v = world[2] / -world[1]
    near = down & (np.hypot(u, v) < 6)
    return u[good & near & (along == 2)], v[good & near & (along == 0)]


def _resultant(coord: np.ndarray, H: np.ndarray) -> np.ndarray:
    out = []
    for i in range(0, H.size, 200):
        out.append(np.exp(2j * np.pi * 16 * np.outer(H[i:i + 200], coord)).mean(axis=1))
    return np.concatenate(out) if out else np.zeros(0, complex)


def plane_heights(img: np.ndarray, yaw: float, pitch: float, fov: float, max_planes: int = 4) -> list[Plane]:
    """Eye heights above horizontal surfaces seen in the picture, strongest first."""
    ub, vb = _surface_edges(img, yaw, pitch, fov)
    if ub.size < 30 or vb.size < 30:
        return []
    Hs = np.exp(np.linspace(np.log(0.3), np.log(40.0), 2500))
    s = np.abs(_resultant(ub, Hs)) * np.abs(_resultant(vb, Hs))
    peaks = [i for i in range(1, Hs.size - 1) if s[i] >= s[i - 1] and s[i] >= s[i + 1]]
    peaks.sort(key=lambda i: -s[i])
    out: list[Plane] = []
    floor = np.median(s) * 4
    for i in peaks:
        if s[i] < floor:
            break
        H = Hs[i]
        # Skip side lobes of a stronger peak and its harmonics (2H, 3H, ...).
        if any(abs(H / p.height - 1) < 0.08 or (round(H / p.height) >= 2 and abs(H / p.height - round(H / p.height)) < 0.03)
               for p in out):
            continue
        fine = np.linspace(H * 0.995, H * 1.005, 101)
        sf = np.abs(_resultant(ub, fine)) * np.abs(_resultant(vb, fine))
        out.append(Plane(float(fine[int(np.argmax(sf))]), 0.0, 0.0, float(sf.max())))
        if len(out) >= max_planes:
            break
    return out


def refine(img: np.ndarray, yaw: float, pitch: float, fov: float, H: float, fit_fov: bool = False):
    """Sharpens yaw, pitch and height so the texel grid lines up best.

    Thousands of texel borders make this far more precise than the vanishing
    points alone, but the score is a narrow peak, so it is searched on
    shrinking grids (the height is scanned for every angle pair at once).
    Returns (yaw, pitch, fov, H, strength).
    """
    edges = _edges(img)

    def best_h(y, p, f, hs):
        ub, vb = _surface_edges(img, y, p, f, edges)
        if ub.size < 30 or vb.size < 30:
            return 0.0, H
        sc = np.abs(_resultant(ub, hs)) * np.abs(_resultant(vb, hs))
        i = int(np.argmax(sc))
        return float(sc[i]), float(hs[i])

    cur = (yaw, pitch, fov, H)
    cur_s = 0.0
    for span, step, hspan in ((0.9, 0.15, 0.05), (0.15, 0.03, 0.01), (0.03, 0.006, 0.002)):
        hs = np.linspace(cur[3] * (1 - hspan), cur[3] * (1 + hspan), 41)
        fovs = [cur[2]] if not fit_fov else [cur[2] - 3 * step, cur[2], cur[2] + 3 * step]
        best = (best_h(*cur[:3], np.array([cur[3]]))[0], cur)
        for dy in np.arange(-span, span + 1e-9, step):
            for dp in np.arange(-span, span + 1e-9, step):
                if abs(cur[1] + dp) > 90:
                    continue   # Minecraft's pitch stops at straight up/down
                for f in fovs:
                    sc, h = best_h(cur[0] + dy, cur[1] + dp, f, hs)
                    if sc > best[0]:
                        best = (sc, (cur[0] + dy, cur[1] + dp, f, h))
        cur_s, cur = best
    return float(cur[0]), float(cur[1]), float(cur[2]), float(cur[3]), float(cur_s)


def texel_phases(img: np.ndarray, yaw: float, pitch: float, fov: float, H: float) -> tuple[float, float]:
    """Texel border phases along x and z for a surface H below the eye, with this exact yaw."""
    ub, vb = _surface_edges(img, yaw, pitch, fov)
    ax = _resultant(ub, np.array([H]))[0]
    az = _resultant(vb, np.array([H]))[0]
    return float(np.angle(ax) / (2 * np.pi)), float(np.angle(az) / (2 * np.pi))


class TopLibrary:
    """Normalised top-face patches of every variant of every random-variant block."""

    def __init__(self, assets, blocks: list | None = None):
        from .variants import all_random_blocks

        names = blocks or list(all_random_blocks(assets))
        self.entries = []   # (block, state, variant index)
        self.rgb = []       # the drawn top face of each entry
        pats = []
        for b in names:
            for state, vars_ in random_variants(assets, b).items():
                tops = [render_face(assets, v, "up") for v in vars_]
                if any(t is None for t in tops) or len(equivalence_groups(tops)) < 2:
                    continue
                for i, t in enumerate(tops):
                    self.entries.append((b, state, i))
                    self.rgb.append(t)
                    pats.append(_norm(t))
        self.matrix = np.array(pats).reshape(len(pats), -1) if pats else np.zeros((0, 256))

    def best(self, patch: np.ndarray):
        i, s = self.best_index(patch)
        return self.entries[i], s

    def best_index(self, patch: np.ndarray):
        s = self.matrix @ _norm(patch).ravel()
        i = int(np.argmax(s))
        return i, float(s[i])


def _norm(p: np.ndarray) -> np.ndarray:
    l = p[..., 0] * 0.299 + p[..., 1] * 0.587 + p[..., 2] * 0.114
    l = l - l.mean()
    n = np.linalg.norm(l)
    return l / n if n > 1e-9 else l


def surface_map(img: np.ndarray, cam: Camera, phase_x: float, phase_z: float, radius: int = 10,
                min_texel_px: float = 1.2, geometry: bool = False):
    """Samples the surface y = 0 at every texel centre near the eye.

    Returns (map (N, N, 3), valid (N, N)) with map[row, col] at
    x = (col + phase_x + 0.5) / 16 - radius + cam.x and the same for z / row,
    so any 16 x 16 window is one block top in canonical orientation when the
    window starts on a block border.
    """
    from .classify import bilinear

    img = np.asarray(img, dtype=np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    n = 32 * radius
    xs = (np.arange(n) + phase_x + 0.5) / 16 - radius + cam.x
    zs = (np.arange(n) + phase_z + 0.5) / 16 - radius + cam.z
    X, Z = np.meshgrid(xs, zs)
    pts = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], 1)
    px, depth = cam.project(pts)
    # Projected texel size: distance in pixels to the next texel along x.
    px2, _ = cam.project(pts + [1 / 16, 0, 0])
    tex = np.linalg.norm(px2 - px, axis=1)
    valid = (depth > 0.1) & (px[:, 0] >= 1) & (px[:, 0] < cam.width - 2) & (px[:, 1] >= 1) & \
        (px[:, 1] < cam.height - 2) & (tex >= min_texel_px)
    samples = np.zeros((X.size, 3), dtype=np.float32)
    if valid.any():
        samples[valid] = bilinear(img[..., :3], px[valid, 0] - 0.5, px[valid, 1] - 0.5)
    if geometry:
        return samples.reshape(n, n, 3), valid.reshape(n, n), px.reshape(n, n, 2), depth.reshape(n, n)
    return samples.reshape(n, n, 3), valid.reshape(n, n)


def fit_plane(img: np.ndarray, yaw: float, pitch: float, fov: float, plane: Plane, lib: TopLibrary,
              accept: float = 0.8, radius: int = 10, levels: int = 8) -> list[GroundFit]:
    """Best block grid on one surface for each of the four yaws, best first.

    The grid found on that surface also holds for the block tops `levels`
    blocks above and below it (same x/z borders, whole blocks apart), so
    terraces, steps and hills are read too."""
    from numpy.lib.stride_tricks import sliding_window_view

    h, w = np.asarray(img).shape[:2]
    H = plane.height

    def turned_by(turn):
        yw = yaw + 90 * turn
        fx, fz = texel_phases(img, yw, pitch, fov, H)
        eye = Camera(0.0, H, 0.0, yaw=yw, pitch=pitch, width=w, height=h, fov=fov)
        m, valid = surface_map(img, eye, fx, fz, radius)
        lum = m @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        win = sliding_window_view(lum, (16, 16))                  # (N-15, N-15, 16, 16)
        ok = sliding_window_view(valid, (16, 16)).all(axis=(2, 3))
        idx = np.argwhere(ok)
        best = None
        if idx.size:
            v = win[idx[:, 0], idx[:, 1]].reshape(len(idx), 256).astype(np.float64)
            v -= v.mean(axis=1, keepdims=True)
            v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
            sc = v @ lib.matrix.T                                  # (windows, library)
            top = sc.argmax(axis=1)
            topv = sc[np.arange(len(idx)), top]
            gain = np.maximum(0.0, topv - 0.6)
            total = np.zeros((16, 16))
            np.add.at(total, (idx[:, 0] % 16, idx[:, 1] % 16), gain)
            jz, jx = np.unravel_index(int(np.argmax(total)), total.shape)
            ox = ((jx + fx) / 16.0) % 1.0
            oz = ((jz + fz) / 16.0) % 1.0
            cam = Camera(-ox, H, -oz, yaw=yw, pitch=pitch, width=w, height=h, fov=fov)
            blocks = {}
            sel = (idx[:, 0] % 16 == jz) & (idx[:, 1] % 16 == jx) & (topv >= accept)
            for (r, c), t in zip(idx[sel], top[sel]):
                bx = round((c + fx) / 16 - radius - ox)
                bz = round((r + fz) / 16 - radius - oz)
                block, state, _ = lib.entries[t]
                blocks[(bx, -1, bz)] = block if not state else (block, state)
            if levels:
                # Read the ground in 3D, sharpen the camera on everything read, read again.
                # Repeat while it keeps finding more: tops far away or on other heights only
                # line up once the camera is right to a few hundredths of a degree.
                blocks = read_tops(img, cam, lib, accept=accept, levels=levels)
                for _ in range(6):
                    cam2 = adjust_camera(img, cam, blocks, lib)
                    more = read_tops(img, cam2, lib, accept=accept, levels=levels)
                    if len(more) <= len(blocks):
                        break
                    cam, blocks = cam2, more
            best = GroundFit(cam, blocks, float(total[jz, jx]), turn)
        return best

    fits = [f for f in run_parallel(turned_by, list(range(4))) if f is not None]
    fits.sort(key=lambda f: -f.score)
    return fits



def _level_windows(img, cam: Camera, k: int, radius: int):
    """Every whole block top at y = k (blocks at y = k - 1) near the eye, sampled at
    its 16 x 16 texel centres: positions, luminance (B, 256), pixel positions
    (B, 256, 2), depths (B, 256) and on-screen flags (B, 256)."""
    h, w = np.asarray(img).shape[:2]
    eye = Camera(cam.x, cam.y - k, cam.z, yaw=cam.yaw, pitch=cam.pitch, width=w, height=h, fov=cam.fov)
    bx0, bz0 = int(np.floor(cam.x)), int(np.floor(cam.z))
    fx, fz = (bx0 - cam.x) * 16, (bz0 - cam.z) * 16
    m, valid, px, depth = surface_map(img, eye, fx, fz, radius, geometry=True)
    lum = m @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    n = lum.shape[0] // 16

    def blocks_of(a):
        a = a[:n * 16, :n * 16]
        return a.reshape(n, 16, n, 16, *a.shape[2:]).swapaxes(1, 2).reshape(n * n, 256, *a.shape[2:])

    pos = [(c - radius + bx0, k - 1, r - radius + bz0) for r in range(n) for c in range(n)]
    return pos, blocks_of(lum), blocks_of(px), blocks_of(depth), blocks_of(valid)


def _column_faces(pos, depth: int = 3):
    """The top of a ground column and its four sides `depth` blocks down."""
    x, y, z = pos
    out = [(pos, "up")]
    for d in range(depth):
        for f in ("north", "south", "east", "west"):
            out.append(((x, y - d, z), f))
    return out


def read_tops(img, cam: Camera, lib: TopLibrary, accept: float = 0.8, levels: int = 8, radius: int = 24,
              min_texels: int = 48, rounds: int = 4) -> dict:
    """Reads the block tops on every height around the grid of `cam` (block borders
    known, tops whole blocks apart), so terraces, steps and hills are read too.

    Rebuilds the ground in 3D as it goes: a top counts when its visible texels
    match a block (on screen, not hidden behind what was found so far); then
    the columns found hide the tops behind them and the rest is read again.
    Only one top per column.
    """
    from .classify import masked_ncc
    from .render import render

    h, w = np.asarray(img).shape[:2]
    pos, lum, px, depth, onscreen = [], [], [], [], []
    for k in range(-levels, levels + 1):
        if cam.y - k < 0.3:
            continue   # a top above the eye shows its underside
        p, l, x, d, v = _level_windows(img, cam, k, radius)
        keep = v.sum(axis=1) >= min_texels
        pos += [q for q, kk in zip(p, keep) if kk]
        lum.append(l[keep]); px.append(x[keep]); depth.append(d[keep]); onscreen.append(v[keep])
    if not pos:
        return {}
    lum, px, depth, onscreen = (np.concatenate(a) for a in (lum, px, depth, onscreen))
    xi = np.clip(px[..., 0].astype(int), 0, w - 1)
    yi = np.clip(px[..., 1].astype(int), 0, h - 1)
    zbuf = np.full((h, w), np.inf, dtype=np.float32)
    found: dict = {}
    columns: set = set()
    for _ in range(rounds):
        zb = zbuf[yi, xi]
        vis = onscreen & (depth <= zb * 1.01 + 0.01)
        todo = [i for i in range(len(pos)) if (pos[i][0], pos[i][2]) not in columns and vis[i].sum() >= min_texels]
        if not todo:
            break
        sc = masked_ncc(lum[todo], lib.matrix, vis[todo])
        best = sc.argmax(axis=1)
        bestv = sc[np.arange(len(todo)), best]
        new = []
        for j in np.argsort(-bestv):
            if bestv[j] < accept:
                break
            i = todo[j]
            x, y, z = pos[i]
            if (x, z) in columns:
                continue
            columns.add((x, z))
            found[pos[i]] = int(best[j])
            new.append(pos[i])
        if not new:
            break
        faces = [f for p_ in new for f in _column_faces(p_)]
        _, _, z_new = render(cam, faces, lambda p_, f: np.ones((1, 1, 3), dtype=np.float32), return_depth=True)
        zbuf = np.minimum(zbuf, z_new)
    out = {}
    for p_, t in found.items():
        block, state, _ = lib.entries[t]
        out[p_] = block if not state else (block, state)
    return out



def adjust_camera(img, cam: Camera, blocks: dict, lib: TopLibrary, rounds: int = 4) -> Camera:
    """Fine-tunes the whole camera (angles, FOV, position) so the block tops read so
    far line up best with the picture, texel for texel. Far tops and tops on other
    heights are very sensitive to small angle errors, so this lets more of them be read."""
    import dataclasses

    from .classify import masked_ncc

    img = np.asarray(img)
    h, w = img.shape[:2]
    tops = list(blocks)
    if len(tops) < 3:
        return cam
    lum = np.asarray(img[..., :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float32), dtype=np.float32)
    if img.max() > 1.5:
        lum = lum / 255.0
    lum = lum.ravel()
    at = np.array(tops, dtype=np.float64) + (0, 1, 0)                 # each top's canonical corner
    fine, mid = (np.arange(32) + 0.5) / 32, (np.arange(16) + 0.5) / 16

    def seen(c, along):
        """Where the points `along` each top's two sides are in the picture: x, y, depth (B, rows, columns)."""
        f, r, u = c.basis()
        d = at - [c.x, c.y, c.z]
        px, py, z = ((d @ v)[:, None, None] + along[None, :, None] * v[2] + along[None, None, :] * v[0] for v in (r, u, f))
        k = c.focal / np.where(np.abs(z) < 1e-9, 1e-9, z)
        return w / 2 + px * k, h / 2 - py * k, z

    def score(c):
        x, y, z = seen(c, np.array([0.0, 1.0]))
        near = (z > 0.05).all(axis=(1, 2)) & (np.maximum(np.abs(x), np.abs(y)) <= 1e5).all(axis=(1, 2))
        x, y, z = seen(c, mid)
        ok = ((x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0)).reshape(len(at), 256)
        use = near & (ok.sum(axis=1) >= 48)
        if not use.any():
            return 0.0
        ok = ok[use]
        x, y, _ = seen(c, fine)
        x, y = np.clip(x[use] - 0.5, 0, w - 1.001), np.clip(y[use] - 0.5, 0, h - 1.001)
        x0, y0 = x.astype(np.int32), y.astype(np.int32)
        fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
        i = y0 * w + x0
        a = lum[i] * (1 - fx) + lum[i + 1] * fx
        b = lum[i + w] * (1 - fx) + lum[i + w + 1] * fx
        patch = (a * (1 - fy) + b * fy).reshape(-1, 16, 2, 16, 2).mean(axis=(2, 4))
        sc = masked_ncc(patch.reshape(-1, 256), lib.matrix, ok)
        wts = ok.sum(axis=1)
        return float((sc.max(axis=1) * wts).sum() / wts.sum())

    cur, s = cam, score(cam)
    steps = {"yaw": 0.3, "pitch": 0.3, "fov": 0.6, "x": 0.03, "y": 0.03, "z": 0.03}
    for _ in range(rounds):
        for k, st in steps.items():
            for sgn in (-1, 1):
                while True:
                    c2 = dataclasses.replace(cur, **{k: getattr(cur, k) + sgn * st})
                    if k == "pitch" and abs(c2.pitch) > 90:
                        break
                    s2 = score(c2)
                    if s2 <= s + 1e-4:
                        break
                    cur, s = c2, s2
        steps = {k: v / 2 for k, v in steps.items()}
    return cur
