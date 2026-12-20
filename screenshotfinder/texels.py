"""Reads block tops texel by texel.

For the blocks it knows well (grass block tops and stone) it remembers, for
every texture rotation the game can pick, the colour of each of the 16 x 16
texels and where each one sits next to the others: a table of colours and
positions, not a picture compared as a whole.

Reading the screenshot:

1. Start at a spot on the ground. Read the colour of each texel there and of
   the texels touching it in every direction.
2. Look up where in the remembered tables (any rotation, any starting texel)
   the same colours sit next to each other the same way. That tells which
   rotation the block shows (1) and exactly where it begins and ends (2).
   The texel borders found there pull the grid onto the picture, so small
   errors in the camera guess don't matter.
3. Step from that block to the touching blocks in every direction and read
   their texels the same way, against every rotation. Where nothing fits (a
   step up or down, another kind of block, the sky), that side ends.
4. Start again wherever the ground isn't read yet, on every height.

Light, shade and the biome's grass colour change how bright a texel is, so
colours are compared relative to each other (correlation), not as exact
values. Grass and stone are told apart by colour: grass is tinted, stone grey.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .variants import equivalence_groups, random_variants, render_face

# The blocks read this way: grass block tops and stone.
KNOWN = (("minecraft:grass_block", "snowy=false"), ("minecraft:stone", None))

LUM = np.array([0.299, 0.587, 0.114])


@dataclass
class Pattern:
    """One block's top face: for each texture rotation the game can pick (variant
    group), the colour of every texel by its position."""
    spec: object        # "minecraft:stone" or ("minecraft:grass_block", "snowy=false")
    groups: list        # variant indices that look the same from above, one list per rotation
    rgb: np.ndarray     # (rotations, 16, 16, 3) texel colours (grass untinted), canonical orientation
    tinted: bool        # coloured by the biome (grass)

    @property
    def texel(self) -> np.ndarray:
        return self.rgb @ LUM


def patterns(assets, blocks=KNOWN) -> list[Pattern]:
    out = []
    for name, state in blocks:
        rv = random_variants(assets, name, state)
        if not rv:
            continue
        vars_ = next(iter(rv.values()))
        tops = [render_face(assets, v, "up", tint=np.ones(3, np.float32)) for v in vars_]
        if any(t is None for t in tops):
            continue
        groups = equivalence_groups(tops)
        rgb = np.array([tops[g[0]] for g in groups])
        spec = name if state is None else (name, state)
        out.append(Pattern(spec, groups, rgb, "grass" in name))
    return out


# ---------------------------------------------------------------- helpers

def _sample(a: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear sample of a 2D array at pixel positions (pixel centres at .5)."""
    h, w = a.shape
    x = np.clip(x - 0.5, 0, w - 1.001)
    y = np.clip(y - 0.5, 0, h - 1.001)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx = x - x0
    fy = y - y0
    return (a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx) * (1 - fy) + (a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx) * fy


def _apply(H: np.ndarray, s, t):
    s = np.asarray(s, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    X = H[0, 0] * s + H[0, 1] * t + H[0, 2]
    Y = H[1, 0] * s + H[1, 1] * t + H[1, 2]
    W = H[2, 0] * s + H[2, 1] * t + H[2, 2]
    W = np.where(np.abs(W) < 1e-12, 1e-12, W)
    return X / W, Y / W, W


def _shift(H: np.ndarray, ds: float, dt: float) -> np.ndarray:
    return H @ np.array([[1, 0, ds], [0, 1, dt], [0, 0, 1.0]])


def plane_homography(cam, top: int, bx: int, bz: int) -> np.ndarray:
    """Maps texel coordinates (s, t) on the plane y = top, counted from block
    (bx, bz)'s corner (s = 16 (x - bx), t = 16 (z - bz)), to pixels."""
    f, r, u = cam.basis()
    k = cam.focal
    eye = np.array([cam.x, cam.y, cam.z])
    cols = []
    for d in (np.array([1 / 16, 0, 0]), np.array([0, 0, 1 / 16]), np.array([bx, top, bz]) - eye):
        cols.append(np.array([cam.width / 2 * (d @ f) + k * (d @ r), cam.height / 2 * (d @ f) - k * (d @ u), d @ f]))
    H = np.stack(cols, 1)
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H


# ---------------------------------------------------------------- surfaces

@dataclass
class Block:
    pattern: int        # index into the pattern list
    group: int          # texture rotation read (index into the pattern's groups)
    score: float        # how well the remembered colours fit (correlation)
    margin: float       # ahead of the next best rotation
    texels: int         # texels read


@dataclass
class Surface:
    """One flat stretch of block tops at height `top`. H maps texel coordinates
    (s, t) to pixels; block (i, j) is world block (bx + i, top - 1, bz + j) and
    covers s in [16 i, 16 i + 16), t in [16 j, 16 j + 16)."""
    top: int
    bx: int
    bz: int
    H: np.ndarray
    blocks: dict = field(default_factory=dict)

    def corners(self, i: int, j: int) -> np.ndarray:
        """Picture corners of block (i, j): TL, TR, BR, BL in canonical orientation."""
        s = np.array([0, 16, 16, 0]) + 16 * i
        t = np.array([0, 0, 16, 16]) + 16 * j
        x, y, _ = _apply(self.H, s, t)
        return np.stack([x, y], 1)

    def pos(self, i: int, j: int) -> tuple:
        return (self.bx + i, self.top - 1, self.bz + j)


class Reader:
    """Reads one screenshot (float RGB 0..1)."""

    def __init__(self, img: np.ndarray, pats: list[Pattern], min_px: float = 1.5):
        img = np.asarray(img, dtype=np.float32)
        if img.max() > 1.5:
            img = img / 255.0
        self.img = img[..., :3]
        self.lum = self.img @ LUM.astype(np.float32)
        self.pats = pats
        self.min_px = min_px
        self.h, self.w = self.lum.shape
        self.covered = np.zeros((self.h, self.w), dtype=bool)
        self.rows = [(p, g) for p, pat in enumerate(pats) for g in range(len(pat.groups))]
        self.table = np.array([pats[p].texel[g].ravel() for p, g in self.rows], dtype=np.float64)

    # -- reading texels

    def read_texels(self, H: np.ndarray, s0: int, t0: int, n: int, sub: int = 2):
        """Brightness and colour of the n x n texels from (s0, t0) (mean of sub x sub
        samples inside each) and which of them can be read."""
        g = (np.arange(n * sub) + 0.5) / sub
        S, T = np.meshgrid(g + s0, g + t0)
        X, Y, W = _apply(H, S, T)
        ok = (W > 0) & (X >= 1) & (Y >= 1) & (X < self.w - 1) & (Y < self.h - 1)
        Xc, Yc = np.where(ok, X, 1), np.where(ok, Y, 1)
        lum = _sample(self.lum, Xc, Yc).reshape(n, sub, n, sub).mean(axis=(1, 3))
        rgb = np.stack([_sample(self.img[..., c], Xc, Yc) for c in range(3)], -1)
        rgb = rgb.reshape(n, sub, n, sub, 3).mean(axis=(1, 3))
        okt = ok.reshape(n, sub, n, sub).all(axis=(1, 3))
        c = np.arange(n) + 0.5
        Sc, Tc = np.meshgrid(c + s0, c + t0)
        cx, cy, _ = _apply(H, Sc, Tc)
        ux, uy, _ = _apply(H, Sc + 1, Tc)
        vx, vy, _ = _apply(H, Sc, Tc + 1)
        size = np.minimum(np.hypot(ux - cx, uy - cy), np.hypot(vx - cx, vy - cy))
        okt &= size >= self.min_px
        # texels already read on another surface are hidden by it here
        xi = np.clip(np.nan_to_num(cx), 0, self.w - 1).astype(int)
        yi = np.clip(np.nan_to_num(cy), 0, self.h - 1).astype(int)
        okt &= ~self.covered[yi, xi]
        return lum, rgb, okt

    def read_block(self, H: np.ndarray, i: int, j: int, sub: int = 2):
        return self.read_texels(H, 16 * i, 16 * j, 16, sub)

    def _colour_fits(self, pat: Pattern, rgb: np.ndarray, ok: np.ndarray) -> bool:
        return self._colour_mean_fits(pat, rgb[ok].mean(axis=0))

    @staticmethod
    def _colour_mean_fits(pat: Pattern, c: np.ndarray) -> bool:
        m = c.mean()
        if m < 0.03:
            return False
        sat = (c.max() - c.min()) / m
        if pat.tinted:
            return sat > 0.15 and c[1] >= c[2]     # grass: coloured, more green than blue
        return sat < 0.2                           # stone: grey

    def match(self, lum, ok):
        """Correlation of the texels read with each remembered rotation, using
        only the readable texels."""
        m = ok.ravel().astype(np.float64)
        n = max(m.sum(), 1.0)
        x = lum.ravel().astype(np.float64)
        xm = (x * m).sum() / n
        rm = (self.table * m).sum(axis=1) / n
        xc = (x - xm) * m
        rc = (self.table - rm[:, None]) * m
        num = rc @ xc
        den = np.sqrt((rc * rc).sum(axis=1) * (xc * xc).sum()) + 1e-12
        return num / den

    def classify(self, H, i: int, j: int, min_texels: int = 96):
        lum, rgb, ok = self.read_block(H, i, j)
        if ok.sum() < min_texels:
            return None
        sc = self.match(lum, ok)
        fits = [k for k, (p, _) in enumerate(self.rows) if self._colour_fits(self.pats[p], rgb, ok)]
        if not fits:
            return None
        best = max(fits, key=lambda k: sc[k])
        second = max((sc[k] for k in range(len(sc)) if k != best), default=-1.0)
        p, g = self.rows[best]
        return Block(p, g, float(sc[best]), float(sc[best] - second), int(ok.sum()))

    # -- one surface

    def seed(self, cam, top: int, cx: float, cy: float, reach: int = 6,
             min_score: float = 0.7, min_margin: float = 0.1):
        """Finds the block top at height `top` under pixel (cx, cy): which rotation
        it shows and exactly where its borders are (within `reach` texels of where
        the camera guess puts them)."""
        f, r, u = cam.basis()
        ray = f + (cx - cam.width / 2) / cam.focal * r - (cy - cam.height / 2) / cam.focal * u
        if ray[1] >= -1e-6 or top >= cam.y:
            return None
        k = (top - cam.y) / ray[1]
        x, z = cam.x + k * ray[0], cam.z + k * ray[2]
        bx, bz = int(np.floor(x)), int(np.floor(z))
        H0 = plane_homography(cam, top, bx, bz)
        # Read the texels around the spot once; every block border within `reach`
        # texels of the guess is a 16 x 16 window of that read.
        from numpy.lib.stride_tricks import sliding_window_view

        n = 16 + 2 * reach
        lum, rgb, ok = self.read_texels(H0, -reach, -reach, n)
        L = sliding_window_view(lum, (16, 16)).reshape(-1, 256).astype(np.float64)
        M = sliding_window_view(ok, (16, 16)).reshape(-1, 256).astype(np.float64)
        C = sliding_window_view(rgb, (16, 16), axis=(0, 1)).reshape(-1, 3, 256)
        cnt = M.sum(axis=1)
        good = cnt >= 160
        if not good.any():
            return None
        L, M, C, cnt = L[good], M[good], C[good], cnt[good]
        shifts = np.array([(ds, dt) for dt in range(-reach, reach + 1) for ds in range(-reach, reach + 1)])[good]
        # masked correlation of every window with every remembered rotation
        xm = (L * M).sum(1, keepdims=True) / cnt[:, None]
        Xc = (L - xm) * M
        sl = M @ self.table.T
        sll = M @ (self.table ** 2).T
        cov = Xc @ self.table.T
        vx = (Xc * Xc).sum(1, keepdims=True)
        vl = sll - sl * sl / cnt[:, None]
        sc = cov / np.sqrt(np.maximum(vx * vl, 1e-18))
        # colour of each window decides grass or stone
        mean = (C * M[:, None, :]).sum(2) / cnt[:, None]
        for r, (p, _) in enumerate(self.rows):
            fit = np.array([self._colour_mean_fits(self.pats[p], c) for c in mean])
            sc[~fit, r] = -1.0
        flat = int(np.argmax(sc))
        w_, r_ = divmod(flat, sc.shape[1])
        score = float(sc[w_, r_])
        rest = np.delete(sc[w_], r_)
        margin = score - float(rest.max()) if rest.size else 1.0
        others = np.delete(sc.max(axis=1), w_)
        if score < min_score or margin < min_margin or (others.size and score - others.max() < min_margin / 2):
            return None
        ds, dt = shifts[w_]
        p, g = self.rows[r_]
        bl = Block(p, g, score, margin, int(cnt[w_]))
        surf = Surface(top, bx, bz, _shift(H0, ds, dt))
        surf.blocks[(0, 0)] = bl
        return surf

    def refine(self, surf: Surface, keys=None):
        """Pulls the grid onto the texel borders of the blocks read so far."""
        from scipy.optimize import least_squares

        keys = list(surf.blocks) if keys is None else list(keys)
        if not keys:
            return
        sub = 3
        g = (np.arange(16 * sub) + 0.5) / sub
        ss, tt, ref, blk = [], [], [], []
        for b, (i, j) in enumerate(keys):
            bl = surf.blocks[(i, j)]
            tex = self.pats[bl.pattern].texel[bl.group]
            S, T = np.meshgrid(g + 16 * i, g + 16 * j)
            ss.append(S.ravel()); tt.append(T.ravel())
            ref.append(np.repeat(np.repeat(tex, sub, 0), sub, 1).ravel())
            blk.append(np.full(S.size, b))
        ss, tt, ref, blk = map(np.concatenate, (ss, tt, ref, blk))
        nb = len(keys)
        H0 = surf.H / surf.H[2, 2]
        # The 8 numbers move the grid by about a pixel each near the blocks used.
        ci, cj = np.mean([k[0] for k in keys]), np.mean([k[1] for k in keys])
        C = np.array([[1, 0, 16 * ci + 8], [0, 1, 16 * cj + 8], [0, 0, 1.0]])   # centre of the blocks used
        Hc = H0 @ C
        Hc = Hc / Hc[2, 2]
        span = 16.0 * (1 + np.sqrt(nb))
        w2 = 1.0 / max(np.hypot(Hc[0, 0], Hc[1, 0]) * span, 1e-6)

        def make(p):
            d = np.array([[p[0] / span, p[1] / span, p[4]],
                          [p[2] / span, p[3] / span, p[5]],
                          [p[6] * w2 / span, p[7] * w2 / span, 0.0]])
            return (Hc + d) @ np.linalg.inv(C)

        def resid(p):
            X, Y, W = _apply(make(p), ss, tt)
            ok = (W > 0) & (X >= 1) & (Y >= 1) & (X < self.w - 1) & (Y < self.h - 1)
            val = _sample(self.lum, np.where(ok, X, 1), np.where(ok, Y, 1))
            out = np.zeros_like(val)
            for b in range(nb):   # gain and offset per block (light, shade, tint)
                m = (blk == b) & ok
                if m.sum() < 20:
                    continue
                A = np.stack([ref[m], np.ones(m.sum())], 1)
                coef, *_ = np.linalg.lstsq(A, val[m], rcond=None)
                out[m] = val[m] - A @ coef
            return out

        p = least_squares(resid, np.zeros(8), diff_step=None, x_scale=1.0, max_nfev=60,
                          method="trf", loss="soft_l1", f_scale=0.02).x
        surf.H = make(p)

    def grow(self, surf: Surface, accept: float = 0.6, margin: float = 0.08, max_blocks: int = 600):
        """From the blocks read, steps to the touching blocks in every direction."""
        steps = ((1, 0), (-1, 0), (0, 1), (0, -1))
        todo = [(i + a, j + b) for (i, j) in surf.blocks for a, b in steps]
        tried = set(surf.blocks)
        added = 0
        while todo and len(surf.blocks) < max_blocks:
            key = todo.pop(0)
            if key in tried:
                continue
            tried.add(key)
            bl = self.classify(surf.H, *key)
            if bl is None or bl.score < accept or bl.margin < margin:
                continue
            surf.blocks[key] = bl
            added += 1
            todo += [(key[0] + a, key[1] + b) for a, b in steps]
            if added in (1, 3, 6) or added % 10 == 0:
                # keep the grid on the texel borders as the surface grows, fitted to the
                # blocks around the newest one
                near = sorted(surf.blocks, key=lambda q: abs(q[0] - key[0]) + abs(q[1] - key[1]))[:9]
                self.refine(surf, near)
        return surf

    def mark(self, surf: Surface):
        from PIL import Image, ImageDraw

        im = Image.new("L", (self.w, self.h))
        d = ImageDraw.Draw(im)
        for (i, j) in surf.blocks:
            d.polygon([tuple(p) for p in surf.corners(i, j)], fill=255)
        self.covered |= np.asarray(im) > 0

    def read(self, cam, tops, step: int = 48, max_surfaces: int = 16, min_blocks: int = 2,
             progress=lambda m: None) -> list:
        """Reads the tops on each height in `tops` (highest first: those are nearer
        when looking down, and hide what is behind them)."""
        out = []
        for top in sorted(set(tops), reverse=True):
            if top >= cam.y:
                continue
            for cy in range(self.h - step // 2, 0, -step):   # near ground first
                for cx in range(step // 2, self.w, step):
                    if len(out) >= max_surfaces:
                        return out
                    if self.covered[cy, cx]:
                        continue
                    surf = self.seed(cam, top, cx, cy)
                    if surf is None:
                        continue
                    self.refine(surf)
                    bl = self.classify(surf.H, 0, 0)
                    if bl is None or bl.score < 0.7:
                        continue
                    surf.blocks[(0, 0)] = bl
                    self.grow(surf)
                    if len(surf.blocks) < min_blocks:
                        continue
                    self.mark(surf)
                    out.append(surf)
                    progress(f"Read {sum(len(s.blocks) for s in out)} block tops texel by texel")
        return out


def read_tops(img, cam, assets, tops, pats=None, progress=lambda m: None):
    """{block position: (spec, variant indices it can be, picture corners TL TR BR BL)}
    for every grass or stone top read texel by texel, and the surfaces."""
    pats = pats or patterns(assets)
    surfaces = Reader(img, pats).read(cam, tops, progress=progress)
    out = {}
    for s in surfaces:
        for (i, j), bl in s.blocks.items():
            pat = pats[bl.pattern]
            out[s.pos(i, j)] = (pat.spec, pat.groups[bl.group], s.corners(i, j))
    return out, surfaces


def adjust_to_texels(cam, found: dict):
    """The camera (angles, FOV, position) that puts every top read where its
    texels say it is."""
    from dataclasses import replace

    from scipy.optimize import least_squares

    from .geometry import face_corners_world

    if len(found) < 4:
        return cam
    W = np.concatenate([face_corners_world(p, "up") for p in found])
    Q = np.concatenate([v[2] for v in found.values()])

    def make(p):
        return replace(cam, yaw=cam.yaw + p[0], pitch=cam.pitch + p[1], fov=cam.fov + p[2],
                       x=cam.x + p[3], y=cam.y + p[4], z=cam.z + p[5])

    def resid(p):
        px, d = make(p).project(W)
        return np.where(np.repeat(d, 2) > 0.05, (px - Q).ravel(), 50.0)

    res = least_squares(resid, np.zeros(6), diff_step=1e-4, loss="soft_l1", f_scale=3.0, max_nfev=200)
    new = make(res.x)
    return new if 1 <= new.fov <= 170 else cam
