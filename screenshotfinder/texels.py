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
from scipy import ndimage

from .gpu import card, drop
from .parallel import run_parallel

from .variants import equivalence_groups, random_variants, render_face

# The blocks read this way: grass block tops and stone.
KNOWN = (("minecraft:grass_block", "snowy=false"), ("minecraft:stone", None))

# Names before the 1.13 flattening (1.8.9 - 1.12.2 jars).
OLD_NAMES = {"minecraft:grass_block": ("minecraft:grass",)}

# Every other full block whose top the game turns at random (checked against the
# 26.4 blockstates: a list of models to pick from). Read once the camera is known,
# where it is clear which faces are tops (the side of a dirt cliff shows the same
# texture as a dirt top). Blocks the version doesn't have are skipped.
MORE = (("minecraft:dirt", None), ("minecraft:sand", None), ("minecraft:red_sand", None),
        ("minecraft:mycelium", "snowy=false"), ("minecraft:podzol", "snowy=false"),
        ("minecraft:rooted_dirt", None), ("minecraft:netherrack", None), ("minecraft:bedrock", None),
        ("minecraft:deepslate", "axis=y")) + tuple(
    (f"minecraft:{c}_concrete_powder", None) for c in (
        "white", "light_gray", "gray", "black", "brown", "red", "orange", "yellow",
        "lime", "green", "cyan", "light_blue", "blue", "purple", "magenta", "pink"))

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
    def chroma(self) -> np.ndarray:
        """Mean colour with brightness taken out (light level and shade change brightness only)."""
        c = self.rgb.reshape(-1, 3).mean(axis=0)
        return c / max(c.sum(), 1e-9)

    @property
    def texel(self) -> np.ndarray:
        return self.rgb @ LUM


def patterns(assets, blocks=KNOWN) -> list[Pattern]:
    out = []
    for name, state in blocks:
        rv = None
        for nm in (name,) + OLD_NAMES.get(name, ()):
            try:
                rv = random_variants(assets, nm, state)
            except Exception:       # no such block in this version
                rv = None
            if rv:
                name = nm
                break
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

def _colour_mean_fits_all(pat, c: np.ndarray) -> np.ndarray:
    """Reader._colour_mean_fits for many mean colours (rows of c) at once."""
    m = c.mean(axis=1)
    if pat.tinted:      # grass: coloured by the biome, more green than blue
        sat = (c.max(axis=1) - c.min(axis=1)) / np.maximum(m, 1e-9)
        ok = (sat > 0.15) & (c[:, 1] >= c[:, 2])
    else:               # the texture's own colour, any brightness (video shifts it a little)
        ch = c / np.maximum(c.sum(axis=1, keepdims=True), 1e-9)
        ok = np.abs(ch - pat.chroma).max(axis=1) < 0.04
    return ok & (m >= 0.03)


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
    small: bool = False  # read pixel by pixel (texels under ~1.5 px): borders less exact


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
    turn: int = 0       # the blocks' textures show turned this many quarter turns on (s, t)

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
        self.small_ok = False
        # every rotation of every block, also turned on the screen grid (k quarter turns):
        # without a camera the grid's s and t can point any way along the block's sides
        self.rows = [(p, g, k) for k in range(4) for p, pat in enumerate(pats) for g in range(len(pat.groups))]
        self.table = np.array([np.rot90(pats[p].texel[g], k).ravel() for p, g, k in self.rows], dtype=np.float64)
        d = np.abs(self.table[:, None, :] - self.table[None, :, :]).max(axis=2)
        self.same = d < 1e-4     # rows that show the very same picture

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

    def read_texels_many(self, Hs: np.ndarray, s0: int, t0: int, n: int, sub: int = 2):
        """read_texels for many maps (Hs: (k, 3, 3)) at once."""
        g = (np.arange(n * sub) + 0.5) / sub
        S, T = np.meshgrid(g + s0, g + t0)

        def apply(S, T):
            X = Hs[:, 0, 0, None, None] * S + Hs[:, 0, 1, None, None] * T + Hs[:, 0, 2, None, None]
            Y = Hs[:, 1, 0, None, None] * S + Hs[:, 1, 1, None, None] * T + Hs[:, 1, 2, None, None]
            W = Hs[:, 2, 0, None, None] * S + Hs[:, 2, 1, None, None] * T + Hs[:, 2, 2, None, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                return X / W, Y / W, W

        k = len(Hs)
        X, Y, W = apply(S, T)
        ok = (W > 0) & (X >= 1) & (Y >= 1) & (X < self.w - 1) & (Y < self.h - 1)
        Xc, Yc = np.where(ok, X, 1), np.where(ok, Y, 1)
        lum = _sample(self.lum, Xc, Yc).reshape(k, n, sub, n, sub).mean(axis=(2, 4))
        rgb = np.stack([_sample(self.img[..., c], Xc, Yc) for c in range(3)], -1)
        rgb = rgb.reshape(k, n, sub, n, sub, 3).mean(axis=(2, 4))
        okt = ok.reshape(k, n, sub, n, sub).all(axis=(2, 4))
        c = np.arange(n) + 0.5
        Sc, Tc = np.meshgrid(c + s0, c + t0)
        cx, cy, _ = apply(Sc, Tc)
        ux, uy, _ = apply(Sc + 1, Tc)
        vx, vy, _ = apply(Sc, Tc + 1)
        size = np.minimum(np.hypot(ux - cx, uy - cy), np.hypot(vx - cx, vy - cy))
        okt &= size >= self.min_px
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
        return bool(_colour_mean_fits_all(pat, np.asarray(c, dtype=np.float64)[None])[0])

    def match(self, lum, ok, turn: int = 0):
        """Correlation of the texels read with each remembered rotation (seen with the
        grid turned `turn` quarter turns), using only the readable texels."""
        m = ok.ravel().astype(np.float64)
        n = max(m.sum(), 1.0)
        x = lum.ravel().astype(np.float64)
        xm = (x * m).sum() / n
        table = self.table[self._turn(turn)]
        rm = (table * m).sum(axis=1) / n
        xc = (x - xm) * m
        rc = (table - rm[:, None]) * m
        num = rc @ xc
        den = np.sqrt((rc * rc).sum(axis=1) * (xc * xc).sum()) + 1e-12
        return num / den

    def _turn(self, turn: int):
        return [r for r, (_, _, k) in enumerate(self.rows) if k == turn]

    def classify(self, H, i: int, j: int, min_texels: int = 96, turn: int = 0):
        lum, rgb, ok = self.read_block(H, i, j)
        if ok.sum() < min_texels:
            # Texels under ~1.5 px (far away, or a screenshare at 720p): compare the
            # block pixel by pixel with each rotation drawn at that size instead
            # (only once the grid is settled: their borders can't pull it).
            return self.classify_pixels(H, i, j, turn) if self.small_ok else None
        rows = self._turn(turn)
        sc = self.match(lum, ok, turn)
        fits = [k for k, r in enumerate(rows) if self._colour_fits(self.pats[self.rows[r][0]], rgb, ok)]
        if not fits:
            return None
        best = max(fits, key=lambda k: sc[k])
        second = max((sc[k] for k in range(len(sc)) if not self.same[rows[best], rows[k]]), default=-1.0)
        p, g, _ = self.rows[rows[best]]
        return Block(p, g, float(sc[best]), float(sc[best] - second), int(ok.sum()))

    def classify_pixels(self, H, i: int, j: int, turn: int = 0, min_px: int = 40, sub: int = 3,
                        blur: float = 0.6):
        """classify() for blocks drawn small: every pixel of the block's top, each
        rotation averaged over that pixel's area and softened like the picture."""
        X, Y, W = _apply(H, np.array([16 * i, 16 * i + 16, 16 * i + 16, 16 * i]), np.array([16 * j, 16 * j, 16 * j + 16, 16 * j + 16]))
        if (W <= 0).any():
            return None
        x0, x1 = int(np.floor(X.min())) - 1, int(np.ceil(X.max())) + 1
        y0, y1 = int(np.floor(Y.min())) - 1, int(np.ceil(Y.max())) + 1
        if x0 < 0 or y0 < 0 or x1 > self.w or y1 > self.h or (x1 - x0) * (y1 - y0) > 4000:
            return None
        Hi = np.linalg.inv(H)
        o = (np.arange(sub) + 0.5) / sub
        xs = (np.arange(x0, x1)[None, :, None, None] + o[None, None, None, :])
        ys = (np.arange(y0, y1)[:, None, None, None] + o[None, None, :, None])
        xs, ys = np.broadcast_arrays(xs, ys)
        S, T, _ = _apply(Hi, xs, ys)
        S, T = S - 16 * i, T - 16 * j
        inside = (S >= 0) & (S < 16) & (T >= 0) & (T < 16)
        full = inside.all(axis=(2, 3)) & ~self.covered[y0:y1, x0:x1]
        if full.sum() < min_px:
            return None
        idx = (np.clip(T, 0, 15.999).astype(int) * 16 + np.clip(S, 0, 15.999).astype(int))
        rows = self._turn(turn)
        table = self.table[rows]                                    # (R, 256)
        ref = table[:, idx].mean(axis=(3, 4))                       # (R, h, w)
        if blur > 0:
            wgt = ndimage.gaussian_filter(inside.mean(axis=(2, 3)), blur)
            ref = np.stack([ndimage.gaussian_filter(r * inside.mean(axis=(2, 3)), blur) for r in ref]) / np.maximum(wgt, 1e-6)
        m = full.ravel()
        x = self.lum[y0:y1, x0:x1].ravel()[m].astype(np.float64)
        R = ref.reshape(len(rows), -1)[:, m]
        xc = x - x.mean()
        rc = R - R.mean(axis=1, keepdims=True)
        sc = (rc @ xc) / (np.sqrt((rc * rc).sum(1) * (xc * xc).sum()) + 1e-12)
        mean = self.img[y0:y1, x0:x1].reshape(-1, 3)[m].mean(axis=0)
        fits = [k for k, r in enumerate(rows) if self._colour_mean_fits(self.pats[self.rows[r][0]], mean)]
        if not fits:
            return None
        best = max(fits, key=lambda k: sc[k])
        second = max((sc[k] for k in range(len(sc)) if not self.same[rows[best], rows[k]]), default=-1.0)
        p, g, _ = self.rows[rows[best]]
        return Block(p, g, float(sc[best]), float(sc[best] - second), int(m.sum()), small=True)

    # -- one surface

    def seed(self, cam, top: int, cx: float, cy: float, reach: int = 6,
             min_score: float = 0.7, min_margin: float = 0.1):
        """Finds the block top at height `top` under pixel (cx, cy): which rotation
        it shows and exactly where its borders are (within `reach` texels of where
        the camera guess puts them)."""
        start = self._seed_start(cam, top, cx, cy)
        if start is None:
            return None
        bx, bz, H0 = start
        found = self._window_search(H0, reach, self._turn(0), min_score, min_margin)
        if found is None:
            return None
        bl, ds, dt, _ = found
        surf = Surface(top, bx, bz, _shift(H0, ds, dt))
        surf.blocks[(0, 0)] = bl
        return surf

    def _seed_start(self, cam, top: int, cx: float, cy: float):
        """The block (bx, bz) the camera puts under pixel (cx, cy) at height `top`,
        and its texel-to-pixel map."""
        f, r, u = cam.basis()
        ray = f + (cx - cam.width / 2) / cam.focal * r - (cy - cam.height / 2) / cam.focal * u
        if ray[1] >= -1e-6 or top >= cam.y:
            return None
        k = (top - cam.y) / ray[1]
        x, z = cam.x + k * ray[0], cam.z + k * ray[2]
        bx, bz = int(np.floor(x)), int(np.floor(z))
        return bx, bz, plane_homography(cam, top, bx, bz)

    def seeds_on_card(self, gpu, cam, top: int, spots, reach: int = 6, min_score: float = 0.7,
                      min_margin: float = 0.1):
        """seed() for many spots at once, the texel comparison done on the graphics
        card. Returns {spot: Surface or None}."""
        rows = self._turn(0)
        n, side = 16 + 2 * reach, 2 * reach + 1
        starts = [(sp, st) for sp in spots if (st := self._seed_start(cam, top, *sp)) is not None]
        out = {sp: None for sp in spots}
        if not starts:
            return out
        if getattr(gpu, "image_of", None) is not self:
            gpu.set_image(self.img, self.lum)
            gpu.image_of = self
        used = sorted({self.rows[r][0] for r in rows})
        pats = np.zeros((max(used) + 1, 4), np.float32)
        for p in used:
            pats[p] = (1.0 if self.pats[p].tinted else 0.0, *self.pats[p].chroma)
        ids = np.array([min(j for j in range(len(rows)) if self.same[rows[i]][rows[j]]) for i in range(len(rows))])
        info = np.stack([np.array([self.rows[r][0] for r in rows]), ids], 1)
        res = gpu.windows(np.array([st[2] for _, st in starts]).reshape(-1, 9), self.covered, self.table[rows],
                          info, pats, n, side, -reach, -reach, self.min_px, 160)
        shifts = [(ds, dt) for dt in range(-reach, reach + 1) for ds in range(-reach, reach + 1)]
        for (sp, (bx, bz, H0)), w in zip(starts, res):
            valid = w[:, 0] > -1.5
            if not valid.any():
                continue
            best = np.where(valid, w[:, 0], -np.inf)
            wi = int(np.argmax(best))
            score = float(w[wi, 0])
            margin = score - float(w[wi, 2]) if w[wi, 2] > -1e29 else 1.0
            others = np.delete(best, wi)
            others = others[np.isfinite(others)]
            if score < min_score or margin < min_margin or (others.size and score - others.max() < min_margin / 2):
                continue
            p, g, _ = self.rows[rows[int(w[wi, 1])]]
            ds, dt = shifts[wi]
            surf = Surface(top, bx, bz, _shift(H0, ds, dt))
            surf.blocks[(0, 0)] = Block(p, g, score, margin, int(w[wi, 3]))
            out[sp] = surf
        return out

    def _window_search(self, H0, reach: int, rows: list, min_score: float, min_margin: float):
        """Reads the texels around H0's texel (0, 0) once; every way a block's 16 x 16
        texels can sit within `reach` texels of there is a window of that read. Finds
        the window and remembered rotation that fit best: (block, ds, dt, turn)."""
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
        table = self.table[rows]
        sl = M @ table.T
        sll = M @ (table ** 2).T
        cov = Xc @ table.T
        vx = (Xc * Xc).sum(1, keepdims=True)
        vl = sll - sl * sl / cnt[:, None]
        sc = cov / np.sqrt(np.maximum(vx * vl, 1e-18))
        # colour of each window decides grass or stone
        mean = (C * M[:, None, :]).sum(2) / cnt[:, None]
        fits = {}
        for r, row in enumerate(rows):
            pat = self.pats[self.rows[row][0]]
            if id(pat) not in fits:
                fits[id(pat)] = _colour_mean_fits_all(pat, mean)
            sc[~fits[id(pat)], r] = -1.0
        flat = int(np.argmax(sc))
        w_, r_ = divmod(flat, sc.shape[1])
        score = float(sc[w_, r_])
        # runner-up: another texture (a turned copy of the same picture doesn't count)
        differ = ~self.same[rows[r_]][rows]
        rest = sc[w_][differ]
        margin = score - float(rest.max()) if rest.size else 1.0
        others = np.delete(sc.max(axis=1), w_)
        if score < min_score or margin < min_margin or (others.size and score - others.max() < min_margin / 2):
            return None
        ds, dt = shifts[w_]
        p, g, k = self.rows[rows[r_]]
        return Block(p, g, score, margin, int(cnt[w_])), int(ds), int(dt), k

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
            tex = np.rot90(self.pats[bl.pattern].texel[bl.group], surf.turn)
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

    def grow_small(self, surf: Surface):
        """After the grid is settled: also the far tops too small to read texel by texel."""
        self.small_ok = True
        try:
            self.grow(surf, refine=False)
        finally:
            self.small_ok = False

    def grow(self, surf: Surface, accept: float = 0.6, margin: float = 0.08, max_blocks: int = 600,
             refine: bool = True):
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
            bl = self.classify(surf.H, *key, turn=surf.turn)
            # a clear lead over every other texture counts even when blur lowers the score
            if bl is None or not ((bl.score >= accept and bl.margin >= margin) or (bl.score >= 0.35 and bl.margin >= 0.25)):
                continue
            surf.blocks[key] = bl
            added += 1
            todo += [(key[0] + a, key[1] + b) for a, b in steps]
            if refine and (added in (1, 3, 6) or added % 10 == 0):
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
            spots = [(cx, cy) for cy in range(self.h - step // 2, 0, -step)   # near ground first
                     for cx in range(step // 2, self.w, step) if not self.covered[cy, cx]]
            # The seeds don't depend on each other: look for them on every core at once.
            seeds = None
            gpu = card() if len(self.pats) <= 32 else None
            if gpu is not None:
                try:
                    seeds = self.seeds_on_card(gpu, cam, top, spots)
                except Exception:       # a card that fails once isn't asked again
                    drop()
            if seeds is None:
                seeds = dict(zip(spots, run_parallel(lambda s: self.seed(cam, top, *s), spots)))
            for cx, cy in spots:
                if len(out) >= max_surfaces:
                    return out
                if self.covered[cy, cx]:
                    continue
                surf = seeds[(cx, cy)]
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
                self.grow_small(surf)
                self.mark(surf)
                out.append(surf)
                progress(f"Read {sum(len(s.blocks) for s in out)} block tops texel by texel")
        return out


# ---------------------------------------------------------------- no camera at all

def texel_blobs(img8: np.ndarray, min_area: int = 9, max_area: int = 6000, tol: int = 1):
    """Spots of one colour: each pixel joined to the touching pixels of (almost) the
    same colour. A spot shaped like a four-sided cell is one texel; its sides give
    the texel grid there. Returns [(centre, u, v, area)], biggest spots first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a = np.asarray(img8)[..., :3].astype(np.int16)
    h, w = a.shape[:2]
    idx = np.arange(h * w).reshape(h, w)
    right = (np.abs(a[:, 1:] - a[:, :-1]).max(axis=2) <= tol)
    down = (np.abs(a[1:] - a[:-1]).max(axis=2) <= tol)
    rows = np.concatenate([idx[:, :-1][right], idx[:-1][down]])
    cols = np.concatenate([idx[:, 1:][right], idx[1:][down]])
    g = coo_matrix((np.ones(rows.size, np.int8), (rows, cols)), shape=(h * w, h * w))
    n, lab = connected_components(g, directed=False)
    area = np.bincount(lab, minlength=n)
    keep = np.nonzero((area >= min_area) & (area <= max_area))[0]
    if not keep.size:
        return []
    ys, xs = np.divmod(np.arange(h * w), w)
    sel = np.isin(lab, keep)
    order = np.argsort(lab[sel], kind="stable")
    L, X, Y = lab[sel][order], xs[sel][order] + 0.5, ys[sel][order] + 0.5
    starts = np.searchsorted(L, keep)
    ends = np.searchsorted(L, keep, side="right")
    out = []
    for k, s0, s1 in zip(keep, starts, ends):
        q = _cell(np.stack([X[s0:s1], Y[s0:s1]], 1), area[k])
        if q is not None:
            out.append((*q, int(area[k])))
    out.sort(key=lambda t: -t[3])
    return out


def _cell(pts: np.ndarray, area: int):
    """(centre, u, v) of a spot that fills a parallelogram, else None."""
    from scipy.spatial import ConvexHull, QhullError

    # corners of the pixels, so a texel's spot reaches its real borders
    c = np.concatenate([pts + d for d in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))])
    try:
        hull = c[ConvexHull(c).vertices]
    except (QhullError, ValueError):
        return None
    e = np.roll(hull, -1, axis=0) - hull
    ln = np.hypot(e[:, 0], e[:, 1])
    ang = np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 180
    # the two side directions: the longest total hull length, then the next one away from it
    hist = np.zeros(180)
    np.add.at(hist, ang.astype(int) % 180, ln)
    sm = hist + np.roll(hist, 1) + np.roll(hist, -1) + np.roll(hist, 2) + np.roll(hist, -2)
    a1 = int(np.argmax(sm))
    d = np.abs((np.arange(180) - a1 + 90) % 180 - 90)
    sm2 = np.where(d >= 30, sm, 0)
    a2 = int(np.argmax(sm2))
    if sm2[a2] <= 0 or (sm[a1] + sm2[a2]) < 0.7 * ln.sum():
        return None

    def mean_dir(a0):
        m = np.abs((ang - a0 + 90) % 180 - 90) <= 3
        if not m.any():
            return np.array([np.cos(np.radians(a0)), np.sin(np.radians(a0))])
        v = e[m] * np.where((e[m] @ [np.cos(np.radians(a0)), np.sin(np.radians(a0))]) < 0, -1, 1)[:, None]
        v = v.sum(axis=0)
        return v / np.linalg.norm(v)

    d1, d2 = mean_dir(a1), mean_dir(a2)
    n1 = np.array([-d1[1], d1[0]])
    n2 = np.array([-d2[1], d2[0]])
    # side vectors: U along d1 spans the extent measured across d2, and the other way
    U = d1 * np.ptp(c @ n2) / abs(d1 @ n2)
    V = d2 * np.ptp(c @ n1) / abs(d2 @ n1)
    par = abs(U[0] * V[1] - U[1] * V[0])
    if par < 4 or not (0.8 <= area / par <= 1.2):
        return None
    if U[0] * V[1] - U[1] * V[0] < 0:   # right-handed on screen (tops seen from above)
        V = -V
    centre = c.mean(axis=0)
    hc = hull.mean(axis=0)
    return (hc if np.isfinite(hc).all() else centre), U, V


def _homography_fit(src, dst):
    from .classify import homography

    return homography(src, dst)


def _lattice(c, u, v, centres, areas, tree, w, h, rounds: int = 6):
    """Fits the texel grid to the one-texel spots around c: each spot's centre is a
    texel centre, so the spots near c (one texel big, like the start) must sit on
    the grid c + i u + j v. Grows outwards and lets the grid bend with perspective.
    Returns (H mapping texel coordinates (s, t) to pixels, spots agreeing) or None."""
    cell = abs(u[0] * v[1] - u[1] * v[0])
    if cell < 2:
        return None
    single = (areas >= 0.6 * cell) & (areas <= 1.6 * cell)
    H = np.array([[u[0], v[0], c[0]], [u[1], v[1], c[1]], [0, 0, 1.0]])   # (i, j) of texel centres
    reach = 4.0
    n_in = 0
    for _ in range(rounds):
        step = max(np.hypot(*H[:2, 0]), np.hypot(*H[:2, 1]))
        near = tree.query_ball_point(c, reach * step)
        near = [k for k in near if single[k]]
        if len(near) < 6:
            return None
        P = centres[near]
        try:
            Hi = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None
        q = Hi @ np.vstack([P.T, np.ones(len(P))])
        ij = (q[:2] / q[2]).T
        r = np.round(ij)
        ok = np.linalg.norm(ij - r, axis=1) < 0.2
        if ok.sum() < 6:
            return None
        n_in = int(ok.sum())
        src, dst = r[ok], P[ok]
        if n_in >= 12 and np.ptp(src[:, 0]) >= 3 and np.ptp(src[:, 1]) >= 3:
            H = _homography_fit(src, dst)
        else:
            A = np.hstack([src, np.ones((len(src), 1))])
            sol, *_ = np.linalg.lstsq(A, dst, rcond=None)
            H = np.array([[sol[0, 0], sol[1, 0], sol[2, 0]], [sol[0, 1], sol[1, 1], sol[2, 1]], [0, 0, 1.0]])
        reach *= 1.6
    if n_in < 6:
        return None
    # texel coordinates: s = i + 0.5 at the centre of texel i
    T = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1.0]])
    return H @ T, n_in



# ------------------------------------------------- grid from texel borders

# Video (a Discord screenshare) blurs and shifts colours, so spots of exactly one
# colour fall apart there. The borders between texels survive: near blocks show two
# families of straight, evenly spaced lines. Their directions and spacing give the
# texel grid at that spot.

def _angle_peaks(hist, k, min_sep):
    h = hist.copy(); out = []
    n = len(h)
    for _ in range(k):
        i = int(np.argmax(h))
        if h[i] <= 0: break
        out.append(i)
        for d in range(-min_sep, min_sep + 1):
            h[(i + d) % n] = 0
    return out

def grid_from_edges(mag, ang, cx, cy, R, min_d=4.0, max_d=60.0):
    """Local texel grid at (cx, cy) from the two families of straight texel borders:
    returns (corner, u, v) or None."""
    h, w = mag.shape
    y0, y1, x0, x1 = max(0, cy - R), min(h, cy + R), max(0, cx - R), min(w, cx + R)
    M = mag[y0:y1, x0:x1]; A = ang[y0:y1, x0:x1]
    if M.size < R * R: return None
    thr = np.percentile(M, 60)
    sel = M > thr
    wts = M[sel]; th = A[sel]
    hist = np.bincount((th / np.pi * 180).astype(int) % 180, weights=wts, minlength=180)
    hist = ndimage.gaussian_filter1d(hist, 2, mode='wrap')
    pk = _angle_peaks(hist, 2, 20)
    if len(pk) < 2: return None
    if min(hist[pk]) < 0.35 * max(hist[pk]): return None
    ys, xs = np.nonzero(sel); xs = xs + x0 + 0.5; ys = ys + y0 + 0.5
    lines = []
    for p in pk:
        phi = np.deg2rad(p + 0.5)
        d = np.abs(((th - phi) + np.pi / 2) % np.pi - np.pi / 2)
        m = d < np.deg2rad(10)
        if m.sum() < 30: return None
        # refine angle by weighted mean
        phi = phi + np.average(((th[m] - phi) + np.pi / 2) % np.pi - np.pi / 2, weights=wts[m])
        n = np.array([np.cos(phi), np.sin(phi)])
        t = xs[m] * n[0] + ys[m] * n[1]
        tc = cx * n[0] + cy * n[1]
        bins = np.arange(tc - R * 1.5, tc + R * 1.5, 0.5)
        prof, _ = np.histogram(t, bins=bins, weights=wts[m])
        prof = prof - prof.mean()
        ac = np.correlate(prof, prof, 'full')[len(prof) - 1:]
        lo, hi = int(min_d * 2), min(int(max_d * 2), len(ac) - 2)
        if hi <= lo + 2: return None
        seg = ac[lo:hi]
        # first strong local max
        cand = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1] and seg[i] > 0.3 * ac[0]]
        if not cand: return None
        i = cand[0]
        a_, b_, c_ = seg[i - 1], seg[i], seg[i + 1]
        off = 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_ + 1e-12)
        dd = (lo + i + off) / 2.0
        ph = np.angle(np.sum(wts[m] * np.exp(2j * np.pi * t / dd))) / (2 * np.pi) * dd
        lines.append((n, dd, ph))
    (n1, d1, p1), (n2, d2, p2) = lines
    e1 = np.array([-n1[1], n1[0]]); e2 = np.array([-n2[1], n2[0]])
    s12 = abs(e1 @ n2); s21 = abs(e2 @ n1)
    if s12 < 0.2 or s21 < 0.2: return None
    u = e1 * d2 / s12; v = e2 * d1 / s21
    # corner: lines n1.p = p1 + k1 d1, n2.p = p2 + k2 d2 near (cx, cy)
    c = np.array([cx, cy], float)
    k1 = np.round((c @ n1 - p1) / d1); k2 = np.round((c @ n2 - p2) / d2)
    A_ = np.array([n1, n2]); b = np.array([p1 + k1 * d1, p2 + k2 * d2])
    corner = np.linalg.solve(A_, b)
    if np.cross(np.append(u, 0), np.append(v, 0))[2] < 0: v = -v
    # The spacing found can be a fraction of the texel (a texel's own shading or a
    # second family of lines): texel borders lie on the lines and texel middles
    # between them, which holds only at the right spacing.
    u = u * _best_multiple(mag, corner, u, v)
    v = v * _best_multiple(mag, corner, v, u)
    return corner, u, v

def _best_multiple(mag, corner, a, b, reach: int = 3):
    """How many found steps `a` make one texel side: the multiple whose lines (along b)
    are much stronger edges than the lines halfway between them."""
    h, w = mag.shape
    best, ratio = 1, 0.0
    tb = np.linspace(-reach, reach, 25)
    for m in (1, 2, 3, 4):
        on, off = [], []
        for k in range(-reach, reach + 1):
            for frac, bucket in ((0.0, on), (0.5, off)):
                p = corner[None, :] + (k + frac) * m * a[None, :] + tb[:, None] * b[None, :]
                x, y = p[:, 0].astype(int), p[:, 1].astype(int)
                ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
                bucket.extend(mag[y[ok], x[ok]])
        if len(on) < 20 or len(off) < 20:
            continue
        r = float(np.mean(on)) / (float(np.mean(off)) + 1e-9)
        if r > ratio * 1.15:
            best, ratio = m, r
    return best


def _edges(img):
    a = np.asarray(img, np.float32)[..., :3]
    if a.max() > 1.5: a = a / 255
    l = ndimage.gaussian_filter(a @ np.array([0.299, 0.587, 0.114], np.float32), 0.7)
    gx = ndimage.sobel(l, 1); gy = ndimage.sobel(l, 0)
    return gx, gy, np.hypot(gx, gy), np.arctan2(gy, gx) % np.pi


def edge_grids(img, sizes=(64, 40)):
    """(corner, u, v) of the texel grid at spots all over the picture, from texel borders."""
    from scipy import ndimage  # noqa: F401  (used by the helpers)

    gx, gy, mag, ang = _edges(img)
    h, w = mag.shape
    out = []
    for R in sizes:
        for cy in range(R, h - R, R):
            for cx in range(R, w - R, R):
                g = grid_from_edges(mag, ang, cx, cy, R)
                if g is not None:
                    out.append((cx, cy, g))
    return out


def read_without_camera(img, assets, pats=None, max_seeds: int = 600, max_surfaces: int = 60, tol: int = 1,
                        min_blocks: int = 1, progress=lambda m: None, hidden=None) -> list:
    """Finds grass and stone tops from the colours alone: no camera, no FOV.

    A one-texel spot gives the texel grid there; the texels around it are read
    and looked up in the remembered rotations (every turn, every starting
    texel). A fit gives a whole block with its borders; from there the touching
    blocks are read in every direction, and the grid's perspective is fitted to
    their texel borders as it grows."""
    pats = pats or patterns(assets)
    img = np.asarray(img)
    img8 = (np.clip(img, 0, 1) * 255).round().astype(np.uint8) if img.dtype != np.uint8 else img
    rd = Reader(img8, pats)
    if hidden is not None:   # HUD: not the world
        rd.covered |= hidden
    blobs = texel_blobs(img8, tol=tol)
    from scipy.spatial import cKDTree

    centres = np.array([b[0] for b in blobs]) if blobs else np.zeros((0, 2))
    areas = np.array([b[3] for b in blobs], dtype=np.float64)
    tree = cKDTree(centres) if blobs else None
    out = []

    _, _, mag, _ = _edges(rd.img)

    def seeds():
        """Grid guesses: one-colour spots first (sharp screenshots), then texel
        borders (screenshares and other video). (H0, reach, min_score, min_margin)."""
        tries = 0
        for centre, u, v, area in blobs:
            if tries >= max_seeds:
                break
            x, y = int(centre[0]), int(centre[1])
            if not (0 <= x < rd.w and 0 <= y < rd.h) or rd.covered[y, x]:
                continue
            tries += 1
            # The spot may be several touching texels of the same colour: try it as 1 or 2
            # texels along each side, and keep the grid that the spots around it agree with.
            best = None
            for na in (1, 2):
                for nb in (1, 2):
                    uu, vv = u / na, v / nb
                    if min(np.hypot(*uu), np.hypot(*vv)) < rd.min_px:
                        continue
                    c0 = centre - (na - 1) / 2 * uu - (nb - 1) / 2 * vv
                    got = _lattice(c0, uu, vv, centres, areas, tree, rd.w, rd.h)
                    if got is not None and (best is None or got[1] > best[1]):
                        best = got
            if best is not None and best[1] >= 12:
                # spots of one colour can be part of a texel (stone shades inside a texel)
                H0 = best[0]
                X, Y, _ = _apply(H0, np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
                c = np.array([X[0], Y[0]])
                u, v = np.array([X[1], Y[1]]) - c, np.array([X[2], Y[2]]) - c
                mu, mv = _best_multiple(mag, c, u, v), _best_multiple(mag, c, v, u)
                yield H0 @ np.diag([mu, mv, 1.0]), 15, 0.6, 0.15
        if len(out) >= 3 and sum(len(s.blocks) for s in out) >= 30:
            return
        progress("Looking for texel borders (blurry or video screenshot)")
        for cx, cy, (c, u, v) in edge_grids(rd.img):
            if not rd.covered[cy, cx]:
                yield np.array([[u[0], v[0], c[0]], [u[1], v[1], c[1]], [0, 0, 1.0]]), 8, 0.45, 0.08

    for H0, reach, min_score, min_margin in seeds():
        if len(out) >= max_surfaces:
            break
        found = rd._window_search(H0, reach, list(range(len(rd.rows))), min_score, min_margin)
        if found is None:
            continue
        bl, ds, dt, turn = found
        surf = Surface(0, 0, 0, _shift(H0, ds, dt), turn=turn)
        surf.blocks[(0, 0)] = bl
        rd.refine(surf)
        again = rd.classify(surf.H, 0, 0, turn=turn)
        if again is None or again.score < 0.75:
            continue
        surf.blocks[(0, 0)] = again
        rd.grow(surf)
        if len(surf.blocks) < min_blocks:
            continue
        rd.refine(surf)
        rd.grow_small(surf)
        rd.mark(surf)
        out.append(surf)
        progress(f"Found {sum(len(s.blocks) for s in out)} block tops from their colours alone")
    out.sort(key=lambda s: -len(s.blocks))
    return out


def camera_from_surface(surf: Surface, width: int, height: int, fov: float | None = None, walls: bool = False):
    """The camera that sees a flat surface of blocks the way its texel grid shows
    it: angles, FOV and the eye's place above the surface (surface tops at y = 0,
    block (0, 0) of the surface at x 0..1, z 0..1; s along +x, t along +z).

    Square texels on a flat surface only look like this through one lens, so the
    FOV comes out of the grid itself. Returns None looking (almost) straight down,
    where every FOV looks the same. With `walls`: [("top" or "wallN", camera)] for
    the surface being a top or a wall, see _wall_cameras."""
    import math

    from .geometry import Camera

    Cm = np.array([[1, 0, -width / 2], [0, -1, height / 2], [0, 0, 1.0]])
    B = Cm @ surf.H
    b1, b2, b3 = B[:, 0], B[:, 1], B[:, 2]
    if fov is None:
        # r1 . r2 = 0 and |r1| = |r2| (the texel's two sides are square in the world)
        eqs = []
        den1 = b1[2] * b2[2]
        if abs(den1) > 1e-12:
            eqs.append(-(b1[0] * b2[0] + b1[1] * b2[1]) / den1)
        den2 = b2[2] ** 2 - b1[2] ** 2
        if abs(den2) > 1e-12:
            eqs.append((b1[0] ** 2 + b1[1] ** 2 - b2[0] ** 2 - b2[1] ** 2) / den2)
        f2 = [e for e in eqs if e > 0]
        if not f2:
            return None
        # weight by how well each is measured (larger perspective terms)
        f = float(np.sqrt(np.median(f2)))
        fov = math.degrees(2 * math.atan(height / 2 / f))
        if not (10 <= fov <= 170):
            return None
    f = (height / 2) / math.tan(math.radians(fov) / 2)
    Kinv = np.diag([1 / f, 1 / f, 1.0])
    a1, a2, a3 = Kinv @ b1, Kinv @ b2, Kinv @ b3
    mu = 16 * 0.5 * (np.linalg.norm(a1) + np.linalg.norm(a2))
    if (a3 / mu)[2] < 0:
        mu = -mu
    rx = a1 / mu * 16
    rz = a2 / mu * 16
    rx /= np.linalg.norm(rx)
    rz -= rx * (rz @ rx)
    rz /= np.linalg.norm(rz)
    ry = -np.cross(rz, rx)         # world y = z x x; (right, up, forward) is a left-handed frame
    R = np.stack([rx, ry, rz], 1)  # camera coords of the world axes (columns)
    t = a3 / mu                    # camera coords of the surface origin
    eye = -R.T @ t                 # world position of the eye (origin at the surface corner)
    if walls:
        return _wall_cameras(R, eye, width, height, fov)
    if eye[1] <= 0:
        return None
    # camera frame here is (right, up, forward); its forward axis in world coordinates
    fw = R.T @ np.array([0, 0, 1.0])
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -fw[1]))))
    yaw = math.degrees(math.atan2(-fw[0], fw[2]))
    return Camera(float(eye[0]), float(eye[1]), float(eye[2]), yaw=yaw, pitch=pitch,
                  width=width, height=height, fov=float(fov))


def _wall_cameras(R, eye, width, height, fov, max_roll: float = 0.2):
    """Cameras for the surface being a block top or a wall. A stone wall shows the
    same texels as a stone top, so the grid alone can't tell. Minecraft's camera never
    rolls: only the readings that keep the horizon level are kept, most level first."""
    import math

    from .geometry import Camera

    I = np.eye(3)
    rots = {"top": I}
    for name, axis in (("wall", 0), ("wall", 2)):
        for sgn in (1, -1):
            c, s_ = 0.0, float(sgn)
            if axis == 0:   # about x: y -> +-z
                Q = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
            else:           # about z: y -> -+x
                Q = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
            rots[f"{name}{len(rots)}"] = Q
    out = []
    for name, Q in rots.items():
        R2 = R @ Q.T
        right = R2.T @ np.array([1.0, 0, 0])
        fw = R2.T @ np.array([0, 0, 1.0])
        roll = abs(right[1])
        if roll > max_roll:
            continue
        e = Q @ eye
        if name == "top" and e[1] <= 0:
            continue
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -fw[1]))))
        yaw = math.degrees(math.atan2(-fw[0], fw[2]))
        out.append((roll, name, Camera(float(e[0]), float(e[1]), float(e[2]), yaw=yaw, pitch=pitch,
                                       width=width, height=height, fov=float(fov))))
    out.sort(key=lambda t: t[0])
    return [(name, cam) for _, name, cam in out]


def fov_from_blocks(surfaces: list, width: int, height: int, start_fov: float):
    """The FOV that makes every block found look like a flat, square, level block
    top at once (all of them share the camera's angles; each sits wherever it is).
    Each block on its own says little about the FOV; together they pin it down."""
    import math

    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    ref = max(surfaces, key=lambda s_: len(s_.blocks))
    cam = camera_from_surface(ref, width, height, start_fov)
    if cam is None:
        return None
    f0 = (height / 2) / math.tan(math.radians(start_fov) / 2)
    Cm = np.array([[1, 0, -width / 2], [0, -1, height / 2], [0, 0, 1.0]])

    def rot_of(f):
        # camera coords of the world axes from the reference surface (as in camera_from_surface)
        B = Cm @ ref.H
        Kinv = np.diag([1 / f, 1 / f, 1.0])
        a1, a2 = Kinv @ B[:, 0], Kinv @ B[:, 1]
        rx = a1 / np.linalg.norm(a1)
        rz = a2 - rx * (a2 @ rx)
        rz /= np.linalg.norm(rz)
        return np.stack([rx, -np.cross(rz, rx), rz], 1)

    R0 = rot_of(f0)
    g = np.array([0.0, 8.0, 16.0])
    S_, T_ = np.meshgrid(g, g)
    S_, T_ = S_.ravel(), T_.ravel()
    blocks = []   # (seen pixels (9, 2), its own place in camera coords to start from)
    for surf in surfaces:
        for (i, j) in [k for k, b in surf.blocks.items() if not b.small]:
            Hb = _shift(surf.H, 16 * i, 16 * j)
            x, y, _ = _apply(Hb, S_, T_)
            pts = np.stack([x, y], 1)
            if not np.isfinite(pts).all():
                continue
            # where the block's corner is, in camera coords: from its picture and size
            B = Cm @ Hb
            Kinv = np.diag([1 / f0, 1 / f0, 1.0])
            a1, a3 = Kinv @ B[:, 0], Kinv @ B[:, 2]
            mu = 16 * np.linalg.norm(a1)
            t = a3 / mu
            if t[2] < 0:
                t = -t
            blocks.append((pts, t, Kinv @ B[:, 0] / np.linalg.norm(Kinv @ B[:, 0]), Kinv @ B[:, 1]))
    if len(blocks) < 3:
        return None
    # Which way round each block lies (the grid of a block found on its own can start at
    # any of its four corners): the turn whose s side lines up with the reference's.
    turns = []
    for _, _, d1, d2 in blocks:
        cand = [R0[:, 0], R0[:, 2], -R0[:, 0], -R0[:, 2]]
        turns.append(int(np.argmax([d1 @ c for c in cand])))
    nb = len(blocks)

    def model(p):
        f = f0 * math.exp(p[0])
        R = Rotation.from_rotvec(p[1:4]).as_matrix() @ R0
        out = []
        for b, (pts, _, _, _) in enumerate(blocks):
            t = p[4 + 3 * b: 7 + 3 * b]
            s, tt = S_ / 16, T_ / 16
            for _ in range(turns[b]):     # the block's s side is world -z, -x or +z instead of +x
                s, tt = tt, 1 - s
            P = (R @ np.stack([s, np.zeros_like(s), tt])).T + t
            z = np.where(P[:, 2] < 1e-3, 1e-3, P[:, 2])
            X = width / 2 + f * P[:, 0] / z
            Y = height / 2 - f * P[:, 1] / z
            out.append(np.stack([X - pts[:, 0], Y - pts[:, 1]], 1).ravel())
        return np.concatenate(out)

    p0 = np.concatenate([[0, 0, 0, 0]] + [b[1] for b in blocks])
    res = least_squares(model, p0, loss="soft_l1", f_scale=2.0, max_nfev=400)
    f = f0 * math.exp(res.x[0])
    fov = math.degrees(2 * math.atan(height / 2 / f))
    return fov if 10 <= fov <= 170 else None


def turned(cam, k: int):
    """The same view with the world turned k quarter turns about the vertical: the
    camera can't tell which block side is north, so all four are tried."""
    from dataclasses import replace

    x, z = cam.x, cam.z
    for _ in range(k % 4):
        x, z = -z, x
    return replace(cam, x=x, z=z, yaw=cam.yaw + 90 * k)


def read_tops(img, cam, assets, tops, pats=None, progress=lambda m: None, hidden=None):
    """{block position: (spec, variant indices it can be, picture corners TL TR BR BL)}
    for every grass or stone top read texel by texel, and the surfaces."""
    pats = pats or patterns(assets)
    rd = Reader(img, pats)
    if hidden is not None:   # HUD: not the world
        rd.covered |= hidden
    surfaces = rd.read(cam, tops, progress=progress)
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
    # Only tops big enough to be read texel by texel (texels of 1.5 px and up): the
    # small far ones are told apart by their look, but their borders are less exact.
    def side(q):
        q = np.asarray(q, dtype=float)
        return float(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1).min())

    big = {p: v for p, v in found.items() if side(v[2]) >= 24}
    if len(big) >= 4:
        found = big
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
