"""Finds the camera's yaw, pitch and field of view from the picture alone.

Every edge in a Minecraft world (block edges and the pixel-art texel edges
inside textures) runs along the x, y or z axis. For a guessed camera, each
axis has a vanishing point, and at every straight edge segment along that axis
must point towards it. We find the segments, score each guess by the share
of segment length that points at a vanishing point, search coarsely, then
refine.

The yaw comes out modulo 90 degrees (the axes look the same after a quarter
turn); `rebuild` tries all four. Roll is assumed to be zero (view bobbing
off or small).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class CameraAngles:
    yaw: float      # in [0, 90); add k*90 for the other three candidates
    pitch: float
    fov: float
    score: float


def _gray(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 3:
        img = img[..., :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    return img


def line_segments(img: np.ndarray, min_len: float = 12.0, max_width: float = 2.0):
    """Straight edge segments: midpoints (relative to the centre, y up), unit directions, lengths.

    Minecraft draws without anti-aliasing, so single-pixel gradients wobble
    around the true edge direction. Grouping edge pixels of similar gradient
    direction into thin straight pieces and fitting a line to each removes
    that wobble.
    """
    from scipy import ndimage

    g = ndimage.gaussian_filter(_gray(img), 1.0)
    h, w = g.shape
    gx = ndimage.sobel(g, axis=1)
    gy = ndimage.sobel(g, axis=0)
    mag = np.hypot(gx, gy)
    # Edge orientation from the smoothed structure tensor: stable along
    # stair-stepped (aliased) edges, unlike single-pixel gradients.
    jxx = ndimage.gaussian_filter(gx * gx, 2.0)
    jyy = ndimage.gaussian_filter(gy * gy, 2.0)
    jxy = ndimage.gaussian_filter(gx * gy, 2.0)
    theta = np.mod(0.5 * np.arctan2(2 * jxy, jxx - jyy), np.pi)
    # Thin the edges (non-maximum suppression along the gradient), like Canny.
    d = np.round(theta / (np.pi / 4)).astype(int) % 4
    offs = [(0, 1), (1, 1), (1, 0), (1, -1)]
    nms = np.zeros_like(mag, dtype=bool)
    pad = np.pad(mag, 1)
    for k, (oy, ox) in enumerate(offs):
        a = pad[1 + oy:1 + oy + h, 1 + ox:1 + ox + w]
        b = pad[1 - oy:1 - oy + h, 1 - ox:1 - ox + w]
        nms |= (d == k) & (mag >= a) & (mag >= b)
    strong = nms & (mag > max(0.04, np.quantile(mag[nms], 0.3)))
    mids, dirs, lens = [], [], []
    nb = 12
    for shift in (0.0, 0.5):
        q = np.floor(theta / np.pi * nb + shift).astype(int) % nb
        for b in range(nb):
            lab, n = ndimage.label(strong & (q == b), structure=np.ones((3, 3)))
            if n == 0:
                continue
            ys, xs = np.nonzero(lab)
            l = lab[ys, xs]
            cnt = np.bincount(l, minlength=n + 1).astype(np.float64)
            keep = cnt >= min_len
            if not keep.any():
                continue
            c = np.maximum(cnt, 1)
            mx = np.bincount(l, xs, n + 1) / c
            my = np.bincount(l, ys, n + 1) / c
            dx = xs - mx[l]
            dy = ys - my[l]
            sxx = np.bincount(l, dx * dx, n + 1) / c
            syy = np.bincount(l, dy * dy, n + 1) / c
            sxy = np.bincount(l, dx * dy, n + 1) / c
            tr = sxx + syy
            disc = np.sqrt(np.maximum((sxx - syy) ** 2 / 4 + sxy * sxy, 0))
            l1 = tr / 2 + disc
            l2 = np.maximum(tr / 2 - disc, 0)
            length = np.sqrt(12 * l1)
            width = np.sqrt(12 * l2)
            ang = 0.5 * np.arctan2(2 * sxy, sxx - syy)
            ok = keep & (length >= min_len) & (width <= max_width) & (length >= 4 * width)
            ok[0] = False
            idx = np.flatnonzero(ok)
            mids.append(np.stack([mx[idx] + 0.5 - w / 2, -(my[idx] + 0.5 - h / 2)], 1))
            dirs.append(np.stack([np.cos(ang[idx]), -np.sin(ang[idx])], 1))
            lens.append(length[idx])
    if not mids:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    return np.concatenate(mids), np.concatenate(dirs), np.concatenate(lens)


def segment_score(segs, yaw, pitch, fov, height: int, sigma: float = 0.02) -> np.ndarray:
    """Length-weighted share of segments that point at one of the guessed vanishing points."""
    mids, dirs, lens = segs
    yaw = np.atleast_1d(np.asarray(yaw, dtype=np.float64))
    pitch = np.broadcast_to(np.asarray(pitch, dtype=np.float64), yaw.shape)
    fov = np.broadcast_to(np.asarray(fov, dtype=np.float64), yaw.shape)
    foc = (height / 2) / np.tan(np.radians(fov) / 2)
    axes = _axes_in_camera(yaw, pitch)
    best = np.zeros((yaw.size, lens.size))
    for a in range(3):
        dx, dy, dz = axes[:, a, 0:1], axes[:, a, 1:2], axes[:, a, 2:3]
        vx = foc[:, None] * dx - mids[None, :, 0] * dz
        vy = foc[:, None] * dy - mids[None, :, 1] * dz
        norm = np.hypot(vx, vy) + 1e-9
        s = (dirs[None, :, 0] * vy - dirs[None, :, 1] * vx) / norm   # sine of the angle
        best = np.maximum(best, np.exp(-(s * s) / (sigma * sigma)))
    return (best * lens[None, :]).sum(axis=1) / max(lens.sum(), 1e-9)


def _axes_in_camera(yaw: np.ndarray, pitch: np.ndarray):
    """World x, y, z axes in camera coordinates (right, up, forward) per hypothesis: (H, 3, 3)."""
    yw = np.radians(yaw)
    pt = np.radians(pitch)
    f = np.stack([-np.sin(yw) * np.cos(pt), -np.sin(pt), np.cos(yw) * np.cos(pt)], -1)
    r = np.stack([-np.cos(yw), np.zeros_like(yw), -np.sin(yw)], -1)   # f x up, normalised
    u = np.cross(r, f)
    basis = np.stack([r, u, f], 1)          # (H, 3 cam axes, 3 world comps)
    return np.transpose(basis, (0, 2, 1))   # (H, world axis, cam comps)


def estimate(img: np.ndarray, fov: float | None = None) -> CameraAngles:
    """Yaw (mod 90), pitch and vertical FOV of a screenshot. Pass `fov` when it is known
    (it is only weakly visible when the camera looks nearly level)."""
    h = np.asarray(img).shape[0]
    segs = line_segments(img)
    if segs[2].size < 6:
        raise ValueError("not enough straight edges in the picture")
    fovs = np.array([fov]) if fov else np.arange(30.0, 111.0, 10.0)
    yaws = np.arange(0.0, 90.0, 2.0)
    pitches = np.arange(-88.0, 89.0, 2.0)
    Y, P, F = np.meshgrid(yaws, pitches, fovs, indexing="ij")
    Y, P, F = Y.ravel(), P.ravel(), F.ravel()
    sc = np.concatenate([segment_score(segs, Y[i:i + 512], P[i:i + 512], F[i:i + 512], h, sigma=0.06)
                         for i in range(0, Y.size, 512)])
    best = None
    for t in np.argsort(-sc)[:8]:
        cur = np.array([Y[t], P[t], F[t]])
        cur_s = segment_score(segs, cur[0:1], cur[1:2], cur[2:3], h)[0]
        steps = np.array([1.0, 1.0, 4.0 if fov is None else 0.0])
        while steps[0] > 0.005:
            cands = [cur]
            for d in range(3):
                if steps[d] == 0:
                    continue
                for sgn in (-1, 1):
                    c = cur.copy()
                    c[d] += sgn * steps[d]
                    cands.append(c)
            cands = np.array(cands)
            s = segment_score(segs, cands[:, 0], cands[:, 1], cands[:, 2], h)
            i = int(np.argmax(s))
            if i > 0 and s[i] > cur_s + 1e-9:
                cur, cur_s = cands[i], s[i]
            else:
                steps = steps / 2
        if best is None or cur_s > best.score:
            best = CameraAngles(float(cur[0] % 90.0), float(cur[1]), float(cur[2]), float(cur_s))
    return best


def top_down(img: np.ndarray, fov: float | None = None):
    """Camera for a screenshot looking (nearly) straight down at flat ground.

    Such a picture has no vanishing points: every texel border is parallel,
    and the texel grid has the same size everywhere. Its spacing and angle come
    from the spectrum of the edge strength. Returns (CameraAngles, eye height
    above the surface) or None when the picture isn't like that.
    """
    g = np.asarray(img, dtype=np.float32)
    g = g.mean(axis=2) if g.ndim == 3 else g
    h, w = g.shape
    fov = fov or 70.0

    def lattice(tile):
        gx = np.abs(np.diff(tile, axis=1))[:-1]
        gy = np.abs(np.diff(tile, axis=0))[:, :-1]
        e = gx + gy
        e = e - e.mean()
        m = e.shape[0]
        win = np.hanning(m)[:, None] * np.hanning(m)[None, :]
        f = np.abs(np.fft.fftshift(np.fft.fft2(e * win))) ** 2
        c = m // 2
        yy, xx = np.mgrid[:m, :m]
        r = np.hypot(yy - c, xx - c)
        f[(r < m / 48) | (r > m / 2.05)] = 0   # texels between ~2 and ~48 pixels
        f[:c + 1, :] = 0                        # the spectrum is symmetric; keep one half
        i = np.unravel_index(int(np.argmax(f)), f.shape)
        contrast = f[i] / (np.median(f[f > 0]) + 1e-12)
        # Sub-bin peak position (centroid of the 3x3 around it).
        ys, xs = slice(max(i[0] - 1, 0), i[0] + 2), slice(max(i[1] - 1, 0), i[1] + 2)
        wts = f[ys, xs]
        fy = (wts * (yy[ys, xs] - c)).sum() / wts.sum()
        fx = (wts * (xx[ys, xs] - c)).sum() / wts.sum()
        return m / math.hypot(fy, fx), math.degrees(math.atan2(fy, fx)) % 90.0, contrast

    n = min(h, w, 1024) // 2 * 2
    period, angle, contrast = lattice(g[h // 2 - n // 2:h // 2 + n // 2, w // 2 - n // 2:w // 2 + n // 2])
    if contrast < 50 or period < 2.2:   # finer than that the texels alias (and the game mipmaps)
        return None
    # Looking straight down, every part of the picture shows the same texel size.
    q = min(h, w) // 2 // 2 * 2
    for ty, tx in ((0, 0), (0, w - q), (h - q, 0), (h - q, w - q)):
        p2, a2, c2 = lattice(g[ty:ty + q, tx:tx + q])
        da = abs((a2 - angle + 45) % 90 - 45)
        if c2 < 20 or abs(p2 / period - 1) > 0.04 or da > 1.5:
            return None
    foc = (h / 2) / math.tan(math.radians(fov) / 2)
    height = foc / (16 * period)
    # The world x axis shows at image angle (180 - yaw) with y pointing down.
    return CameraAngles((-angle) % 90.0, 90.0, fov, float(contrast)), height
