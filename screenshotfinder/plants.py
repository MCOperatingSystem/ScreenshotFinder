"""Measures the random offset of plants standing on recognised ground.

For each ground cell near the camera, every offset plant model is drawn at a
few offsets and compared with the picture inside the plant's own pixels. The
best plant is then drawn at all 16 x 16 horizontal offsets (and, for short
grass and ferns, all 16 heights); the offsets that fit become a solver clue.
"""

from __future__ import annotations

import numpy as np

from .assets import Assets
from .geometry import Camera
from .models import model_quads, render_quads
from .parallel import run_parallel
from .offsets import OFFSET_BLOCKS, horizontal, vertical
from .variants import DEFAULT_TINT


def plant_models(assets: Assets) -> dict[str, str]:
    """Offset plants with one plain model: {block: model}."""
    out = {}
    for b in OFFSET_BLOCKS:
        try:
            bs = assets.blockstate(b)
        except KeyError:
            continue
        v = bs.get("variants", {})
        if not v:
            continue
        first = next(iter(v.values()))
        first = first[0] if isinstance(first, list) else first
        model = assets.model(first["model"])
        if model["elements"] and len(model["elements"]) <= 4:
            out[b] = first["model"]
    return out


def _off(block: str, a: int, b: int, c: int = 7):
    has_y, mh, mv = OFFSET_BLOCKS[block]
    return (horizontal(a, mh), vertical(c, mv) if has_y else 0.0, horizontal(b, mh))


def _draw(assets, cam, model, pos, off, box):
    x0, y0, x1, y1 = box
    img = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
    z = np.full((y1 - y0, x1 - x0), np.inf, dtype=np.float32)
    m = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    render_quads(cam, model_quads(assets, model, pos, off), img, z, tint=DEFAULT_TINT, mask=m, box=box)
    return img, m


def _ncc(a, b, mask):
    """How well the drawn plant pixels match the picture there (1 = same colours).

    Uncentred RGB correlation with one brightness gain: a plant drawn where
    the picture shows grass gets the wrong hues and scores low.
    """
    if mask.sum() < 30:
        return -1.0
    va = a[mask].ravel().astype(np.float64)
    vb = b[mask].ravel().astype(np.float64)
    d = np.linalg.norm(va) * np.linalg.norm(vb)
    if d < 1e-9:
        return -1.0
    cos = float(va @ vb / d)
    # Also require the colour pattern to agree, not only the average hue.
    ca, cb = va - va.mean(), vb - vb.mean()
    dc = np.linalg.norm(ca) * np.linalg.norm(cb)
    return 0.5 * cos + 0.5 * (float(ca @ cb / dc) if dc > 1e-9 else 0.0)


def measure(img: np.ndarray, cam: Camera, ground: dict, assets: Assets, min_size: float = 30.0,
            accept: float = 0.93, tolerance: float = 0.01, min_contrast: float = 0.06, library=None) -> list[dict]:
    """Offset clues ({dx, dz, x, y, z, label} with absolute dx/dz) for plants on `ground` cells.

    `library` (a ground.TopLibrary) lets cells with an untouched top face be skipped quickly.
    """
    img = np.asarray(img, dtype=np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    models = plant_models(assets)
    clues = []
    cache = {}

    def scaled(k):
        if k not in cache:
            h2, w2 = cam.height // k, cam.width // k
            small = img[: h2 * k, : w2 * k].reshape(h2, k, w2, k, 3).mean(axis=(1, 3))
            from dataclasses import replace

            cache[k] = (replace(cam, width=w2, height=h2), small)
        return cache[k]
    # What the ground looks like where its top faces are clearly recognised:
    # a plant hypothesis must explain the picture better than bare ground.
    bg, known = None, None
    if library is not None:
        from .classify import rectify
        from .geometry import face_corners_image
        from .render import render

        tops = {}
        for g in ground:
            c = face_corners_image(cam, g, "up")
            if c is None or (c < 0).any() or (c[:, 0] >= cam.width).any() or (c[:, 1] >= cam.height).any():
                continue
            i, sc = library.best_index(rectify(img, c, supersample=2))
            if sc >= 0.9:
                tops[g] = library.rgb[i]
        if tops:
            bg, ids = render(cam, list((g, "up") for g in tops), lambda p, f: tops[p])
            known = ids >= 0
    cells = {(x, y + 1, z) for (x, y, z) in ground} | {
        (x + dx, y + 1, z + dz) for (x, y, z) in ground for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))}
    cells -= set(ground)
    # Plants stand inside ground areas: keep cells next to recognised ground.
    cells = {c for c in cells if sum((c[0] + dx, c[1] - 1, c[2] + dz) in ground
                                     for dx, dz in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))) >= 1}
    def one(pos):
        corners = np.array([[pos[0] + a, pos[1] + b, pos[2] + c] for a in (-0.25, 1.25) for b in (0, 1) for c in (-0.25, 1.25)])
        px, depth = cam.project(corners)
        if (depth <= 0.2).any():
            return None
        x0, y0 = np.floor(px.min(axis=0)).astype(int)
        x1, y1 = np.ceil(px.max(axis=0)).astype(int)
        if min(x1 - x0, y1 - y0) < min_size:
            return None
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, cam.width), min(y1, cam.height)
        if min(x1 - x0, y1 - y0) < min_size / 2:
            return None
        if library is not None:
            # A clean, fully matching top face below means nothing stands on it.
            from .classify import rectify
            from .geometry import face_corners_image

            c = face_corners_image(cam, (pos[0], pos[1] - 1, pos[2]), "up")
            if c is not None and (c >= 0).all() and (c[:, 0] < cam.width).all() and (c[:, 1] < cam.height).all():
                if library.best(rectify(img, c, supersample=2))[1] >= 0.93:
                    return None
        # Big (close) cells are compared at a lower resolution: same answer, far less work.
        k = 1
        while max(x1 - x0, y1 - y0) / k > 120 and k < 8:
            k *= 2
        scam, simg = scaled(k)
        box = (x0 // k, y0 // k, max(x0 // k + 1, x1 // k), max(y0 // k + 1, y1 // k))
        crop = simg[box[1]:box[3], box[0]:box[2]]
        # Quick look with every plant at the middle offset; only promising
        # cells and plants get the closer search.
        quick = []
        for block, model in models.items():
            quick.append((max(_ncc(*_pair(crop, _draw(assets, scam, model, pos, _off(block, a, b), box)))
                              for a, b in ((4, 4), (4, 11), (11, 4), (11, 11))), block))
        quick.sort(reverse=True)
        if quick[0][0] < 0.4:
            return None
        coarse = [(a, b) for a in (2, 7, 12) for b in (2, 7, 12)]
        best = (-1.0, None)
        for _, block in quick[:5]:
            model = models[block]
            sc = max(_ncc(*_pair(crop, _draw(assets, scam, model, pos, _off(block, a, b), box)))
                     for a, b in coarse)
            if sc > best[0]:
                best = (sc, block)
        if best[0] < accept - 0.15:
            return None
        block = best[1]
        model, has_y = models[block], OFFSET_BLOCKS[block][0]

        def score(a, b, c=7):
            return _ncc(*_pair(crop, _draw(assets, scam, model, pos, _off(block, a, b, c), box)))

        grid = np.full((16, 16), -1.0)
        for a in range(16):
            for b in range(16):
                grid[a, b] = score(a, b)
        ys = []
        if has_y:
            # Height next, at the best spot; then the spot again at that height.
            a0, b0 = np.unravel_index(int(grid.argmax()), grid.shape)
            col = np.array([score(a0, b0, c) for c in range(16)])
            c0 = int(col.argmax())
            ys = [c for c in range(16) if col[c] >= col.max() - tolerance and abs(c - c0) <= 1]
            for a in range(max(0, a0 - 2), min(16, a0 + 3)):
                for b in range(max(0, b0 - 2), min(16, b0 + 3)):
                    grid[a, b] = score(a, b, c0)
        else:
            c0 = 7
        top = grid.max()
        # A real plant only fits near one offset; a plant-coloured patch of
        # ground (grass under a grass-tinted fern) fits almost anywhere.
        seen = grid[grid > -1]
        if seen.size < 128:
            return None
        contrast = top - float(np.median(seen))
        if top < accept or contrast < min_contrast:
            return None
        if bg is not None:
            gain = _beats_ground(img, bg, known, assets, cam, model, pos, _off(block, *np.unravel_index(int(grid.argmax()), grid.shape), c0))
            # Plants tinted like the grass they stand on need proof that they are there at all.
            if gain is not None and gain < 0.02:
                return None
            if gain is None and OFFSET_BLOCKS[block][0]:
                return None
        ok = np.argwhere(grid >= top - tolerance)
        a0, b0 = np.unravel_index(int(grid.argmax()), grid.shape)
        # Keep only the connected neighbourhood of the best offset.
        ok = [(a, b) for a, b in ok if abs(a - a0) <= 1 and abs(b - b0) <= 1]
        return {"dx": pos[0], "dy": pos[1], "dz": pos[2], "x": sorted({int(a) for a, _ in ok}),
                      "y": ys, "z": sorted({int(b) for _, b in ok}), "label": block, "score": float(top), "contrast": contrast}

    return [c for c in run_parallel(one, sorted(cells)) if c is not None]


def _beats_ground(img, bg, known, assets, cam, model, pos, off):
    """How much better the picture matches ground-with-plant than bare ground.

    Compared on pixels where the ground is known; None when the plant hardly
    covers any such pixels.
    """
    h, w = cam.height, cam.width
    pic = np.zeros((h, w, 3), dtype=np.float32)
    z = np.full((h, w), np.inf, dtype=np.float32)
    m = np.zeros((h, w), dtype=bool)
    render_quads(cam, model_quads(assets, model, pos, off), pic, z, tint=DEFAULT_TINT, mask=m)
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = max(4, (y1 - y0) // 4)
    y0, y1, x0, x1 = max(0, y0 - pad), min(h, y1 + pad), max(0, x0 - pad), min(w, x1 + pad)
    S = known[y0:y1, x0:x1]
    plant = m[y0:y1, x0:x1]
    if (S & plant).sum() < 30:
        return None
    seen = img[y0:y1, x0:x1][S]
    with_plant = np.where(plant[..., None], pic[y0:y1, x0:x1], bg[y0:y1, x0:x1])[S]
    bare = bg[y0:y1, x0:x1][S]
    return _lum_corr(seen, with_plant) - _lum_corr(seen, bare)


def _lum_corr(a, b):
    la = a @ np.array([0.299, 0.587, 0.114])
    lb = b @ np.array([0.299, 0.587, 0.114])
    la = la - la.mean()
    lb = lb - lb.mean()
    d = np.linalg.norm(la) * np.linalg.norm(lb)
    return float(la @ lb / d) if d > 1e-9 else 0.0


def _pair(crop, drawn):
    pic, mask = drawn
    return crop, pic, mask
