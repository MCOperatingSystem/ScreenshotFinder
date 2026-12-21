"""Gets the game picture out of whatever was screenshotted.

Most screenshots are of a Discord screenshare: Discord's own panels around the
stream, black bars where the stream's shape doesn't fit, the game's HUD on top
(hotbar, hearts, crosshair, chat) and video compression. This finds the game
picture inside all that and marks the HUD parts that are not the world.
"""
from __future__ import annotations

import numpy as np


def _runs(flags: np.ndarray):
    """(start, end) of each run of True."""
    d = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def game_rect(img: np.ndarray) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the game picture. Discord's panels and the black bars are
    flat colour; the game is busy texture. The game is the biggest busy rectangle."""
    a = np.asarray(img, dtype=np.float32)[..., :3]
    if a.max() > 1.5:
        a = a / 255.0
    lum = a.mean(axis=2)
    h, w = lum.shape
    busy = np.zeros((h, w), dtype=bool)
    busy[:, 1:] |= np.abs(np.diff(lum, axis=1)) > 0.02
    busy[1:, :] |= np.abs(np.diff(lum, axis=0)) > 0.02
    # also not flat even if smooth (sky): anything that isn't one of the UI's flat
    # colours counts once it sits inside the busy area, so use rows/columns of busy
    cols = busy.mean(axis=0)
    rows = busy.mean(axis=1)

    def span(p, n):
        runs = [r for r in _runs(p > 0.12) if r[1] - r[0] > n * 0.2]
        if not runs:
            return 0, n
        # join runs split by a calm band (sky, a smooth wall) that still isn't UI
        s0, s1 = max(runs, key=lambda r: r[1] - r[0])
        for r0, r1 in sorted(runs):
            if r1 <= s0 and s0 - r1 < n * 0.15:
                s0 = r0
        for r0, r1 in sorted(runs):
            if r0 >= s1 and r0 - s1 < n * 0.15:
                s1 = r1
        return int(s0), int(s1)

    x0, x1 = span(cols, w)
    y0, y1 = span(rows[:], h)
    # recompute on the found band only (UI text elsewhere adds busy pixels)
    x0, x1 = span(busy[y0:y1].mean(axis=0), w)
    y0, y1 = span(busy[:, x0:x1].mean(axis=1), h)
    # grow to the edge of the flat UI / black bar colour around it
    def flat_line(v):
        return v.std(axis=0).max() < 0.02

    while x0 > 0 and not flat_line(a[y0:y1, x0 - 1]):
        x0 -= 1
    while x1 < w and not flat_line(a[y0:y1, x1]):
        x1 += 1
    while y0 > 0 and not flat_line(a[y0 - 1, x0:x1]):
        y0 -= 1
    while y1 < h and not flat_line(a[y1, x0:x1]):
        y1 += 1
    return x0, y0, x1, y1


def hud_mask(img: np.ndarray, more: bool = False) -> np.ndarray:
    """True where the HUD covers the world (hotbar, hearts, hunger, XP bar, crosshair,
    chat). Places are fixed by the game's layout; sizes follow the GUI scale.
    `more` also covers where the hands and held items are drawn and the corners
    where UI mods put minimaps, effects and info panels."""
    a = np.asarray(img, dtype=np.float32)[..., :3]
    if a.max() > 1.5:
        a = a / 255.0
    h, w = a.shape[:2]
    m = np.zeros((h, w), dtype=bool)
    # The HUD scales with the window: largest GUI scale with 320x240 fitting, Minecraft's
    # "auto". Players pick smaller ones too, so cover the auto size (the biggest).
    g = max(1, min(w // 320, h // 240))
    hb_w, hb_h = 182 * g, 22 * g
    cx = w // 2
    # hotbar, XP bar, hearts/armour/hunger/air rows above it (and offhand slot)
    m[max(0, h - hb_h - 40 * g):, max(0, cx - hb_w // 2 - 30 * g):min(w, cx + hb_w // 2 + 30 * g)] = True
    # crosshair
    c = 9 * g
    m[h // 2 - c:h // 2 + c, cx - c:cx + c] = True
    # chat: dark see-through boxes on the left, above the hotbar line
    lum = a.mean(axis=2)
    left = slice(0, min(w, 330 * g))
    band = slice(max(0, h - 200 * g), max(0, h - 40 * g + 10))
    dark = lum[band, left] < 0.15
    rows = dark.mean(axis=1) > 0.3
    if rows.any():
        ys = np.nonzero(rows)[0] + band.start
        m[ys.min():ys.max() + 1, left] = True
    if more:
        m[int(h * 0.55):, int(w * 0.62):] = True          # right hand / held item
        m[int(h * 0.62):, :int(w * 0.30)] = True          # left hand (offhand)
        cw, ch = int(w * 0.18), int(h * 0.32)
        m[:ch, :cw] = True                                # minimaps, F3 left column top
        m[:ch, w - cw:] = True                            # minimaps, effects, F3 right column top
    return m


def prepare(img: np.ndarray, more: bool = False):
    """(game picture, HUD mask, (x0, y0) of the game picture in the screenshot)."""
    x0, y0, x1, y1 = game_rect(img)
    game = np.asarray(img)[y0:y1, x0:x1]
    return game, hud_mask(game, more), (x0, y0)


# ------------------------------------------------------------- text on screen

def text_scale_and_mask(img: np.ndarray):
    """Minecraft draws HUD text (F3, chat, minimap coordinates) in its pixel font with
    a shadow: the same shape one font pixel down and right at a quarter of the colour.
    Returns (font pixel size in screen pixels, mask of light text pixels) or (0, None)."""
    a = np.asarray(img, dtype=np.float32)[..., :3]
    if a.max() > 1.5:
        a = a / 255.0
    lo, hi = a.min(axis=2), a.max(axis=2)
    light = (lo > 0.55) & (hi - lo < 0.15)
    best = (0, None, 0)
    for g in range(1, 7):
        sh = np.zeros_like(light)
        q = a[g:, g:] * 4.0
        close = (np.abs(q - a[:-g, :-g]).max(axis=2) < 0.06)
        sh[:-g, :-g] = light[:-g, :-g] & close & ~light[g:, g:]
        n = int(sh.sum())
        if n > best[2]:
            best = (g, sh, n)
    g, sh, n = best
    if n < 20:
        return 0, None
    # whole glyphs: light pixels touching the shadowed ones
    from scipy import ndimage

    lab, _ = ndimage.label(light, structure=np.ones((3, 3)))
    keep = np.unique(lab[sh])
    keep = keep[keep > 0]
    return g, np.isin(lab, keep)


def _glyphs(font_png: bytes) -> dict:
    """Bitmaps (cropped to their pixels) of the characters coordinates are written with."""
    import io

    from PIL import Image

    im = np.asarray(Image.open(io.BytesIO(font_png)).convert("RGBA"))[..., 3] > 0
    cell = im.shape[0] // 16
    out = {}
    for ch in "0123456789-,./:XYZ":
        r, c = divmod(ord(ch), 16)
        gph = im[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
        ys, xs = np.nonzero(gph)
        out[ch] = (int(ys.min()), gph[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    return out


def read_text(img: np.ndarray, font_png: bytes) -> list[str]:
    """Lines of HUD text that can be read (digits, signs and XYZ only; other letters
    are '?')."""
    from scipy import ndimage

    g, mask = text_scale_and_mask(img)
    if not g:
        return []
    h, w = mask.shape
    best = None
    for oy in range(g):          # the font pixel grid's phase: the one that cuts no font pixel
        for ox in range(g):
            hh, ww = (h - oy) // g, (w - ox) // g
            mean = mask[oy:oy + hh * g, ox:ox + ww * g].reshape(hh, g, ww, g).mean(axis=(1, 3))
            cut = int(((mean > 0) & (mean < 1)).sum())
            if best is None or cut < best[0]:
                best = (cut, mean > 0.5)
    grid = best[1]
    glyphs = _glyphs(font_png)
    lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
    items = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        bm = lab[sl] == k
        ch, top = "?", sl[0].start
        for c, (off, gb) in glyphs.items():
            if gb.shape == bm.shape and (gb == bm).all():
                ch, top = c, sl[0].start - off
                break
        items.append((top, sl[1].start, sl[1].stop, ch))
    lines: dict = {}
    for top, x0, x1, ch in items:
        key = next((t for t in lines if abs(t - top) <= 1), top)
        lines.setdefault(key, []).append((x0, x1, ch))
    out = []
    for key in sorted(lines):
        row = sorted(lines[key])
        if len(row) < 3:
            continue
        s, last = "", None
        for x0, x1, ch in row:
            if last is not None and x0 - last >= 3:
                s += " "
            s += ch
            last = x1
        out.append(s)
    return out


def coordinates(lines: list[str]):
    """(x, y, z) of the player if a line shows them (F3 "XYZ: x / y / z", minimap
    "x, y, z" and the like), else None."""
    import re

    num = r"(-?\d+(?:\.\d+)?)"
    pat = re.compile(num + r"\s*[,/ ]\s*" + num + r"\s*[,/ ]\s*" + num)
    for line in lines:
        for m in pat.finditer(line):
            x, y, z = (float(v) for v in m.groups())
            if abs(x) <= 30_000_000 and abs(z) <= 30_000_000 and -64 <= y <= 320:
                return x, y, z
    return None
