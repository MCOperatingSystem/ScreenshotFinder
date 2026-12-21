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


def hud_mask(img: np.ndarray) -> np.ndarray:
    """True where the HUD covers the world (hotbar, hearts, hunger, XP bar, crosshair,
    chat). Places are fixed by the game's layout; sizes follow the GUI scale."""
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
    return m


def prepare(img: np.ndarray):
    """(game picture, HUD mask, (x0, y0) of the game picture in the screenshot)."""
    x0, y0, x1, y1 = game_rect(img)
    game = np.asarray(img)[y0:y1, x0:x1]
    return game, hud_mask(game), (x0, y0)
