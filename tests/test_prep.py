"""Cutting the game picture out of a Discord window."""

import numpy as np

from screenshotfinder.prep import game_rect, hud_mask


def test_finds_the_game_inside_discord():
    rng = np.random.default_rng(1)
    shot = np.zeros((900, 1600, 3), dtype=np.uint8)
    shot[:] = (49, 51, 56)                      # Discord's background
    shot[:, :72] = (30, 31, 34)                 # server list
    shot[:, 72:312] = (43, 45, 49)              # channel list
    shot[40:860, 312:] = 0                      # stream view with black bars
    game = rng.integers(40, 200, size=(684, 1288, 3)).astype(np.uint8)
    shot[108:792, 312:1600] = game
    x0, y0, x1, y1 = game_rect(shot)
    assert abs(x0 - 312) <= 1 and abs(x1 - 1600) <= 1
    assert abs(y0 - 108) <= 1 and abs(y1 - 792) <= 1


def test_plain_screenshot_is_kept_whole():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 255, size=(720, 1280, 3)).astype(np.uint8)
    assert game_rect(img) == (0, 0, 1280, 720)
    m = hud_mask(img)
    assert m[700, 640] and m[360, 640] and not m[100, 100]


def test_reads_coordinates_drawn_in_the_game_font():
    import os

    import pytest

    from screenshotfinder.assets import Assets, find_client_jar
    from screenshotfinder.prep import _glyphs, coordinates, read_text

    try:
        assets = Assets(os.environ.get("MC_CLIENT_JAR") or find_client_jar("26.4"))
    except Exception as e:
        pytest.skip(str(e))
    font = assets.zip.read("assets/minecraft/textures/font/ascii.png")
    glyphs = _glyphs(font)
    g = 2
    img = np.full((60, 400, 3), 90, dtype=np.uint8)
    x = 10
    for ch in "-457, 65, -463":
        if ch == " ":
            x += 4 * g
            continue
        off, bm = glyphs[ch]
        for (yy, xx) in zip(*np.nonzero(bm)):
            y0, x0 = 10 + (off + yy) * g, x + xx * g
            img[y0 + g:y0 + 2 * g, x0 + g:x0 + 2 * g] = 255 // 4      # shadow
        for (yy, xx) in zip(*np.nonzero(bm)):
            y0, x0 = 10 + (off + yy) * g, x + xx * g
            img[y0:y0 + g, x0:x0 + g] = 255
        x += (bm.shape[1] + 1) * g
    assert coordinates(read_text(img, font)) == (-457.0, 65.0, -463.0)
