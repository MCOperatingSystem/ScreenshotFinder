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
