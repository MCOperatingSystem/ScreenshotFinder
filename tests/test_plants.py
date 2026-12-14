"""Plant offsets measured from a drawn screenshot match the game's formula."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from mcrand import offset_nibbles  # noqa: E402
from scenes import flowers, photographer_with_plants, terrain  # noqa: E402

from screenshotfinder.assets import Assets, find_client_jar
from screenshotfinder.geometry import Camera
from screenshotfinder.ground import TopLibrary
from screenshotfinder.plants import measure


def test_flower_offsets():
    try:
        assets = Assets(os.environ.get("MC_CLIENT_JAR") or find_client_jar("26.4"))
    except Exception as e:
        pytest.skip(str(e))
    world = (1234, 70, -987)
    blocks = terrain()
    plants = flowers(blocks)
    shot = photographer_with_plants(assets, blocks, plants, world)
    cam = Camera(7.4, 2.62, -3.3, yaw=15, pitch=40, width=1280, height=720, fov=70)
    ground = {p: b for p, b in blocks.items() if p[1] == 0 and (p[0], 1, p[2]) not in blocks}
    clues = measure(shot(cam), cam, ground, assets, library=TopLibrary(assets))
    assert len(clues) >= 5
    for c in clues:
        assert plants.get((c["dx"], 1, c["dz"])) == c["label"], c
        nx, _, nz = offset_nibbles(c["dx"] + world[0], c["dz"] + world[2])
        assert nx in c["x"] and nz in c["z"], (c, nx, nz)
