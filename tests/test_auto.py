"""Screenshot in, coordinates out, with nothing else given."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from scenes import photographer, terrain  # noqa: E402

from screenshotfinder.assets import Assets, find_client_jar
from screenshotfinder.auto import find
from screenshotfinder.geometry import Camera
from screenshotfinder.solver import solver_path


def test_find_from_picture_alone():
    try:
        assets = Assets(os.environ.get("MC_CLIENT_JAR") or find_client_jar("26.4"))
        solver_path()
    except Exception as e:
        pytest.skip(str(e))
    world = (1234, 70, -987)
    shot, _ = photographer(assets, terrain(), world)
    cam = Camera(7.4, 2.62, -3.3, yaw=15, pitch=40, width=1280, height=720, fov=70)
    region = {"x_min": 0, "x_max": 2500, "y_min": -64, "y_max": 320, "z_min": -2500, "z_max": 0}
    res = find(shot(cam), assets, "next-int", region, fov=70, plants=False)
    assert len(res.candidates) == 1, res
    x, y, z = res.candidates[0].eye
    assert abs(x - (cam.x + world[0])) < 0.05
    assert abs(y - (cam.y + world[1])) < 0.05
    assert abs(z - (cam.z + world[2])) < 0.05
