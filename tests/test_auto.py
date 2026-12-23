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


def _assets():
    try:
        a = Assets(os.environ.get("MC_CLIENT_JAR") or find_client_jar("26.4"))
        solver_path()
        return a
    except Exception as e:
        pytest.skip(str(e))


def test_find_looking_straight_down():
    """Flat grass seen from above: no vanishing points, only the texel grid."""
    from scenes import GRASS

    assets = _assets()
    world = (-321, 90, 654)
    blocks = {(x, 0, z): GRASS for x in range(-20, 21) for z in range(-20, 21)}
    shot, _ = photographer(assets, blocks, world)
    cam = Camera(0.3, 9.0, -0.6, yaw=31, pitch=90, width=960, height=540, fov=70)
    region = {"x_min": -500, "x_max": 0, "y_min": 60, "y_max": 120, "z_min": 400, "z_max": 900}
    res = find(shot(cam), assets, "next-int", region, plants=False)
    assert len(res.candidates) == 1, res.notes
    x, y, z = res.candidates[0].eye
    assert abs(x - (cam.x + world[0])) < 0.1
    assert abs(z - (cam.z + world[2])) < 0.1


def test_find_fov_from_texels():
    """A wide FOV that the vanishing points alone can't tell apart from 70."""
    from scenes import GRASS

    assets = _assets()
    world = (1234, 70, -987)
    blocks = {(x, 0, z): GRASS for x in range(-30, 31) for z in range(-10, 51)}
    for p in [(0, 0, 8), (2, 0, 8), (0, 0, 10), (2, 0, 10)]:
        blocks[p] = "minecraft:stone"
    shot, _ = photographer(assets, blocks, world)
    cam = Camera(1.3, 1.62, 6.2, yaw=3, pitch=56, width=1280, height=600, fov=90)
    region = {"x_min": 1200, "x_max": 1300, "y_min": 60, "y_max": 80, "z_min": -1050, "z_max": -950}
    res = find(shot(cam), assets, "next-int", region, plants=False)
    best = res.candidates[0]
    assert abs(best.fov - 90) < 3
    x, y, z = best.eye
    assert abs(x - (cam.x + world[0])) < 0.1
    assert abs(z - (cam.z + world[2])) < 0.1


def test_find_reads_several_heights():
    """Steps going down away from the camera: tops are read on each step."""
    from scenes import GRASS

    assets = _assets()
    world = (2345, 64, -876)
    blocks = {}
    for x in range(-30, 31):
        for z in range(-30, 31):
            top = max(0, 4 - max(0, z + 2) // 2)
            for y in range(top + 1):
                blocks[(x, y, z)] = GRASS if y == top else "minecraft:stone"
    shot, _ = photographer(assets, blocks, world)
    cam = Camera(0.4, 6.6, -0.7, yaw=20, pitch=50, width=1280, height=720, fov=90)
    region = {"x_min": 2200, "x_max": 2500, "y_min": 40, "y_max": 90, "z_min": -1000, "z_max": -700}
    res = find(shot(cam), assets, "next-int", region, plants=False)
    assert any("block tops per height" in n for n in res.notes), res.notes
    assert len(res.candidates) == 1, res.notes
    x, y, z = res.candidates[0].eye
    assert abs(x - (cam.x + world[0])) < 0.1
    assert abs(z - (cam.z + world[2])) < 0.1


def test_blocks_before_plants(monkeypatch):
    """Block rotations are searched first; plant offsets (slow, less sure) are
    only measured when the blocks find nothing and no area was given."""
    try:
        assets = Assets(os.environ.get("MC_CLIENT_JAR") or find_client_jar("26.4"))
        solver_path()
    except Exception as e:
        pytest.skip(str(e))
    import screenshotfinder.auto as auto

    def no_plants(*a, **k):
        raise AssertionError("plants measured although the blocks found the place")

    monkeypatch.setattr(auto, "measure", no_plants)
    world = (1234, 70, -987)
    shot, _ = photographer(assets, terrain(), world)
    cam = Camera(7.4, 2.62, -3.3, yaw=15, pitch=40, width=1280, height=720, fov=70)
    res = find(shot(cam), assets, "next-int", None, fov=70, plants=True)   # default box around 0, 0
    assert len(res.candidates) == 1, res
    assert abs(res.candidates[0].eye[0] - (cam.x + world[0])) < 0.05
