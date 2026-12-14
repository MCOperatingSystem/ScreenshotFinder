"""End-to-end check on a synthetic screenshot.

Needs a Minecraft client jar: set MC_CLIENT_JAR, or the test downloads 26.4
from Mojang into the cache. Skipped when neither works.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from mcrand import variant4  # noqa: E402

from screenshotfinder.assets import Assets, find_client_jar
from screenshotfinder.geometry import Camera
from screenshotfinder.rebuild import rebuild
from screenshotfinder.render import render, visible_faces
from screenshotfinder.solver import solve, solver_path
from screenshotfinder.variants import face_table


@pytest.fixture(scope="module")
def assets():
    path = os.environ.get("MC_CLIENT_JAR")
    try:
        path = path or find_client_jar("26.4")
    except Exception as e:  # offline
        pytest.skip(f"no client jar: {e}")
    return Assets(path)


def test_stone_variants(assets):
    t = face_table(assets, "minecraft:stone")[""]
    from screenshotfinder.variants import equivalence_groups

    assert len(equivalence_groups(t["faces"]["up"])) == 4
    assert equivalence_groups(t["faces"]["north"]) == [[0, 2], [1, 3]]


def test_screenshot_to_coordinates(assets):
    origin = (1234, 70, -987)
    blocks = {}
    for x in range(8):
        for z in range(8):
            blocks[(x, 0, z)] = ("minecraft:grass_block", "snowy=false")
    for x in range(8):
        for y in range(1, 4):
            blocks[(x, y, 8)] = "minecraft:stone"
    tables = {
        "minecraft:stone": face_table(assets, "minecraft:stone")[""],
        "minecraft:grass_block": face_table(assets, "minecraft:grass_block", "snowy=false")["snowy=false"],
    }

    def truth(pos, face):
        spec = blocks[pos]
        name = spec if isinstance(spec, str) else spec[0]
        v = variant4(pos[0] + origin[0], pos[1] + origin[1], pos[2] + origin[2])
        return tables[name]["faces"][face][v]

    cam = Camera(4.0, 3.6, -1.5, yaw=-15.0, pitch=35.0, width=960, height=540)
    img, _ = render(cam, visible_faces(cam, blocks), truth)
    rng = np.random.default_rng(1)
    shade = np.linspace(0.8, 1.0, img.shape[1])[None, :, None]
    shot = np.clip(img * shade + rng.normal(0, 0.02, img.shape), 0, 1)

    rb = rebuild(shot, cam, blocks, assets)
    assert len(rb.textures) >= 20, [f for f in rb.faces if not f.accepted]
    assert rb.verify_score > 0.8
    # Every accepted face must agree with the truth.
    for f in rb.faces:
        if f.accepted:
            v = variant4(f.pos[0] + origin[0], f.pos[1] + origin[1], f.pos[2] + origin[2])
            assert v in f.allowed, f

    try:
        solver_path()
    except FileNotFoundError:
        pytest.skip("solver not built")
    o = rb.origin
    region = {"x_min": 0, "x_max": 3000, "y_min": 60, "y_max": 80, "z_min": -3000, "z_max": 0}
    res = solve("next-int", rb.textures, [], region)
    want = {"x": origin[0] + o[0], "y": origin[1] + o[1], "z": origin[2] + o[2]}
    assert want in [{k: h[k] for k in ("x", "y", "z")} for h in res["hits"]], res
