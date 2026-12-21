"""Reading block tops texel by texel: rotation and borders of each top."""

import os
import sys
from dataclasses import replace

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from mcrand import variant4  # noqa: E402
from scenes import photographer, terrain  # noqa: E402

from screenshotfinder.assets import Assets, find_client_jar
from screenshotfinder.geometry import Camera
from screenshotfinder.texels import adjust_to_texels, read_tops


def test_reads_every_rotation_and_fixes_the_camera():
    try:
        assets = Assets(os.environ.get("MC_CLIENT_JAR") or find_client_jar("26.4"))
    except Exception as e:
        pytest.skip(str(e))
    world = (1234, 70, -987)
    blocks = terrain()
    shot, _ = photographer(assets, blocks, world)
    cam = Camera(7.4, 2.62, -3.3, yaw=15, pitch=40, width=1280, height=720, fov=70)
    img = shot(cam)
    # a camera guess that is a bit off, as the first steps give it
    guess = replace(cam, yaw=15.6, pitch=39.4, x=7.45, fov=71)
    found, _ = read_tops(img, guess, assets, range(-1, 6))
    assert len(found) >= 30
    for pos, (spec, allowed, _) in found.items():
        name = spec if isinstance(spec, str) else spec[0]
        truth = blocks[pos]
        assert name == (truth if isinstance(truth, str) else truth[0]), pos
        assert variant4(pos[0] + world[0], pos[1] + world[1], pos[2] + world[2]) in allowed, pos
    fixed = adjust_to_texels(guess, found)
    assert abs(fixed.yaw - cam.yaw) < 0.15 and abs(fixed.pitch - cam.pitch) < 0.15
    assert abs(fixed.x - cam.x) < 0.03 and abs(fixed.z - cam.z) < 0.03


def test_finds_blocks_and_fov_from_colours_alone():
    try:
        assets = Assets(os.environ.get("MC_CLIENT_JAR") or find_client_jar("26.4"))
    except Exception as e:
        pytest.skip(str(e))
    import numpy as np

    from screenshotfinder.texels import camera_from_surface, fov_from_blocks, read_without_camera

    shot, _ = photographer(assets, terrain(), (1234, 70, -987))
    cam = Camera(7.4, 2.62, -3.3, yaw=15, pitch=40, width=1280, height=720, fov=70)
    img = (shot(cam, noise=0.0) * 255).round().astype(np.uint8)
    surfaces = read_without_camera(img, assets)
    assert sum(len(s.blocks) for s in surfaces) >= 20
    first = camera_from_surface(surfaces[0], 1280, 720)
    fov = fov_from_blocks(surfaces, 1280, 720, first.fov if first else 70.0)
    assert abs(fov - 70) < 1.5
    found = camera_from_surface(surfaces[0], 1280, 720, fov)
    assert abs(found.pitch - 40) < 0.5
    assert abs((found.yaw - 15 + 45) % 90 - 45) < 0.5


def test_finds_blocks_in_a_blurry_video_frame():
    """A Discord screenshare: smaller, softer, compressed. Exact colours are gone, so
    the texel borders have to give the grid."""
    try:
        assets = Assets(os.environ.get("MC_CLIENT_JAR") or find_client_jar("26.4"))
    except Exception as e:
        pytest.skip(str(e))
    import io

    import numpy as np
    from PIL import Image

    from screenshotfinder.texels import fov_from_blocks, read_without_camera

    shot, _ = photographer(assets, terrain(), (1234, 70, -987))
    cam = Camera(7.4, 2.62, -3.3, yaw=15, pitch=40, width=1280, height=720, fov=70)
    clean = Image.fromarray((shot(cam, noise=0.0) * 255).round().astype(np.uint8))
    buf = io.BytesIO()
    clean.resize((1024, 576), Image.BICUBIC).save(buf, "JPEG", quality=70, subsampling=2)
    img = np.asarray(Image.open(buf).convert("RGB"))
    surfaces = read_without_camera(img, assets)
    assert sum(len(s.blocks) for s in surfaces) >= 4
    fov = fov_from_blocks(surfaces, 1024, 576, 80.0)
    assert abs(fov - 70) < 3
