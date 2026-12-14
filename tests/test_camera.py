import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from scenes import photographer, terrain  # noqa: E402

from screenshotfinder.assets import Assets, find_client_jar
from screenshotfinder.camera_estimate import estimate
from screenshotfinder.geometry import Camera


@pytest.fixture(scope="module")
def shot():
    try:
        assets = Assets(os.environ.get("MC_CLIENT_JAR") or find_client_jar("26.4"))
    except Exception as e:
        pytest.skip(f"no client jar: {e}")
    return photographer(assets, terrain(), (1234, 70, -987))[0]


@pytest.mark.parametrize("yaw,pitch,fov", [(-15, 35, 70), (30, 20, 70), (-60, 50, 90), (100, 25, 70)])
def test_angles_with_known_fov(shot, yaw, pitch, fov):
    img = shot(Camera(6.3, 6.6, -7.5, yaw=yaw, pitch=pitch, width=960, height=540, fov=fov))
    e = estimate(img, fov=fov)
    dy = (e.yaw - yaw % 90 + 45) % 90 - 45
    assert abs(dy) < 0.5 and abs(e.pitch - pitch) < 0.5, e


def test_angles_and_fov(shot):
    img = shot(Camera(6.3, 6.6, -7.5, yaw=-15, pitch=35, width=960, height=540, fov=70))
    e = estimate(img)
    assert abs((e.yaw - 75 + 45) % 90 - 45) < 0.5 and abs(e.pitch - 35) < 0.5 and abs(e.fov - 70) < 2, e
