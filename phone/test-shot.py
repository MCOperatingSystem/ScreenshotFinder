"""Draws a Minecraft-like screenshot of a known place (flat grass from above) for test.mjs: test-shot.py OUT.png"""
import os
import sys

import numpy as np
from PIL import Image

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "..", "tests"), os.path.join(here, "..")]
from scenes import GRASS, photographer  # noqa: E402

from screenshotfinder.assets import Assets, find_client_jar  # noqa: E402
from screenshotfinder.geometry import Camera  # noqa: E402

blocks = {(x, 0, z): GRASS for x in range(-20, 21) for z in range(-20, 21)}
shot, _ = photographer(Assets(find_client_jar("26.4")), blocks, (-321, 90, 654))
img = shot(Camera(0.3, 9.0, -0.6, yaw=31, pitch=90, width=960, height=540, fov=70))
Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(sys.argv[1])
