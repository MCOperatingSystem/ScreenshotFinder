# SPDX-License-Identifier: GPL-3.0-or-later
"""The phone app's side of ScreenshotFinder: the same search as on a computer. SciPy has no
Android version, so scipy/ next to this file stands in for the parts of it that are used."""

import io
import os
import shutil
import threading
import time
import traceback

import phone

os.environ["XDG_CACHE_HOME"] = phone.files          # the downloaded textures stay
os.environ["SCREENSHOTFINDER_NO_GPU"] = "1"
if hasattr(os, "fork"):
    os.environ["SCREENSHOTFINDER_FORK"] = "1"
if phone.android():
    os.environ["SCREENSHOTFINDER_SOLVER"] = phone.program("screenshotfinder-solve")
    os.environ["SCREENSHOTFINDER_PICTURE"] = os.path.join(phone.libs, "libpicture.so")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from screenshotfinder.assets import VERSIONS, Assets, find_client_jar  # noqa: E402
from screenshotfinder.auto import find as search  # noqa: E402
from screenshotfinder.messages import parse_center, plain_error  # noqa: E402
from screenshotfinder.solver import algo_for_version  # noqa: E402

_stop = threading.Event()
_maps = {}


class Stopped(BaseException):
    pass


def _tell(what):
    if _stop.is_set():
        raise Stopped
    phone.busy(what, None)
    phone.emit("progress", what)


def versions():
    return VERSIONS


def picture(path):
    """Keeps the screenshot (picked files are only lent) and says how big it is."""
    keep = os.path.join(phone.files, "screenshot")
    if path != keep:
        shutil.move(path, keep)
    try:
        with Image.open(keep) as im:
            im.load()
            return {"path": keep, "width": im.width, "height": im.height, "at": time.time()}
    except Exception as e:
        raise phone.Problem("That picture can't be read. Pick a .png or .jpg screenshot from Minecraft.") from e


def find(version, center, distance, fov, low, high):
    _stop.clear()
    place = parse_center(center) if center.strip() else (0, 0)
    if place is None:
        raise phone.Problem("Type where to search around as x, z (like 100, -250), or the X Y Z from F3.")
    low, high = min(low, high), max(low, high)
    # (a place to search around only counts together with a distance)
    distance = distance or (2000 if center.strip() else 0)
    region = distance and {"x_min": place[0] - distance, "x_max": place[0] + distance, "y_min": low, "y_max": high,
                           "z_min": place[1] - distance, "z_max": place[1] + distance}
    try:
        _tell("Getting Minecraft's textures")
        jar = find_client_jar(version)
        real = os.path.basename(jar).removesuffix(".jar") if version == "latest" else version
        img = np.asarray(Image.open(os.path.join(phone.files, "screenshot")).convert("RGB"))
        r = search(img, Assets(jar), algo_for_version(real), region or None, fov=fov or None, progress=_tell, y_range=(low, high))
    except Stopped:
        return None
    except Exception as e:
        traceback.print_exc()
        raise phone.Problem(plain_error(e, version).replace("start that version once in the launcher, then press", "press")
                            .replace("Drop a", "Pick a").replace("The computer", "The phone").replace("The disk", "The phone's storage")
                            .replace("close Minecraft and other big apps", "close other apps")) from e
    finally:
        phone.busy(None)
    _maps.clear()
    for tag, im in r.maps.items():
        f = io.BytesIO()
        im.save(f, "PNG")
        _maps[tag] = f.getvalue()
    places = []
    for c in r.candidates:
        x, y, z = c.eye
        look = "" if c.tag == "screen" else f" {c.yaw:.1f} {c.pitch:.1f}"
        places.append({"x": int(np.floor(x)), "y": int(np.floor(y - 1.62 + 1e-6)), "z": int(np.floor(z)), "tp": f"/tp @s {x:.2f} {y - 1.62:.2f} {z:.2f}{look}",
                       "blocks": c.clues, "plants": c.plants, "misses": c.misses, "screen": c.tag == "screen", "map": c.tag if c.tag in _maps else None})
    return {"places": places, "notes": r.notes, "map": next(iter(_maps), None), "version": real}


def stop():
    _stop.set()


def serve(path, query):
    if path == "screenshot":
        return "image/*", os.path.join(phone.files, "screenshot")
    if path == "map" and query.get("of") in _maps:
        return "image/png", _maps[query["of"]]
    return None
