"""The few parts of SciPy that ScreenshotFinder uses, for phones: SciPy itself has no
Android version. Same names, same answers (tests/test_phone.py compares the two)."""

import ctypes
import os

import numpy as np

lib = ctypes.CDLL(os.environ.get("SCREENSHOTFINDER_PICTURE", "libpicture.so"))
for _name in ("groups", "spots", "slide", "hull"):
    getattr(lib, _name).restype = ctypes.c_int32


def at(a: np.ndarray):
    return a.ctypes.data_as(ctypes.c_void_p)
