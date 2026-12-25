"""The graphics card, through the screenshotfinder-gpu helper (wgpu: Vulkan on
AMD, Intel and Nvidia). Everything here has a processor fallback: card() is
None when there is no usable card."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_card = None
_lock = threading.Lock()


def helper_path() -> str | None:
    for p in (os.environ.get("SCREENSHOTFINDER_GPU"), shutil.which("screenshotfinder-gpu"),
              os.path.join(HERE, "..", "core", "target", "release", "screenshotfinder-gpu" + (".exe" if os.name == "nt" else "")),
              "/usr/lib/screenshotfinder/screenshotfinder-gpu"):
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


class Card:
    def __init__(self, path: str):
        self.proc = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL)
        line = self.proc.stdout.readline().decode(errors="replace").strip()
        self.name = line[5:] if line.startswith("card ") else None
        self.pid = os.getpid()

    def set_image(self, img: np.ndarray, lum: np.ndarray):
        """Puts the picture (float rgb, 0-1) on the card for the searches that follow."""
        h, w = lum.shape
        px = np.concatenate([lum[..., None], img[..., :3]], axis=2).astype(np.float32)
        with _lock:
            self.proc.stdin.write(np.array([1, w, h], np.uint32).tobytes() + px.tobytes())
            self.proc.stdin.flush()
        self.size = (w, h)

    def windows(self, hs, covered, table, rowinfo, pats, n: int, side: int, s0: float, t0: float,
                min_px: float, min_count: int):
        """The block-top search for many spots (see core/src/windows.rs): per spot
        and 16 x 16 window (best score, best row, best score of a row with another
        picture, texels read)."""
        S = len(hs)
        bits = np.packbits(np.asarray(covered, bool).ravel(), bitorder="little")
        bits = np.concatenate([bits, np.zeros((-len(bits)) % 4, np.uint8)])
        head = np.array([2, S, n, side, len(table), len(pats), min_count], np.uint32)
        msg = b"".join([head.tobytes(), np.array([s0, t0, min_px], np.float32).tobytes(),
                        np.ascontiguousarray(hs, np.float32).tobytes(), bits.tobytes(),
                        np.ascontiguousarray(table, np.float32).tobytes(),
                        np.ascontiguousarray(rowinfo, np.uint32).tobytes(),
                        np.ascontiguousarray(pats, np.float32).tobytes()])
        size = S * side * side * 16
        with _lock:
            self.proc.stdin.write(msg)
            self.proc.stdin.flush()
            first = self.proc.stdout.read(4)
            if len(first) < 4 or first == b"\xff\xff\xff\xff":
                raise RuntimeError("the graphics card failed")
            rest = self.proc.stdout.read(size - 4)
        if len(rest) != size - 4:
            raise RuntimeError("the graphics card helper stopped")
        return np.frombuffer(first + rest, np.float32).reshape(S, side * side, 4)


def card() -> Card | None:
    """The graphics card helper, started once per process; None without a card
    (or with SCREENSHOTFINDER_NO_GPU set)."""
    global _card
    if os.environ.get("SCREENSHOTFINDER_NO_GPU"):
        return None
    if _card is not None and _card.pid == os.getpid():
        return _card if _card.name else None
    path = helper_path()
    if path is None:
        return None
    try:
        _card = Card(path)
    except OSError:
        return None
    return _card if _card.name else None


def drop():
    """Stops using the card for the rest of this process (after it failed)."""
    global _card
    if _card is not None:
        _card.name = None
