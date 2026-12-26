import ctypes

import numpy as np

from . import at, lib

I = ctypes.c_int32


def _slide(a, weights, axis):
    a = np.ascontiguousarray(a, np.float64)
    k = np.ascontiguousarray(weights, np.float64)
    out = np.empty_like(a)
    if a.size:
        lib.slide(I(a.shape[0]), I(a.shape[1]), at(a), at(out), at(k), I(len(k) // 2), I(axis))
    return out


def _bell(sigma):
    r = int(4 * float(sigma) + 0.5)
    k = np.exp(-0.5 / (sigma * sigma) * np.arange(-r, r + 1) ** 2)
    return k / k.sum()


def _like(out, a):
    a = np.asarray(a)
    return out.astype(a.dtype, copy=False) if a.dtype.kind in "fiu" else out


def gaussian_filter(a, sigma):
    k = _bell(sigma)
    return _like(_slide(_slide(a, k, 0), k, 1), a)


def gaussian_filter1d(a, sigma, mode="wrap"):
    assert mode == "wrap"
    a = np.asarray(a)
    k = _bell(sigma)
    r = len(k) // 2
    return _like(sum(c * np.roll(a.astype(np.float64), r - i) for i, c in enumerate(k)), a)


def sobel(a, axis=-1):
    axis %= 2
    return _like(_slide(_slide(a, [-1, 0, 1], axis), [1, 2, 1], 1 - axis), a)


def label(on, structure=None):
    on = np.ascontiguousarray(np.asarray(on) != 0, np.uint8)
    out = np.zeros(on.shape, np.int32)
    return out, lib.spots(I(on.shape[0]), I(on.shape[1]), at(on), at(out)) if on.size else 0


def find_objects(lab):
    lab = np.ascontiguousarray(lab, np.int32)
    n = int(lab.max()) if lab.size else 0
    box = np.zeros((n, 4), np.int32)
    lib.boxes(I(lab.shape[0]), I(lab.shape[1]), at(lab), I(n), at(box))
    return [(slice(int(a), int(b)), slice(int(c), int(d))) if b > a else None for a, b, c, d in box]


def binary_dilation(on, iterations=1):
    on = np.asarray(on) != 0
    for _ in range(iterations):
        out = on.copy()
        out[1:] |= on[:-1]
        out[:-1] |= on[1:]
        out[:, 1:] |= on[:, :-1]
        out[:, :-1] |= on[:, 1:]
        on = out
    return on
