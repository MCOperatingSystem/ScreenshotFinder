import ctypes

import numpy as np

from .. import at, lib


class QhullError(RuntimeError):
    pass


class ConvexHull:
    def __init__(self, points):
        p = np.ascontiguousarray(points, np.float64)
        out = np.empty(2 * len(p) + 2, np.int32)
        n = lib.hull(ctypes.c_int32(len(p)), at(p), at(out)) if len(p) >= 3 else 0
        if n < 3:
            raise QhullError("the points are on one line")
        self.vertices = out[:n].copy()


class cKDTree:
    def __init__(self, points):
        self.points = np.asarray(points, np.float64)

    def query_ball_point(self, c, r):
        d = self.points - c
        return np.nonzero((d * d).sum(axis=1) <= r * r)[0].tolist()
