import ctypes

import numpy as np

from .. import at, lib


def connected_components(g, directed=False):
    out = np.empty(g.shape[0], np.int32)
    n = lib.groups(ctypes.c_int32(g.shape[0]), ctypes.c_int64(len(g.row)), at(g.row), at(g.col), at(out))
    return n, out
