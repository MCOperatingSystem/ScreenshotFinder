import numpy as np


class coo_matrix:
    def __init__(self, data, shape):
        _, (self.row, self.col) = data
        self.shape = shape
        self.row, self.col = (np.ascontiguousarray(a, np.int64) for a in (self.row, self.col))
