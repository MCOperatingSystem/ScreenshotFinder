import numpy as np


class Rotation:
    def __init__(self, m):
        self.m = m

    @staticmethod
    def from_rotvec(v):
        v = np.asarray(v, np.float64)
        a = float(np.linalg.norm(v))
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        s, c = (np.sin(a) / a, (1 - np.cos(a)) / (a * a)) if a > 1e-6 else (1 - a * a / 6, 0.5 - a * a / 24)
        return Rotation(np.eye(3) + s * K + c * K @ K)

    def as_matrix(self):
        return self.m
