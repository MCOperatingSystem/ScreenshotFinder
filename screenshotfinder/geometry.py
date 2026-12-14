"""Minecraft camera model: projects world points into a screenshot."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .variants import NORMAL, face_point


@dataclass
class Camera:
    """Eye position in world coordinates, yaw/pitch as shown by F3.

    yaw 0 looks south (+z), 90 west, 180 north, -90 east; positive pitch looks
    down. `fov` is the vertical field of view from the video settings
    (default 70). Speed and sprint FOV effects are not applied.
    """

    x: float
    y: float
    z: float
    yaw: float
    pitch: float
    width: int
    height: int
    fov: float = 70.0

    def basis(self):
        yw, pt = math.radians(self.yaw), math.radians(self.pitch)
        f = np.array([-math.sin(yw) * math.cos(pt), -math.sin(pt), math.cos(yw) * math.cos(pt)])
        # f x up, written out so it stays defined looking straight down (pitch 90).
        r = np.array([-math.cos(yw), 0.0, -math.sin(yw)])
        u = np.cross(r, f)
        return f, r, u

    @property
    def focal(self) -> float:
        return (self.height / 2) / math.tan(math.radians(self.fov) / 2)

    def project(self, pts) -> tuple[np.ndarray, np.ndarray]:
        """(N,3) world points -> (N,2) pixel positions and (N,) depths."""
        f, r, u = self.basis()
        d = np.atleast_2d(np.asarray(pts, dtype=np.float64)) - [self.x, self.y, self.z]
        zc = d @ f
        k = self.focal / np.where(np.abs(zc) < 1e-9, 1e-9, zc)
        px = self.width / 2 + (d @ r) * k
        py = self.height / 2 - (d @ u) * k
        return np.stack([px, py], axis=1), zc

    def faces_camera(self, block, face: str) -> bool:
        n = np.array(NORMAL[face], dtype=np.float64)
        centre = np.asarray(block, dtype=np.float64) + 0.5 + n * 0.5
        return float((np.array([self.x, self.y, self.z]) - centre) @ n) > 0


def face_corners_world(block, face: str) -> np.ndarray:
    """World positions of a face's canonical TL, TR, BR, BL corners."""
    b = np.asarray(block, dtype=np.float64)
    return np.array([b + face_point(face, c, r) / 16.0 for c, r in ((0, 0), (16, 0), (16, 16), (0, 16))])


def face_corners_image(cam: Camera, block, face: str):
    """Pixel corners of a block face, or None when it is behind the camera."""
    px, depth = cam.project(face_corners_world(block, face))
    if (depth <= 0.05).any():
        return None
    return px
