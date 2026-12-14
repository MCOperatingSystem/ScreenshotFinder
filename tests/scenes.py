"""Synthetic test scenes drawn with the real game textures."""

import numpy as np

from mcrand import variant4
from screenshotfinder.render import render, visible_faces
from screenshotfinder.variants import face_table

GRASS = ("minecraft:grass_block", "snowy=false")


def terrain(seed=5, size=28):
    """Grass hills over stone, positions relative to the scene's (0, 0, 0)."""
    rng = np.random.default_rng(seed)
    hm = np.zeros((size, size), int)
    for _ in range(25):
        cx, cz, r, hh = rng.integers(0, size), rng.integers(0, size), rng.integers(2, 6), rng.integers(1, 4)
        for x in range(size):
            for z in range(size):
                if (x - cx) ** 2 + (z - cz) ** 2 < r * r:
                    hm[x, z] = max(hm[x, z], hh)
    blocks = {}
    for x in range(size):
        for z in range(size):
            for y in range(hm[x, z] + 1):
                blocks[(x - 10, y, z - 4)] = GRASS if y == hm[x, z] else "minecraft:stone"
    return blocks


def photographer(assets, blocks, world_origin):
    """Returns shot(cam, noise) drawing the scene as if it stood at world_origin."""
    tables = {
        "minecraft:stone": face_table(assets, "minecraft:stone")[""],
        "minecraft:grass_block": face_table(assets, *GRASS)[GRASS[1]],
    }

    def patch(pos, face):
        spec = blocks[pos]
        name = spec if isinstance(spec, str) else spec[0]
        v = variant4(pos[0] + world_origin[0], pos[1] + world_origin[1], pos[2] + world_origin[2])
        return tables[name]["faces"][face][v]

    def shot(cam, noise=0.02):
        img, _ = render(cam, visible_faces(cam, blocks), patch)
        return np.clip(img + np.random.default_rng(0).normal(0, noise, img.shape), 0, 1)

    return shot, patch
