"""Synthetic test scenes drawn with the real game textures."""

import numpy as np

from mcrand import offset_nibbles, variant4
from screenshotfinder.models import model_quads, render_quads
from screenshotfinder.offsets import horizontal, vertical
from screenshotfinder.variants import DEFAULT_TINT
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


def flowers(blocks, seed=3, count=40, kinds=("minecraft:poppy", "minecraft:dandelion", "minecraft:oxeye_daisy")):
    """Flowers on random grass tops: {(x, y, z): block} (positions of the flower block)."""
    rng = np.random.default_rng(seed)
    tops = [p for p, b in blocks.items() if b == GRASS and (p[0], p[1] + 1, p[2]) not in blocks]
    out = {}
    for i in rng.choice(len(tops), min(count, len(tops)), replace=False):
        x, y, z = tops[i]
        out[(x, y + 1, z)] = kinds[int(rng.integers(len(kinds)))]
    return out


def photographer_with_plants(assets, blocks, plants, world_origin):
    shot0, patch = photographer(assets, blocks, world_origin)

    def shot(cam, noise=0.02):
        img, _, z = render(cam, visible_faces(cam, blocks), patch, return_depth=True)
        for (x, y, zz), block in plants.items():
            nx, ny, nz = offset_nibbles(x + world_origin[0], zz + world_origin[2])
            dy = vertical(ny) if block in ("minecraft:short_grass", "minecraft:fern") else 0.0
            off = (horizontal(nx), dy, horizontal(nz))
            render_quads(cam, model_quads(assets, f"minecraft:block/{block.split(':')[1]}", (x, y, zz), off), img, z, tint=DEFAULT_TINT)
        return np.clip(img + np.random.default_rng(0).normal(0, noise, img.shape), 0, 1)

    return shot
