"""Plants that the game shifts by a random per-position offset.

Taken from the 26.4 client (`Blocks`, `offsetType`, `getMaxHorizontalOffset`).
The offset only depends on x and z, never on y or the world seed.
"""

from __future__ import annotations

# block -> (has vertical offset, max horizontal offset, max vertical offset)
OFFSET_BLOCKS: dict[str, tuple[bool, float, float]] = {}

_XZ = """mangrove_propagule tall_seagrass dandelion golden_dandelion torchflower poppy blue_orchid allium
azure_bluet red_tulip orange_tulip white_tulip pink_tulip oxeye_daisy cornflower wither_rose
lily_of_the_valley sunflower lilac rose_bush peony tall_grass large_fern pitcher_plant bamboo_sapling
bamboo warped_roots nether_sprouts crimson_roots hanging_roots open_eyeblossom closed_eyeblossom"""
_XYZ = "short_grass fern short_dry_grass tall_dry_grass"

for _b in _XZ.split():
    OFFSET_BLOCKS["minecraft:" + _b] = (False, 0.25, 0.2)
for _b in _XYZ.split():
    OFFSET_BLOCKS["minecraft:" + _b] = (True, 0.25, 0.2)
OFFSET_BLOCKS["minecraft:pointed_dripstone"] = (False, 0.125, 0.2)
OFFSET_BLOCKS["minecraft:sulfur_spike"] = (False, 0.125, 0.2)
OFFSET_BLOCKS["minecraft:small_dripleaf"] = (True, 0.25, 0.1)
OFFSET_BLOCKS["minecraft:grass"] = (True, 0.25, 0.2)  # name before 1.20.3


def horizontal(n: int, max_h: float = 0.25) -> float:
    v = (float(_f32(n / 15.0)) - 0.5) * 0.5
    return max(-max_h, min(max_h, v))


def vertical(n: int, max_v: float = 0.2) -> float:
    return (float(_f32(n / 15.0)) - 1.0) * max_v


def _f32(v: float) -> float:
    import struct

    return struct.unpack("f", struct.pack("f", v))[0]


def horizontal_mask(measured: float, tolerance: float = 0.02, max_h: float = 0.25) -> list[int]:
    """Nibbles whose horizontal offset is within `tolerance` blocks of the measurement."""
    return [n for n in range(16) if abs(horizontal(n, max_h) - measured) <= tolerance + 1e-9]


def vertical_mask(measured: float, tolerance: float = 0.02, max_v: float = 0.2) -> list[int]:
    return [n for n in range(16) if abs(vertical(n, max_v) - measured) <= tolerance + 1e-9]
