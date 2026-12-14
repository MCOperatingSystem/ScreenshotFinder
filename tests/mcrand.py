"""Small Python copy of the 1.21.2+ variant picker, for building test scenes."""

M64 = (1 << 64) - 1
MULT = 0x5DEECE66D
MASK48 = (1 << 48) - 1


def _s64(v):
    v &= M64
    return v - (1 << 64) if v >> 63 else v


def _s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >> 31 else v


def get_seed(x, y, z):
    l = _s64(_s32(x * 3129871) ^ _s64(z * 116129781) ^ y)
    l = _s64(l * l * 42317861 + l * 11)
    return l >> 16


def next_int(seed, bound):
    s = (seed ^ MULT) & MASK48
    s = (s * MULT + 11) & MASK48
    bits = s >> 17
    assert bound & (bound - 1) == 0
    return (bound * bits) >> 31


def variant4(x, y, z):
    return next_int(get_seed(x, y, z), 4)


def offset_nibbles(x, z):
    s = get_seed(x, 0, z)
    return s & 15, (s >> 4) & 15, (s >> 8) & 15
