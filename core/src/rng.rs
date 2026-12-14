//! The position-based randomness Minecraft uses when it draws blocks.
//!
//! Two things are random per block position, and neither depends on the
//! world seed, only on the coordinates:
//!
//! * which model variant a block uses (stone, grass, sand, dirt, ... have 2-4
//!   look-alike variants that are rotated or mirrored copies), and
//! * the small horizontal (and for some plants vertical) offset of flowers,
//!   grass, bamboo, pointed dripstone and similar plants.
//!
//! The formulas were checked against the decompiled 26.4 client
//! (`Mth.getSeed`, `ModelBlockRenderer.tesselateBlock`, `WeightedList`,
//! `BlockBehaviour.Properties.offsetType`).

pub const MULT: i64 = 0x5DEECE66D;
pub const MASK48: i64 = (1i64 << 48) - 1;

/// Which algorithm picks the model variant. Mojang changed it twice and
/// Sodium had its own for a while.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Algo {
    /// Minecraft 1.12.2 and older.
    Legacy,
    /// Minecraft 1.13 up to 1.21.1: `abs((int) random.nextLong()) % total`.
    NextLong,
    /// Minecraft 1.21.2 and newer: `random.nextInt(total)`.
    NextInt,
    /// Sodium 0.1 - 0.4.1 (Minecraft 1.16 - 1.18.2).
    Sodium16,
    /// Sodium 0.4.2 - 0.4.8 (Minecraft 1.19 - 1.19.3).
    Sodium19,
}

impl Algo {
    /// Picks the algorithm for a Minecraft version string such as "1.20.1"
    /// or "26.4". Sodium has to be chosen explicitly.
    pub fn for_version(v: &str) -> Option<Algo> {
        let mut it = v.trim().split(|c: char| c == '.' || c == '-' || c == ' ');
        let major: u32 = it.next()?.parse().ok()?;
        let minor: u32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        let patch: u32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        if major >= 2 {
            // New year-based numbering (26.1 and later).
            return Some(Algo::NextInt);
        }
        Some(match (minor, patch) {
            (m, _) if m <= 12 => Algo::Legacy,
            (m, _) if m <= 20 => Algo::NextLong,
            (21, p) if p <= 1 => Algo::NextLong,
            _ => Algo::NextInt,
        })
    }
}

/// `(long)(x * 3129871) ^ (long)z * 116129781L ^ (long)y`, before mixing.
#[inline(always)]
pub fn coord_l(x: i32, y: i32, z: i32) -> i64 {
    (x.wrapping_mul(3129871) as i64) ^ (z as i64).wrapping_mul(116129781) ^ (y as i64)
}

/// The mixed value before the final `>> 16`.
#[inline(always)]
pub fn mix(l: i64) -> i64 {
    l.wrapping_mul(l).wrapping_mul(42317861).wrapping_add(l.wrapping_mul(11))
}

/// `Mth.getSeed(x, y, z)`.
#[inline(always)]
pub fn get_seed(x: i32, y: i32, z: i32) -> i64 {
    mix(coord_l(x, y, z)) >> 16
}

#[inline(always)]
fn lcg_next(seed: &mut i64, bits: u32) -> i32 {
    *seed = seed.wrapping_mul(MULT).wrapping_add(0xB) & MASK48;
    (*seed >> (48 - bits)) as i32
}

/// `java.util.Random.nextInt(bound)` after `setSeed(seed)`.
#[inline(always)]
fn java_next_int(seed: i64, bound: i32) -> i32 {
    let mut s = (seed ^ MULT) & MASK48;
    if bound & (bound - 1) == 0 {
        return ((bound as i64 * lcg_next(&mut s, 31) as i64) >> 31) as i32;
    }
    loop {
        let bits = lcg_next(&mut s, 31);
        let val = bits % bound;
        if bits.wrapping_sub(val).wrapping_add(bound - 1) >= 0 {
            return val;
        }
    }
}

/// `(int) java.util.Random.nextLong()` after `setSeed(seed)`.
#[inline(always)]
fn java_next_long_int(seed: i64) -> i32 {
    let mut s = (seed ^ MULT) & MASK48;
    let hi = lcg_next(&mut s, 32) as i64;
    let lo = lcg_next(&mut s, 32) as i64;
    ((hi << 32).wrapping_add(lo)) as i32
}

#[inline(always)]
fn stafford13(mut z: i64) -> i64 {
    z = (z ^ ((z as u64) >> 30) as i64).wrapping_mul(0xBF58476D1CE4E5B9u64 as i64);
    z = (z ^ ((z as u64) >> 27) as i64).wrapping_mul(0x94D049BB133111EBu64 as i64);
    z ^ ((z as u64) >> 31) as i64
}

#[inline(always)]
fn sodium19(seed: i64) -> i32 {
    let l = seed ^ 7640891576956012809;
    let m = l.wrapping_add(-7046029254386353131);
    let l = stafford13(l);
    let m = stafford13(m);
    (l.wrapping_add(m).rotate_left(17).wrapping_add(l)) as i32
}

#[inline(always)]
fn sodium16(mut seed: i64) -> i32 {
    const PHI: i64 = 0x9E3779B97F4A7C15u64 as i64;
    seed ^= ((seed as u64) >> 33) as i64;
    seed = seed.wrapping_mul(0xff51afd7ed558ccdu64 as i64);
    seed ^= ((seed as u64) >> 33) as i64;
    seed = seed.wrapping_mul(0xc4ceb9fe1a85ec53u64 as i64);
    seed ^= ((seed as u64) >> 33) as i64;
    seed = seed.wrapping_add(PHI);
    let r1 = stafford13(seed);
    let r2 = stafford13(seed.wrapping_add(PHI));
    r1.wrapping_add(r2) as i32
}

/// Java's `Math.abs(v) % m` (keeps Java's sign rules for `Integer.MIN_VALUE`).
#[inline(always)]
fn abs_mod(v: i32, m: i32) -> i32 {
    v.wrapping_abs() % m
}

/// The weight slot (0..total) the renderer draws at this position.
#[inline(always)]
pub fn weight_slot(algo: Algo, x: i32, y: i32, z: i32, total: i32) -> i32 {
    match algo {
        Algo::Legacy => abs_mod((mix(coord_l(x, y, z)) as i32) >> 16, total),
        Algo::NextLong => abs_mod(java_next_long_int(get_seed(x, y, z)), total),
        Algo::NextInt => java_next_int(get_seed(x, y, z), total),
        Algo::Sodium16 => abs_mod(sodium16(get_seed(x, y, z)), total),
        Algo::Sodium19 => abs_mod(sodium19(get_seed(x, y, z)), total),
    }
}

/// Maps a weight slot to the variant index using the variants' weights.
#[inline(always)]
pub fn slot_to_variant(slot: i32, weights: &[u32]) -> usize {
    let mut acc = 0i32;
    for (i, w) in weights.iter().enumerate() {
        acc += *w as i32;
        if slot < acc {
            return i;
        }
    }
    weights.len().saturating_sub(1)
}

/// The model variant index used at this position.
#[inline(always)]
pub fn variant(algo: Algo, x: i32, y: i32, z: i32, weights: &[u32]) -> usize {
    let total: i32 = weights.iter().map(|w| *w as i32).sum();
    slot_to_variant(weight_slot(algo, x, y, z, total), weights)
}

/// The three 4-bit offset values (x, y, z) of an offset plant at (x, z).
/// Every Minecraft version uses `getSeed(x, 0, z)` for this.
#[inline(always)]
pub fn offset_nibbles(x: i32, z: i32) -> (u8, u8, u8) {
    let s = get_seed(x, 0, z);
    ((s & 15) as u8, ((s >> 4) & 15) as u8, ((s >> 8) & 15) as u8)
}

/// Horizontal offset in blocks for a nibble, clamped like the game does.
pub fn horizontal_offset(nibble: u8, max_horizontal: f32) -> f64 {
    let v = ((nibble as f32 / 15.0) as f64 - 0.5) * 0.5;
    v.clamp(-(max_horizontal as f64), max_horizontal as f64)
}

/// Vertical offset in blocks for a nibble (only XYZ plants such as short grass).
pub fn vertical_offset(nibble: u8, max_vertical: f32) -> f64 {
    ((nibble as f32 / 15.0) as f64 - 1.0) * max_vertical as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_table() {
        assert_eq!(Algo::for_version("1.8.9"), Some(Algo::Legacy));
        assert_eq!(Algo::for_version("1.12.2"), Some(Algo::Legacy));
        assert_eq!(Algo::for_version("1.13"), Some(Algo::NextLong));
        assert_eq!(Algo::for_version("1.20.4"), Some(Algo::NextLong));
        assert_eq!(Algo::for_version("1.21.1"), Some(Algo::NextLong));
        assert_eq!(Algo::for_version("1.21.2"), Some(Algo::NextInt));
        assert_eq!(Algo::for_version("1.21.11"), Some(Algo::NextInt));
        assert_eq!(Algo::for_version("26.4"), Some(Algo::NextInt));
    }

    #[test]
    fn offsets_in_range() {
        for x in -50..50 {
            for z in -50..50 {
                let (a, b, c) = offset_nibbles(x, z);
                assert!(a < 16 && b < 16 && c < 16);
            }
        }
        assert_eq!(horizontal_offset(0, 0.25), -0.25);
        assert_eq!(horizontal_offset(15, 0.25), 0.25);
        assert_eq!(horizontal_offset(15, 0.125), 0.125);
    }
}
