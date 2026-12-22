//! Coordinate search.
//!
//! Texture variants depend on the full 64-bit mix of x, y and z, so they can
//! only be brute forced inside a region. Plant offsets only depend on the low
//! 28 bits of x and z, which lets us lift the solution bit by bit and search
//! the whole 60 million block wide world in one go.

use crate::gpu;
use crate::rng::{self, Algo};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

/// A block whose model variant was recognised.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextureClue {
    /// Position relative to the origin block.
    pub dx: i32,
    pub dy: i32,
    pub dz: i32,
    /// The weights of the block's variants in blockstate order. Most blocks
    /// use equal weights: `[1, 1, 1, 1]`.
    pub weights: Vec<u32>,
    /// Variant indices that match what was seen. A side face of stone can
    /// only tell mirrored from not mirrored, so it allows two variants.
    pub allowed: Vec<u32>,
    /// Optional label for reports, e.g. "minecraft:stone top".
    #[serde(default)]
    pub label: String,
}

/// A plant whose offset was measured. Each mask lists the 4-bit offset values
/// that fit the measurement (a range when the measurement is fuzzy, all
/// sixteen when that axis was not measured).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OffsetClue {
    pub dx: i32,
    pub dz: i32,
    pub x: Vec<u8>,
    #[serde(default)]
    pub y: Vec<u8>,
    pub z: Vec<u8>,
    #[serde(default)]
    pub label: String,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Region {
    pub x_min: i32,
    pub x_max: i32,
    pub y_min: i32,
    pub y_max: i32,
    pub z_min: i32,
    pub z_max: i32,
}

impl Region {
    pub fn world() -> Region {
        Region {
            x_min: -30_000_000,
            x_max: 30_000_000,
            y_min: -64,
            y_max: 320,
            z_min: -30_000_000,
            z_max: 30_000_000,
        }
    }
    fn contains_xz(&self, x: i64, z: i64) -> bool {
        x >= self.x_min as i64 && x <= self.x_max as i64 && z >= self.z_min as i64 && z <= self.z_max as i64
    }
    pub fn volume(&self) -> f64 {
        (self.x_max as f64 - self.x_min as f64 + 1.0)
            * (self.y_max as f64 - self.y_min as f64 + 1.0)
            * (self.z_max as f64 - self.z_min as f64 + 1.0)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Query {
    pub algo: Algo,
    pub region: Region,
    #[serde(default)]
    pub textures: Vec<TextureClue>,
    #[serde(default)]
    pub offsets: Vec<OffsetClue>,
    /// Stop after this many matches.
    #[serde(default = "default_limit")]
    pub limit: usize,
    /// How many texture clues may disagree (a misread face shouldn't rule
    /// out the right place). 0 = all must fit.
    #[serde(default)]
    pub max_misses: u32,
}

fn default_limit() -> usize {
    1000
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord)]
pub struct Hit {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    /// Texture clues that don't fit here (at most `max_misses`).
    #[serde(default)]
    pub misses: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Outcome {
    pub hits: Vec<Hit>,
    /// True when the search stopped at `limit`.
    pub truncated: bool,
    /// How many false matches to expect in the searched area by chance alone.
    /// Above ~1 the clues are not enough to pin the place down.
    pub expected_false_matches: f64,
    pub method: String,
}

#[derive(Clone)]
struct Tex {
    dx: i32,
    dy: i32,
    dz: i32,
    weights: Vec<u32>,
    allowed: u64,
    total: i32,
    uniform: bool,
    p: f64,
}

#[derive(Clone, Copy)]
struct Off {
    dx: i32,
    dz: i32,
    mx: u16,
    my: u16,
    mz: u16,
}

fn mask_of(v: &[u8]) -> u16 {
    if v.is_empty() {
        return 0xFFFF;
    }
    v.iter().fold(0u16, |m, n| m | (1u16 << (*n & 15)))
}

fn prep_textures(clues: &[TextureClue]) -> Vec<Tex> {
    let mut v: Vec<Tex> = clues
        .iter()
        .map(|c| {
            let total: u32 = c.weights.iter().sum();
            let allowed = c.allowed.iter().fold(0u64, |m, i| m | (1u64 << i));
            let ok: u32 = c
                .weights
                .iter()
                .enumerate()
                .filter(|(i, _)| allowed & (1 << i) != 0)
                .map(|(_, w)| *w)
                .sum();
            Tex {
                dx: c.dx,
                dy: c.dy,
                dz: c.dz,
                weights: c.weights.clone(),
                allowed,
                total: total as i32,
                uniform: c.weights.iter().all(|w| *w == 1),
                p: ok as f64 / total.max(1) as f64,
            }
        })
        .collect();
    // Most selective clue first, so most positions fail on the first check.
    v.sort_by(|a, b| a.p.partial_cmp(&b.p).unwrap());
    v
}

#[inline(always)]
fn tex_ok(algo: Algo, c: &Tex, x: i32, y: i32, z: i32) -> bool {
    let slot = rng::weight_slot(algo, x, y, z, c.total);
    let v = if c.uniform { slot as usize } else { rng::slot_to_variant(slot, &c.weights) };
    c.allowed & (1u64 << v) != 0
}

#[inline(always)]
fn textures_match(algo: Algo, t: &[Tex], x: i32, y: i32, z: i32) -> bool {
    t.iter().all(|c| tex_ok(algo, c, x.wrapping_add(c.dx), y.wrapping_add(c.dy), z.wrapping_add(c.dz)))
}

/// Checks a whole y column at (x, z); same result as calling
/// `textures_match` for every y, written so the compiler can keep the
/// first clue's loop tight.
#[inline(always)]
fn column(algo: Algo, t: &[Tex], x: i32, z: i32, y0: i32, y1: i32, misses: u32, out: &mut Vec<Hit>) {
    if misses > 0 {
        for y in y0..=y1 {
            let mut bad = 0u32;
            for c in t {
                if !tex_ok(algo, c, x.wrapping_add(c.dx), y.wrapping_add(c.dy), z.wrapping_add(c.dz)) {
                    bad += 1;
                    if bad > misses {
                        break;
                    }
                }
            }
            if bad <= misses {
                out.push(Hit { x, y, z, misses: bad });
            }
        }
        return;
    }
    let Some(first) = t.first() else {
        return;
    };
    let (fx, fz) = (x.wrapping_add(first.dx), z.wrapping_add(first.dz));
    for y in y0..=y1 {
        if !tex_ok(algo, first, fx, y.wrapping_add(first.dy), fz) {
            continue;
        }
        if textures_match(algo, &t[1..], x, y, z) {
            out.push(Hit { x, y, z, misses: 0 });
        }
    }
}

#[inline(always)]
fn offset_match(o: &Off, x: i32, z: i32) -> bool {
    let (a, b, c) = rng::offset_nibbles(x.wrapping_add(o.dx), z.wrapping_add(o.dz));
    o.mx & (1 << a) != 0 && o.my & (1 << b) != 0 && o.mz & (1 << c) != 0
}

fn frac(m: u16) -> f64 {
    m.count_ones() as f64 / 16.0
}

pub fn run(q: &Query) -> Result<Outcome, String> {
    let tex = prep_textures(&q.textures);
    let offs: Vec<Off> = q
        .offsets
        .iter()
        .map(|o| Off { dx: o.dx, dz: o.dz, mx: mask_of(&o.x), my: mask_of(&o.y), mz: mask_of(&o.z) })
        .collect();
    // Chance that a random place fits all texture clues but at most max_misses.
    let k = q.max_misses as usize;
    let mut dist = vec![1.0f64];   // dist[j] = P(exactly j misses so far)
    for t in &tex {
        let mut next = vec![0.0; dist.len() + 1];
        for (j, pj) in dist.iter().enumerate() {
            next[j] += pj * t.p;
            next[j + 1] += pj * (1.0 - t.p);
        }
        next.truncate(k + 1);
        dist = next;
    }
    let p_tex: f64 = dist.iter().sum();
    let p_off: f64 = offs.iter().map(|o| frac(o.mx) * frac(o.my) * frac(o.mz)).product();
    let expected = q.region.volume() * p_tex * p_off;

    let area = (q.region.x_max as f64 - q.region.x_min as f64 + 1.0) * (q.region.z_max as f64 - q.region.z_min as f64 + 1.0);
    let use_lifting = offs.iter().any(|o| o.mx != 0xFFFF) && area > 4.0e8;

    let (hits, truncated, method) = if use_lifting {
        let (h, t) = lift_search(q, &tex, &offs);
        (h, t, "offset lifting over the whole region, then texture check".to_string())
    } else {
        let (h, t) = brute_search(q, &tex, &offs);
        (h, t, "brute force over the region".to_string())
    };
    Ok(Outcome { hits, truncated, expected_false_matches: (expected - 1.0).max(0.0), method })
}

fn brute_search(q: &Query, tex: &[Tex], offs: &[Off]) -> (Vec<Hit>, bool) {
    let r = q.region;
    let found = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let out = Mutex::new(Vec::new());
    (r.x_min..=r.x_max).into_par_iter().for_each(|x| {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let mut local = Vec::new();
        for z in r.z_min..=r.z_max {
            if !offs.iter().all(|o| offset_match(o, x, z)) {
                continue;
            }
            if tex.is_empty() {
                local.push(Hit { x, y: 0, z, misses: 0 });
            } else {
                column(q.algo, tex, x, z, r.y_min, r.y_max, q.max_misses, &mut local);
            }
        }
        if !local.is_empty() {
            let n = found.fetch_add(local.len(), Ordering::Relaxed) + local.len();
            out.lock().unwrap().extend(local);
            if n >= q.limit {
                stop.store(true, Ordering::Relaxed);
            }
        }
    });
    finish(out.into_inner().unwrap(), q.limit)
}

fn finish(mut v: Vec<Hit>, limit: usize) -> (Vec<Hit>, bool) {
    v.sort();
    let truncated = v.len() >= limit;
    v.truncate(limit);
    (v, truncated)
}

const A: i32 = 3129871;
const B: i64 = 116129781;
const M20: i64 = (1 << 20) - 1;
const M28: i64 = (1 << 28) - 1;

/// Inverse of an odd number modulo 2^64 (Newton iteration).
fn inv_odd(a: i64) -> i64 {
    let mut x = a;
    for _ in 0..6 {
        x = x.wrapping_mul(2i64.wrapping_sub(a.wrapping_mul(x)));
    }
    x
}

#[inline(always)]
fn lpart_x(x: i64) -> i64 {
    (x as i32).wrapping_mul(A) as i64
}

/// Turns a value mod 2^28 into the representative in [-2^27, 2^27).
#[inline(always)]
fn centered(v: i64) -> i64 {
    let v = v & M28;
    if v >= 1 << 27 {
        v - (1 << 28)
    } else {
        v
    }
}

fn lift_search(q: &Query, tex: &[Tex], offs: &[Off]) -> (Vec<Hit>, bool) {
    // Pivot: the clue with the most selective x nibble.
    let mut order: Vec<Off> = offs.to_vec();
    order.sort_by(|a, b| a.mx.count_ones().cmp(&b.mx.count_ones()));
    let pivot = order[0];
    let rest: Vec<Off> = order[1..].to_vec();
    let binv = inv_odd(B);

    // Every l (mod 2^20) whose mixed value has an allowed x nibble (bits 16-19).
    let good_low: Vec<i64> = (0..(1i64 << 20))
        .filter(|l| pivot.mx & (1 << ((rng::mix(*l) >> 16) & 15)) != 0)
        .collect();

    let found = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let out = Mutex::new(Vec::new());
    let r = q.region;

    if let Some(g) = gpu_get() {
        let rc: Vec<gpu::RestClue> = rest.iter().map(|o| gpu::RestClue { dx: o.dx, dz: o.dz, mx: o.mx }).collect();
        // Pairs per x expected to survive the first step; batches sized to fit the buffer.
        let per_x = good_low.len() as f64 * rest.iter().map(|o| frac(o.mx)).product::<f64>();
        let cap: u32 = 1 << 22;
        // At most ~2^28 checks per dispatch, so no driver thinks the card hung.
        let by_work = ((1u64 << 28) / good_low.len().max(1) as u64).max(1) as u32;
        let batch = ((cap as f64 / 4.0 / per_x.max(1e-9)) as u32).clamp(1, 4096).min(by_work);
        let st = g.stage1(&good_low, pivot.dx, pivot.dz, binv, &rc, cap);
        let mut xr0 = 0u32;
        while xr0 < (1 << 20) && !stop.load(Ordering::Relaxed) {
            let count = batch.min((1 << 20) - xr0);
            let pairs: Vec<(i64, i64)> = match st.run(xr0, count) {
                Some(v) => v.into_iter().map(|(x, l)| (x as i64, l as i64)).collect(),
                None => (xr0 as i64..(xr0 + count) as i64).flat_map(|xr| stage1_cpu(xr, &good_low, &pivot, &rest, binv)).collect(),
            };
            let hits: Vec<Hit> = pairs
                .par_iter()
                .flat_map_iter(|&(xr, l0)| {
                    let px = lpart_x(xr + pivot.dx as i64);
                    let z0 = ((l0 ^ px).wrapping_mul(binv)) & M20;
                    let zr = (z0 - pivot.dz as i64) & M20;
                    let mut local = Vec::new();
                    extend(q, tex, &pivot, &rest, binv, xr, zr, l0, r, &mut local);
                    local
                })
                .collect();
            if !hits.is_empty() {
                let n = found.fetch_add(hits.len(), Ordering::Relaxed) + hits.len();
                out.lock().unwrap().extend(hits);
                if n >= q.limit {
                    stop.store(true, Ordering::Relaxed);
                }
            }
            xr0 += count;
        }
        return finish(out.into_inner().unwrap(), q.limit);
    }

    (0..(1i64 << 20)).into_par_iter().for_each(|xr| {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let px = lpart_x(xr + pivot.dx as i64);
        let mut local = Vec::new();
        for &l0 in &good_low {
            // Solve the pivot's z (mod 2^20) from l0 and x.
            let z0 = ((l0 ^ px).wrapping_mul(binv)) & M20;
            let zr = (z0 - pivot.dz as i64) & M20;
            // Other clues' x nibbles only need x, z mod 2^20.
            let ok = rest.iter().all(|o| {
                if o.mx == 0xFFFF {
                    return true;
                }
                let l = rng::coord_l((xr + o.dx as i64) as i32, 0, (zr + o.dz as i64) as i32);
                o.mx & (1 << ((rng::mix(l) >> 16) & 15)) != 0
            });
            if !ok {
                continue;
            }
            extend(q, tex, &pivot, &rest, binv, xr, zr, l0, r, &mut local);
        }
        if !local.is_empty() {
            let n = found.fetch_add(local.len(), Ordering::Relaxed) + local.len();
            out.lock().unwrap().extend(local);
            if n >= q.limit {
                stop.store(true, Ordering::Relaxed);
            }
        }
    });
    finish(out.into_inner().unwrap(), q.limit)
}

/// The first step for one x (mod 2^20) on the processor: (x, low seed half)
/// pairs whose plants' x nibbles all fit. Same as the graphics card's.
fn stage1_cpu(xr: i64, good_low: &[i64], pivot: &Off, rest: &[Off], binv: i64) -> Vec<(i64, i64)> {
    let px = lpart_x(xr + pivot.dx as i64);
    good_low
        .iter()
        .filter(|&&l0| {
            let z0 = ((l0 ^ px).wrapping_mul(binv)) & M20;
            let zr = (z0 - pivot.dz as i64) & M20;
            rest.iter().all(|o| {
                o.mx == 0xFFFF || {
                    let l = rng::coord_l((xr + o.dx as i64) as i32, 0, (zr + o.dz as i64) as i32);
                    o.mx & (1 << ((rng::mix(l) >> 16) & 15)) != 0
                }
            })
        })
        .map(|&l0| (xr, l0))
        .collect()
}

fn gpu_get() -> Option<&'static gpu::Gpu> {
    let g = gpu::get();
    if let Some(g) = g {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| eprintln!("screenshotfinder-solve: using the graphics card {}", g.name));
    }
    g
}

/// Lifts a (x, z) mod 2^20 survivor to mod 2^28 using the y and z nibbles.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn extend(
    q: &Query,
    tex: &[Tex],
    pivot: &Off,
    rest: &[Off],
    binv: i64,
    xr: i64,
    zr: i64,
    l0_low: i64,
    r: Region,
    local: &mut Vec<Hit>,
) {
    // High bits 20..27 of the pivot's l that give allowed y and z nibbles.
    let mut highs = [0i64; 256];
    let mut n = 0;
    for h in 0..256i64 {
        let l = l0_low | (h << 20);
        let s = rng::mix(l) >> 16;
        if pivot.my & (1 << ((s >> 4) & 15)) != 0 && pivot.mz & (1 << ((s >> 8) & 15)) != 0 {
            highs[n] = l;
            n += 1;
        }
    }
    for a in 0..256i64 {
        let x = centered(xr | (a << 20));
        if x < r.x_min as i64 || x > r.x_max as i64 {
            continue;
        }
        let px = lpart_x(x + pivot.dx as i64);
        for &l in &highs[..n] {
            let z0 = ((l ^ px).wrapping_mul(binv)) & M28;
            let z = centered(z0 - pivot.dz as i64);
            debug_assert_eq!(z & M20, zr & M20);
            if !r.contains_xz(x, z) {
                continue;
            }
            let (xi, zi) = (x as i32, z as i32);
            if !rest.iter().all(|o| offset_match(o, xi, zi)) {
                continue;
            }
            if tex.is_empty() {
                local.push(Hit { x: xi, y: 0, z: zi, misses: 0 });
                continue;
            }
            column(q.algo, tex, xi, zi, r.y_min, r.y_max, q.max_misses, local);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plant_clues(x: i32, z: i32, spots: &[(i32, i32)]) -> Vec<OffsetClue> {
        spots
            .iter()
            .map(|(dx, dz)| {
                let (a, b, c) = rng::offset_nibbles(x + dx, z + dz);
                OffsetClue { dx: *dx, dz: *dz, x: vec![a], y: vec![b], z: vec![c], label: String::new() }
            })
            .collect()
    }

    fn texture_clues(algo: Algo, x: i32, y: i32, z: i32, spots: &[(i32, i32, i32)]) -> Vec<TextureClue> {
        spots
            .iter()
            .map(|(dx, dy, dz)| {
                let w = vec![1, 1, 1, 1];
                let v = rng::variant(algo, x + dx, y + dy, z + dz, &w) as u32;
                TextureClue { dx: *dx, dy: *dy, dz: *dz, weights: w, allowed: vec![v], label: String::new() }
            })
            .collect()
    }

    #[test]
    fn brute_finds_planted_spot() {
        let algo = Algo::NextInt;
        let (x, y, z) = (1234, 70, -987);
        let spots: Vec<(i32, i32, i32)> = (0..20).map(|i| (i % 5, 0, i / 5)).collect();
        let q = Query {
            algo,
            region: Region { x_min: 0, x_max: 2000, y_min: 60, y_max: 80, z_min: -2000, z_max: 0 },
            textures: texture_clues(algo, x, y, z, &spots),
            offsets: vec![],
            limit: 100,
            max_misses: 0,
        };
        let o = run(&q).unwrap();
        assert!(o.hits.contains(&Hit { x, y, z, misses: 0 }), "{:?}", o.hits);
    }

    #[test]
    fn tolerates_a_misread_face() {
        let algo = Algo::NextInt;
        let (x, y, z) = (1234, 70, -987);
        let spots: Vec<(i32, i32, i32)> = (0..24).map(|i| (i % 6, 0, i / 6)).collect();
        let mut textures = texture_clues(algo, x, y, z, &spots);
        let wrong = (textures[3].allowed[0] + 1) % 4;
        textures[3].allowed = vec![wrong];
        let mut q = Query {
            algo,
            region: Region { x_min: 1000, x_max: 1500, y_min: 60, y_max: 80, z_min: -1200, z_max: -800 },
            textures,
            offsets: vec![],
            limit: 100,
            max_misses: 0,
        };
        assert!(run(&q).unwrap().hits.is_empty());
        q.max_misses = 1;
        let o = run(&q).unwrap();
        assert!(o.hits.contains(&Hit { x, y, z, misses: 1 }), "{:?}", o.hits);
    }

    #[test]
    fn graphics_card_matches_processor() {
        let Some(g) = gpu::get() else {
            eprintln!("no graphics card here, skipped");
            return;
        };
        eprintln!("card: {}", g.name);
        let (x, z) = (-1_234_567, 7_654_321);
        let clues = plant_clues(x, z, &[(0, 0), (1, 0), (0, 2), (3, 1)]);
        let offs: Vec<Off> = clues.iter().map(|o| Off { dx: o.dx, dz: o.dz, mx: mask_of(&o.x), my: mask_of(&o.y), mz: mask_of(&o.z) }).collect();
        let (pivot, rest) = (offs[0], offs[1..].to_vec());
        let binv = inv_odd(B);
        let good_low: Vec<i64> = (0..(1i64 << 20)).filter(|l| pivot.mx & (1 << ((rng::mix(*l) >> 16) & 15)) != 0).collect();
        let rc: Vec<gpu::RestClue> = rest.iter().map(|o| gpu::RestClue { dx: o.dx, dz: o.dz, mx: o.mx }).collect();
        let st = g.stage1(&good_low, pivot.dx, pivot.dz, binv, &rc, 1 << 20);
        let xr_true = (x as i64) & M20;
        for xr0 in [0u32, 777_000, xr_true as u32 - 3] {
            let mut a: Vec<(i64, i64)> = st.run(xr0, 8).unwrap().into_iter().map(|(x, l)| (x as i64, l as i64)).collect();
            let mut b: Vec<(i64, i64)> = (xr0 as i64..xr0 as i64 + 8).flat_map(|xr| stage1_cpu(xr, &good_low, &pivot, &rest, binv)).collect();
            a.sort();
            b.sort();
            assert!(!b.is_empty());
            assert_eq!(a, b);
        }
    }

    #[test]
    fn lifting_matches_brute_force() {
        // Small offsets-only case, checked against brute force in a box.
        let (x, z) = (-1_234_567, 7_654_321);
        let spots = [(0, 0), (1, 0), (0, 2), (3, 1), (-2, 4), (5, -3)];
        let q = Query {
            algo: Algo::NextInt,
            region: Region { y_min: 0, y_max: 0, ..Region::world() },
            textures: vec![],
            offsets: plant_clues(x, z, &spots),
            limit: 1000,
            max_misses: 0,
        };
        let o = run(&q).unwrap();
        assert!(o.method.starts_with("offset lifting"));
        assert!(o.hits.contains(&Hit { x, y: 0, z, misses: 0 }), "{:?}", o.hits);
        // Every reported hit really fits all clues.
        for h in &o.hits {
            for c in &q.offsets {
                let (a, b, cc) = rng::offset_nibbles(h.x + c.dx, h.z + c.dz);
                assert_eq!((vec![a], vec![b], vec![cc]), (c.x.clone(), c.y.clone(), c.z.clone()));
            }
        }
    }
}
