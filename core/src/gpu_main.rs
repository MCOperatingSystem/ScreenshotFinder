//! `screenshotfinder-gpu`: the app's picture work on the graphics card.
//!
//! Started once per search, it first writes one line: `card NAME` or `none`.
//! Then it answers requests on stdin (all little-endian u32 / f32):
//!
//! * `1, w, h`, then f32 px[w*h*4] (lum, r, g, b): the picture, kept on the card.
//!   No answer.
//! * `2, nspots, n, side, nrows, npat, min_count`, f32 s0, t0, min_px, then
//!   f32 hs[nspots*9], u32 covered[(w*h+31)/32], f32 table[nrows*256],
//!   u32 rowinfo[nrows*2], f32 pats[npat*4]: the block-top search (see
//!   windows.rs). Answer: f32 out[nspots*side*side*4], or a single u32
//!   0xFFFFFFFF when the card failed.

use ssf_core::{gpu, windows::{Request, Windows}};
use std::io::{Read, Write};

fn read_u32s(r: &mut impl Read, n: usize) -> Option<Vec<u32>> {
    let mut b = vec![0u8; n * 4];
    r.read_exact(&mut b).ok()?;
    Some(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn read_f32s(r: &mut impl Read, n: usize) -> Option<Vec<f32>> {
    Some(read_u32s(r, n)?.into_iter().map(f32::from_bits).collect())
}

fn main() {
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let Some(g) = gpu::get() else {
        let _ = writeln!(out, "none");
        return;
    };
    let _ = writeln!(out, "card {}", g.name);
    let _ = out.flush();
    let mut win = Windows::new(g);
    let (mut w, mut h) = (0u32, 0u32);
    let stdin = std::io::stdin();
    let mut inp = stdin.lock();
    while let Some(kind) = read_u32s(&mut inp, 1) {
        match kind[0] {
            1 => {
                let Some(s) = read_u32s(&mut inp, 2) else { return };
                (w, h) = (s[0], s[1]);
                let Some(px) = read_f32s(&mut inp, (w * h * 4) as usize) else { return };
                win.set_image(w, h, &px);
            }
            2 => {
                let Some(a) = read_u32s(&mut inp, 6) else { return };
                let (nspots, n, side, nrows, npat, min_count) = (a[0], a[1], a[2], a[3], a[4], a[5]);
                let Some(f) = read_f32s(&mut inp, 3) else { return };
                let Some(hs) = read_f32s(&mut inp, (nspots * 9) as usize) else { return };
                let Some(covered) = read_u32s(&mut inp, (w * h).div_ceil(32) as usize) else { return };
                let Some(table) = read_f32s(&mut inp, (nrows * 256) as usize) else { return };
                let Some(rowinfo) = read_u32s(&mut inp, (nrows * 2) as usize) else { return };
                let Some(pats) = read_f32s(&mut inp, (npat * 4) as usize) else { return };
                let req = Request {
                    n, side, min_count, s0: f[0], t0: f[1], min_px: f[2],
                    hs: &hs, covered: &covered, table: &table, rowinfo: &rowinfo, pats: &pats,
                };
                match win.run(&req) {
                    Some(v) => {
                        if out.write_all(bytemuck::cast_slice(&v)).is_err() {
                            return;
                        }
                    }
                    None => {
                        let _ = out.write_all(&u32::MAX.to_le_bytes());
                    }
                }
                let _ = out.flush();
            }
            _ => return,
        }
    }
}
