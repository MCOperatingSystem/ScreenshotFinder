//! Block-top search on the graphics card.
//!
//! For every spot where a block top may start, the camera guess gives a map
//! from texel coordinates to pixels. The card reads the n x n texels around
//! it from the picture (pass 1), then compares every 16 x 16 window of them
//! (masked correlation of brightness) with every remembered rotation of every
//! block, counting only blocks whose colour fits the window's mean colour
//! (pass 2). Per window it keeps the best rotation, its score, and the best
//! score of a rotation that shows another picture; the app picks the winner
//! per spot. Same maths as `Reader._window_search` in texels.py.

use crate::gpu::Gpu;
use wgpu::util::DeviceExt;

const SHADER: &str = r#"
struct Params {
    nspots: u32,
    n: u32,
    side: u32,
    nrows: u32,
    min_count: u32,
    npat: u32,
    w: u32,
    h: u32,
    s0: f32,
    t0: f32,
    min_px: f32,
    _pad: f32,
};

@group(0) @binding(0) var<storage, read> p: Params;
@group(0) @binding(1) var<storage, read> img: array<vec4<f32>>;     // w * h: lum, r, g, b
@group(0) @binding(2) var<storage, read> covered: array<u32>;       // bit per pixel
@group(0) @binding(3) var<storage, read> hs: array<f32>;            // nspots * 9
@group(0) @binding(4) var<storage, read_write> tex: array<vec4<f32>>; // nspots * n * n: lum (-1 unreadable), rgb
@group(0) @binding(5) var<storage, read> table: array<f32>;         // nrows * 256
@group(0) @binding(6) var<storage, read> rowinfo: array<vec2<u32>>; // (block, picture id)
@group(0) @binding(7) var<storage, read> pats: array<vec4<f32>>;    // tinted, chroma r, g, b
@group(0) @binding(8) var<storage, read_write> outp: array<vec4<f32>>; // best, row, second, count

fn hmap(o: u32, s: f32, t: f32) -> vec3<f32> {
    let x = hs[o] * s + hs[o + 1u] * t + hs[o + 2u];
    let y = hs[o + 3u] * s + hs[o + 4u] * t + hs[o + 5u];
    let w = hs[o + 6u] * s + hs[o + 7u] * t + hs[o + 8u];
    return vec3<f32>(x / w, y / w, w);
}

fn pix(x: u32, y: u32) -> vec4<f32> {
    return img[y * p.w + x];
}

fn bilinear(px: f32, py: f32) -> vec4<f32> {
    let x = clamp(px - 0.5, 0.0, f32(p.w) - 1.001);
    let y = clamp(py - 0.5, 0.0, f32(p.h) - 1.001);
    let x0 = u32(floor(x));
    let y0 = u32(floor(y));
    let fx = x - f32(x0);
    let fy = y - f32(y0);
    return (pix(x0, y0) * (1.0 - fx) + pix(x0 + 1u, y0) * fx) * (1.0 - fy)
         + (pix(x0, y0 + 1u) * (1.0 - fx) + pix(x0 + 1u, y0 + 1u) * fx) * fy;
}

@compute @workgroup_size(64)
fn texels(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = gid.x + gid.y * nw.x * 64u;
    let nn = p.n * p.n;
    if (i >= p.nspots * nn) { return; }
    let spot = i / nn;
    let a = (i % nn) / p.n;      // row: t
    let b = i % p.n;             // column: s
    let o = spot * 9u;
    var sum = vec4<f32>(0.0);
    var ok = true;
    for (var si = 0u; si < 2u; si++) {
        for (var sj = 0u; sj < 2u; sj++) {
            let s = p.s0 + f32(b) + (f32(sj) + 0.5) / 2.0;
            let t = p.t0 + f32(a) + (f32(si) + 0.5) / 2.0;
            let q = hmap(o, s, t);
            let good = q.z > 0.0 && q.x >= 1.0 && q.y >= 1.0 && q.x < f32(p.w) - 1.0 && q.y < f32(p.h) - 1.0;
            if (good) {
                sum += bilinear(q.x, q.y);
            } else {
                ok = false;
            }
        }
    }
    let sc = p.s0 + f32(b) + 0.5;
    let tc = p.t0 + f32(a) + 0.5;
    let c = hmap(o, sc, tc);
    let u = hmap(o, sc + 1.0, tc);
    let v = hmap(o, sc, tc + 1.0);
    let size = min(length(u.xy - c.xy), length(v.xy - c.xy));
    if (!(size >= p.min_px)) { ok = false; }
    if (ok) {
        let xi = u32(clamp(c.x, 0.0, f32(p.w) - 1.0));
        let yi = u32(clamp(c.y, 0.0, f32(p.h) - 1.0));
        let k = yi * p.w + xi;
        if ((covered[k / 32u] & (1u << (k % 32u))) != 0u) { ok = false; }
    }
    if (ok) {
        tex[i] = sum / 4.0;
    } else {
        tex[i] = vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    }
}

@compute @workgroup_size(64)
fn windows(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = gid.x + gid.y * nw.x * 64u;
    let nw2 = p.side * p.side;
    if (i >= p.nspots * nw2) { return; }
    let spot = i / nw2;
    let w = i % nw2;
    let t0 = w / p.side;
    let s0 = w % p.side;
    let base = spot * p.n * p.n;
    var x: array<f32, 256>;
    var m: array<f32, 256>;
    var cnt = 0.0;
    var sx = 0.0;
    var col = vec3<f32>(0.0);
    for (var a = 0u; a < 16u; a++) {
        for (var b = 0u; b < 16u; b++) {
            let v = tex[base + (t0 + a) * p.n + s0 + b];
            let k = a * 16u + b;
            if (v.x >= 0.0) {
                x[k] = v.x; m[k] = 1.0; cnt += 1.0; sx += v.x; col += v.yzw;
            } else {
                x[k] = 0.0; m[k] = 0.0;
            }
        }
    }
    if (cnt < f32(p.min_count)) {
        outp[i] = vec4<f32>(-2.0, 0.0, -2.0, cnt);
        return;
    }
    // which blocks' colours fit the window (texels.py: _colour_mean_fits_all)
    let c = col / cnt;
    let mean = (c.x + c.y + c.z) / 3.0;
    var fits = 0u;
    for (var q = 0u; q < p.npat; q++) {
        let pt = pats[q];
        var good = false;
        if (pt.x > 0.5) {
            let sat = (max(c.x, max(c.y, c.z)) - min(c.x, min(c.y, c.z))) / max(mean, 1e-9);
            good = sat > 0.15 && c.y >= c.z;
        } else {
            let ch = c / max(c.x + c.y + c.z, 1e-9);
            let d = abs(ch - pt.yzw);
            good = max(d.x, max(d.y, d.z)) < 0.04;
        }
        if (good && mean >= 0.03) { fits |= 1u << q; }
    }
    let xm = sx / cnt;
    var vx = 0.0;
    for (var k = 0u; k < 256u; k++) {
        x[k] = (x[k] - xm) * m[k];
        vx += x[k] * x[k];
    }
    var best = -1e30;
    var best_r = 0u;
    var best_id = 0xffffffffu;
    var second = -1e30;
    for (var r = 0u; r < p.nrows; r++) {
        let info = rowinfo[r];
        var sc = -1.0;
        if ((fits & (1u << info.x)) != 0u) {
            var sl = 0.0;
            var sll = 0.0;
            var cov = 0.0;
            let tb = r * 256u;
            for (var k = 0u; k < 256u; k++) {
                let t = table[tb + k];
                sl += m[k] * t;
                sll += m[k] * t * t;
                cov += x[k] * t;
            }
            let vl = sll - sl * sl / cnt;
            sc = cov / sqrt(max(vx * vl, 1e-18));
        }
        if (sc > best) {
            if (info.y != best_id && best_id != 0xffffffffu) { second = max(second, best); }
            best = sc; best_r = r; best_id = info.y;
        } else if (info.y != best_id && sc > second) {
            second = sc;
        }
    }
    outp[i] = vec4<f32>(best, f32(best_r), second, cnt);
}
"#;

pub struct Windows<'a> {
    gpu: &'a Gpu,
    texels: wgpu::ComputePipeline,
    windows: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    img: Option<(wgpu::Buffer, u32, u32)>,
}

/// One search: the spots' maps and what to compare with.
pub struct Request<'r> {
    pub n: u32,
    pub side: u32,
    pub min_count: u32,
    pub s0: f32,
    pub t0: f32,
    pub min_px: f32,
    pub hs: &'r [f32],
    pub covered: &'r [u32],
    pub table: &'r [f32],
    pub rowinfo: &'r [u32],
    pub pats: &'r [f32],
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl<'a> Windows<'a> {
    pub fn new(gpu: &'a Gpu) -> Self {
        let d = &gpu.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("windows"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let entries: Vec<_> = (0..9).map(|b| storage_entry(b, !(b == 4 || b == 8))).collect();
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("windows"), entries: &entries });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("windows"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |entry| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Windows { gpu, texels: make("texels"), windows: make("windows"), layout, img: None }
    }

    /// The picture: w * h pixels of (lum, r, g, b), kept on the card.
    pub fn set_image(&mut self, w: u32, h: u32, px: &[f32]) {
        let b = self.gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("image"),
            contents: bytemuck::cast_slice(px),
            usage: wgpu::BufferUsages::STORAGE,
        });
        self.img = Some((b, w, h));
    }

    /// (best, row, second, count) per spot and window.
    pub fn run(&self, r: &Request) -> Option<Vec<[f32; 4]>> {
        let (img, w, h) = self.img.as_ref()?;
        let d = &self.gpu.device;
        let nspots = (r.hs.len() / 9) as u32;
        let total = nspots * r.side * r.side;
        if total == 0 {
            return Some(Vec::new());
        }
        let nrows = (r.rowinfo.len() / 2) as u32;
        let npat = (r.pats.len() / 4) as u32;
        let params: [u32; 12] = [
            nspots, r.n, r.side, nrows, r.min_count, npat, *w, *h,
            r.s0.to_bits(), r.t0.to_bits(), r.min_px.to_bits(), 0,
        ];
        let st = wgpu::BufferUsages::STORAGE;
        let mk = |label, bytes: &[u8]| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytes, usage: st });
        let pb = mk("params", bytemuck::cast_slice(&params));
        let cb = mk("covered", bytemuck::cast_slice(r.covered));
        let hb = mk("hs", bytemuck::cast_slice(r.hs));
        let tb = mk("table", bytemuck::cast_slice(r.table));
        let rb = mk("rows", bytemuck::cast_slice(r.rowinfo));
        let qb = mk("pats", bytemuck::cast_slice(r.pats));
        let texb = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tex"),
            size: (nspots * r.n * r.n) as u64 * 16,
            usage: st,
            mapped_at_creation: false,
        });
        let size = total as u64 * 16;
        let ob = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size,
            usage: st | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bufs = [&pb, img, &cb, &hb, &texb, &tb, &rb, &qb, &ob];
        let entries: Vec<_> = bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("windows"), layout: &self.layout, entries: &entries });
        let dims = |n: u32| {
            let g = n.div_ceil(64).max(1);
            let gx = g.min(32768);
            (gx, g.div_ceil(gx))
        };
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &bind, &[]);
            pass.set_pipeline(&self.texels);
            let (x, y) = dims(nspots * r.n * r.n);
            pass.dispatch_workgroups(x, y, 1);
            pass.set_pipeline(&self.windows);
            let (x, y) = dims(total);
            pass.dispatch_workgroups(x, y, 1);
        }
        enc.copy_buffer_to_buffer(&ob, 0, &read, 0, size);
        self.gpu.queue.submit([enc.finish()]);
        let slice = read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        d.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        rx.recv().ok()?.ok()?;
        let v: Vec<[f32; 4]> = bytemuck::cast_slice::<u8, [f32; 4]>(&slice.get_mapped_range().ok()?).to_vec();
        read.unmap();
        Some(v)
    }
}
