//! Graphics-card version of the first step of the whole-world plant search.
//!
//! The first step tries every x (mod 2^20) against every low half of the
//! pivot plant's seed and keeps the pairs whose other plants fit too. It is
//! 2^20 x (up to 2^20) cheap checks that only need 32-bit maths, which a
//! graphics card does far faster than the processor. Runs through wgpu
//! (Vulkan on Linux and Windows with AMD, Intel or Nvidia; Metal on macOS;
//! DirectX 12 on Windows). When no card can be used the caller falls back
//! to the processor.

use std::sync::OnceLock;
use wgpu::util::DeviceExt;

const SHADER: &str = r#"
struct Params {
    xr_base: u32,
    xr_count: u32,
    n_low: u32,
    pdx: u32,
    pdz: u32,
    binv: u32,
    n_rest: u32,
    cap: u32,
};

@group(0) @binding(0) var<storage, read> p: Params;
@group(0) @binding(1) var<storage, read> low: array<u32>;
@group(0) @binding(2) var<storage, read> rest: array<vec4<u32>>;   // dx, dz, mx, 0
@group(0) @binding(3) var<storage, read_write> outp: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> counter: atomic<u32>;

const A: u32 = 3129871u;
const B: u32 = 116129781u;
const M20: u32 = 1048575u;

fn nib(l: u32) -> u32 {
    let m = l * l * 42317861u + l * 11u;
    return (m >> 16u) & 15u;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = gid.x + gid.y * nw.x * 256u;
    if (i >= p.n_low) { return; }
    let xr = p.xr_base + gid.z;
    if (gid.z >= p.xr_count) { return; }
    let l0 = low[i];
    let px = (xr + p.pdx) * A;
    let z0 = ((l0 ^ px) * p.binv) & M20;
    let zr = (z0 - p.pdz) & M20;
    for (var k = 0u; k < p.n_rest; k++) {
        let o = rest[k];
        let l = ((xr + o.x) * A) ^ ((zr + o.y) * B);
        if ((o.z & (1u << nib(l))) == 0u) { return; }
    }
    let at = atomicAdd(&counter, 1u);
    if (at < p.cap) {
        outp[at] = vec2<u32>(xr, l0);
    }
}
"#;

pub struct Gpu {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    pub name: String,
}

static GPU: OnceLock<Option<Gpu>> = OnceLock::new();

/// The graphics card, or None when there is none that works (or
/// SCREENSHOTFINDER_NO_GPU is set).
pub fn get() -> Option<&'static Gpu> {
    GPU.get_or_init(|| {
        if std::env::var_os("SCREENSHOTFINDER_NO_GPU").is_some() {
            return None;
        }
        std::panic::catch_unwind(|| pollster::block_on(init())).ok().flatten()
    })
    .as_ref()
}

async fn init() -> Option<Gpu> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(desc);
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .ok()?;
    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu && std::env::var_os("SCREENSHOTFINDER_SOFTWARE_GPU").is_none() {
        // A software "card" (llvmpipe, WARP) is slower than the solver's own threads.
        return None;
    }
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("screenshotfinder"),
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .ok()?;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lift"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("lift"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    Some(Gpu { device, queue, pipeline, name: format!("{} ({:?})", info.name, info.backend) })
}

/// One plant clue for the card: offset from the origin and allowed x nibbles.
pub struct RestClue {
    pub dx: i32,
    pub dz: i32,
    pub mx: u16,
}

pub struct Stage1<'a> {
    gpu: &'a Gpu,
    low: wgpu::Buffer,
    rest: wgpu::Buffer,
    params: wgpu::Buffer,
    out: wgpu::Buffer,
    counter: wgpu::Buffer,
    read: wgpu::Buffer,
    bind: wgpu::BindGroup,
    n_low: u32,
    pdx: i32,
    pdz: i32,
    binv: u32,
    n_rest: u32,
    pub cap: u32,
}

impl Gpu {
    pub fn stage1<'a>(&'a self, good_low: &[i64], pdx: i32, pdz: i32, binv: i64, rest: &[RestClue], cap: u32) -> Stage1<'a> {
        let d = &self.device;
        let low: Vec<u32> = good_low.iter().map(|v| *v as u32).collect();
        let mut rs: Vec<u32> = rest
            .iter()
            .filter(|o| o.mx != 0xFFFF)
            .flat_map(|o| [o.dx as u32, o.dz as u32, o.mx as u32, 0])
            .collect();
        let n_rest = (rs.len() / 4) as u32;
        if rs.is_empty() {
            rs = vec![0; 4];
        }
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let low_b = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("low"),
            contents: bytemuck::cast_slice(if low.is_empty() { &[0u32][..] } else { &low[..] }),
            usage: storage,
        });
        let rest_b = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rest"),
            contents: bytemuck::cast_slice(&rs),
            usage: storage,
        });
        let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("params"), size: 32, usage: storage, mapped_at_creation: false });
        let out_size = cap as u64 * 8;
        let out = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let counter = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("counter"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read"),
            size: out_size + 8,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = self.pipeline.get_bind_group_layout(0);
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lift"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: low_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: rest_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: counter.as_entire_binding() },
            ],
        });
        Stage1 {
            gpu: self,
            low: low_b,
            rest: rest_b,
            params,
            out,
            counter,
            read,
            bind,
            n_low: low.len() as u32,
            pdx,
            pdz,
            binv: binv as u32,
            n_rest,
            cap,
        }
    }
}

impl Stage1<'_> {
    /// Pairs (xr, low seed half) for xr in xr0..xr0+count whose plants all
    /// fit. None when more than `cap` came out (the caller then uses the
    /// processor for this batch).
    pub fn run(&self, xr0: u32, count: u32) -> Option<Vec<(u32, u32)>> {
        let _ = (&self.low, &self.rest);
        let g = self.gpu;
        let params = [xr0, count, self.n_low, self.pdx as u32, self.pdz as u32, self.binv, self.n_rest, self.cap];
        g.queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        g.queue.write_buffer(&self.counter, 0, bytemuck::cast_slice(&[0u32]));
        let groups = self.n_low.div_ceil(256).max(1);
        let gx = groups.min(32768);
        let gy = groups.div_ceil(gx);
        let mut enc = g.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&g.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(gx, gy, count);
        }
        enc.copy_buffer_to_buffer(&self.counter, 0, &self.read, 0, 4);
        g.queue.submit([enc.finish()]);
        let n = self.read_back(4)?[0];
        if n > self.cap {
            return None;
        }
        if n == 0 {
            return Some(Vec::new());
        }
        let mut enc = g.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.out, 0, &self.read, 0, n as u64 * 8);
        g.queue.submit([enc.finish()]);
        let v = self.read_back(n as u64 * 8)?;
        Some(v.chunks_exact(2).map(|c| (c[0], c[1])).collect())
    }

    fn read_back(&self, bytes: u64) -> Option<Vec<u32>> {
        let g = self.gpu;
        let slice = self.read.slice(0..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        g.device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        rx.recv().ok()?.ok()?;
        let v = bytemuck::cast_slice::<u8, u32>(&slice.get_mapped_range().ok()?).to_vec();
        self.read.unmap();
        Some(v)
    }
}
