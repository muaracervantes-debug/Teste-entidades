use std::{error::Error, sync::mpsc, time::Duration};
use wgpu::util::DeviceExt;

const N: usize = 100_000;
const D: f32 = 0.009;
const SCALE: f32 = 1_000_000.0;
const EPSILON: f32 = 0.002;
const WG: u32 = 256;
const STAGES: [&str; 15] = [
    "dx",
    "dy",
    "dx_squared",
    "dy_squared",
    "distance_squared",
    "distance",
    "normal_x",
    "normal_y",
    "penetration",
    "normal_x_times_penetration",
    "normal_y_times_penetration",
    "correction_x",
    "correction_y",
    "scaled_x",
    "scaled_y",
];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct V2 {
    xy: [f32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Pair {
    ij: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Probe {
    bits: [u32; 16],
}

fn quant(v: f32) -> i64 {
    let x = (v * SCALE).abs();
    let lower = x.floor();
    let fraction = x - lower;
    let rounded = if (fraction - 0.5).abs() <= EPSILON {
        lower
    } else {
        (x + 0.5).floor()
    };
    let value = rounded as i64;
    if v.is_sign_negative() { -value } else { value }
}

fn main() {
    if let Err(error) = pollster::block_on(run()) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn Error>> {
    let initial: Vec<[f32; 2]> = (0..N)
        .map(|i| {
            let i = i as u32;
            [
                ((i.wrapping_mul(37) % 10_007) as f32 / 10_007.0) * 1.9 - 0.95,
                ((i.wrapping_mul(91).wrapping_add(17) % 8_191) as f32 / 8_191.0) * 1.9 - 0.95,
            ]
        })
        .collect();

    // Reproduce the audit's initial spatial-neighbor CSR, then freeze the
    // CPU snapshot immediately before the first reported divergence (iteration 4).
    let mut cells = std::collections::HashMap::<(i32, i32), Vec<u32>>::new();
    for (i, p) in initial.iter().enumerate() {
        cells
            .entry(((p[0] / D).floor() as i32, (p[1] / D).floor() as i32))
            .or_default()
            .push(i as u32);
    }
    let mut adjacency = vec![Vec::<u32>::new(); N];
    for (i, p) in initial.iter().enumerate() {
        let cx = (p[0] / D).floor() as i32;
        let cy = (p[1] / D).floor() as i32;
        for oy in -1..=1 {
            for ox in -1..=1 {
                if let Some(items) = cells.get(&(cx + ox, cy + oy)) {
                    for &j in items {
                        if j as usize <= i {
                            continue;
                        }
                        let dx = p[0] - initial[j as usize][0];
                        let dy = p[1] - initial[j as usize][1];
                        if dx * dx + dy * dy < D * D {
                            adjacency[i].push(j);
                            adjacency[j as usize].push(i as u32);
                        }
                    }
                }
            }
        }
    }

    let mut positions = initial;
    for _ in 0..3 {
        let mut next = vec![[0i64; 2]; N];
        for i in 0..N {
            for &j in &adjacency[i] {
                let dx = positions[i][0] - positions[j as usize][0];
                let dy = positions[i][1] - positions[j as usize][1];
                let ds = dx * dx + dy * dy;
                if ds >= D * D {
                    continue;
                }
                let distance = ds.sqrt();
                let normal = if ds > 1e-12 {
                    [dx / distance, dy / distance]
                } else if ((i as u32 + j) & 1) == 0 {
                    [if (i as u32) < j { 1.0 } else { -1.0 }, 0.0]
                } else {
                    [0.0, if (i as u32) < j { 1.0 } else { -1.0 }]
                };
                let penetration = D - distance;
                next[i][0] += quant(normal[0] * penetration * 0.5 * 0.8);
                next[i][1] += quant(normal[1] * penetration * 0.5 * 0.8);
            }
        }
        for i in 0..N {
            positions[i][0] += next[i][0] as f32 * 0.000001;
            positions[i][1] += next[i][1] as f32 * 0.000001;
        }
    }

    let mut pairs = Vec::new();
    for (i, list) in adjacency.iter().enumerate() {
        for &j in list {
            pairs.push(Pair { ij: [i as u32, j] });
        }
    }
    let cpu_values: Vec<[f32; 15]> = pairs
        .iter()
        .map(|pair| {
            let i = pair.ij[0] as usize;
            let j = pair.ij[1] as usize;
            let dx = positions[i][0] - positions[j][0];
            let dy = positions[i][1] - positions[j][1];
            let dx2 = dx * dx;
            let dy2 = dy * dy;
            let ds = dx2 + dy2;
            let distance = ds.sqrt();
            let normal = if ds > 1e-12 {
                [dx / distance, dy / distance]
            } else if ((i as u32 + j as u32) & 1) == 0 {
                [if i < j { 1.0 } else { -1.0 }, 0.0]
            } else {
                [0.0, if i < j { 1.0 } else { -1.0 }]
            };
            let penetration = D - distance;
            let nx_pen = normal[0] * penetration;
            let ny_pen = normal[1] * penetration;
            let cx = nx_pen * 0.5 * 0.8;
            let cy = ny_pen * 0.5 * 0.8;
            [
                dx,
                dy,
                dx2,
                dy2,
                ds,
                distance,
                normal[0],
                normal[1],
                penetration,
                nx_pen,
                ny_pen,
                cx,
                cy,
                cx * SCALE,
                cy * SCALE,
            ]
        })
        .collect();

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await?;
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu-math-probe"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })
        .await?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("operation-by-operation-math-probe"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            struct Pair { ij: vec2<u32> };
            struct Probe { bits: array<u32, 16> };
            @group(0) @binding(0) var<storage, read> positions: array<vec2<f32>>;
            @group(0) @binding(1) var<storage, read> pairs: array<Pair>;
            @group(0) @binding(2) var<storage, read_write> output: array<Probe>;
            const D: f32 = 0.009;
            @compute @workgroup_size(256)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                let c = gid.x;
                if (c >= arrayLength(&pairs)) { return; }
                let i = pairs[c].ij.x;
                let j = pairs[c].ij.y;
                let d = positions[i] - positions[j];
                let dx2 = d.x * d.x;
                let dy2 = d.y * d.y;
                let ds = dx2 + dy2;
                let distance = sqrt(ds);
                var n = vec2<f32>(0.0);
                if (ds > 1e-12) {
                    n = vec2<f32>(d.x / distance, d.y / distance);
                } else {
                    let axis = ((i + j) & 1u) == 0u;
                    let direction = select(-1.0, 1.0, i < j);
                    if (axis) { n = vec2<f32>(direction, 0.0); }
                    else { n = vec2<f32>(0.0, direction); }
                }
                let penetration = D - distance;
                let nx_pen = n.x * penetration;
                let ny_pen = n.y * penetration;
                let cx = nx_pen * 0.5 * 0.8;
                let cy = ny_pen * 0.5 * 0.8;
                var v: array<f32, 16>;
                v[0] = d.x; v[1] = d.y; v[2] = dx2; v[3] = dy2;
                v[4] = ds; v[5] = distance; v[6] = n.x; v[7] = n.y;
                v[8] = penetration; v[9] = nx_pen; v[10] = ny_pen;
                v[11] = cx; v[12] = cy; v[13] = cx * 1000000.0; v[14] = cy * 1000000.0;
                for (var k = 0u; k < 15u; k = k + 1u) {
                    output[c].bits[k] = bitcast<u32>(v[k]);
                }
            }
            "#
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("math-probe-pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let pos_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("frozen-cpu-position-snapshot"),
        contents: bytemuck::cast_slice(
            &positions.iter().map(|p| V2 { xy: *p }).collect::<Vec<_>>(),
        ),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let pair_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("csr-contact-pairs"),
        contents: bytemuck::cast_slice(&pairs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output_size = (pairs.len().max(1) * std::mem::size_of::<Probe>()) as u64;
    let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu-intermediate-bit-patterns"),
        size: output_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("math-probe-readback"),
        size: output_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("math-probe-bind-group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: pos_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: pair_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output_buffer.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("math-probe-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("math-probe-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((pairs.len() as u32).div_ceil(WG), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback, 0, output_size);
    let submission = queue.submit([encoder.finish()]);
    let slice = readback.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    device.poll(wgpu::PollType::Wait {
        submission_index: submission,
        timeout: Some(Duration::from_secs(120)),
    })?;
    rx.recv_timeout(Duration::from_secs(120))??;
    let bytes = slice.get_mapped_range()?;

    let mut mismatch_counts = [0usize; 15];
    let mut first_mismatch: [Option<(usize, u32, u32)>; 15] = [None; 15];
    for (contact, values) in cpu_values.iter().enumerate() {
        let base = contact * 64;
        for stage in 0..15 {
            let gpu_bits =
                u32::from_le_bytes(bytes[base + stage * 4..base + stage * 4 + 4].try_into()?);
            let cpu_bits = values[stage].to_bits();
            if gpu_bits != cpu_bits {
                mismatch_counts[stage] += 1;
                if first_mismatch[stage].is_none() {
                    first_mismatch[stage] = Some((contact, cpu_bits, gpu_bits));
                }
            }
        }
    }
    println!(
        "Snapshot: CPU apos 3 iteracoes; contatos direcionados: {}",
        pairs.len()
    );
    for stage in 0..15 {
        match first_mismatch[stage] {
            Some((contact, cpu, gpu)) => println!(
                "{}: divergencias={} primeiro_contato={} CPU=0x{:08x} GPU=0x{:08x}",
                STAGES[stage], mismatch_counts[stage], contact, cpu, gpu
            ),
            None => println!("{}: divergencias=0", STAGES[stage]),
        }
    }
    drop(bytes);
    readback.unmap();
    Ok(())
}
