use serde::Serialize;
use std::{collections::HashMap, error::Error, fs, sync::mpsc, time::Duration};
use wgpu::util::DeviceExt;

const N: usize = 100_000;
const DIAMETER: f32 = 0.009;
const SCALE: f32 = 1_000_000.0;
const INV_SCALE: f32 = 0.000001;
const QUANTIZATION_TIE_EPSILON: f32 = 0.002;

fn quantize_fixed_with_epsilon(value: f32, epsilon: f32) -> i64 {
    let scaled = (value * SCALE).abs();
    let lower = scaled.floor();
    let fraction = scaled - lower;
    let rounded = if (fraction - 0.5).abs() <= epsilon {
        lower
    } else {
        (scaled + 0.5).floor()
    };
    let magnitude = rounded as i64;
    if value.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    }
}

fn quantize_fixed(value: f32) -> i64 {
    quantize_fixed_with_epsilon(value, QUANTIZATION_TIE_EPSILON)
}
const ITERATIONS: usize = 8;
const WG: u32 = 256;
const CONTACT_DEBUG_STRIDE: u64 = 48;
const QUANTIZATION_EPSILON_SWEEP: [f32; 13] = [
    0.0,
    0.0005,
    0.001,
    0.0015,
    0.001953125,
    0.002,
    0.0021,
    0.002197265625,
    0.00225,
    0.0025,
    0.003,
    0.005,
    0.01,
];

fn ordered_float_bits(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

fn ulp_distance(a: f32, b: f32) -> u32 {
    ordered_float_bits(a).abs_diff(ordered_float_bits(b))
}

#[derive(Serialize)]
struct MathProbeSnapshot {
    iteration: usize,
    positions: Vec<[f32; 2]>,
    offsets: Vec<u32>,
    neighbors: Vec<u32>,
}

#[derive(Serialize)]
struct Report {
    experiment: &'static str,
    population: usize,
    contacts: usize,
    csr_neighbors: usize,
    csr_max_degree: usize,
    csr_invalid_indices: usize,
    csr_non_monotonic_offsets: usize,
    cpu_i32_overflow_entities: Vec<usize>,
    iterations: Vec<Iteration>,
    diagnostic_iteration: usize,
    diagnostic_contact_mismatches: usize,
    first_divergent_contacts: Vec<ContactDiagnostic>,
}
#[derive(Serialize)]
struct PositionDiagnostic {
    agent: usize,
    cpu_position: [f32; 2],
    gpu_position: [f32; 2],
    cpu_bits: [u32; 2],
    gpu_bits: [u32; 2],
    ulp_distance: [u32; 2],
}
#[derive(Serialize)]
struct ContactDiagnostic {
    agent: usize,
    csr_index: usize,
    neighbor: u32,
    mismatch: bool,
    cpu_overlap: bool,
    gpu_overlap: bool,
    cpu_distance_squared: f32,
    gpu_distance_squared: f32,
    cpu_normal: [f32; 2],
    gpu_normal: [f32; 2],
    cpu_correction: [f32; 2],
    gpu_correction: [f32; 2],
    cpu_scaled: [f32; 2],
    gpu_scaled: [f32; 2],
    cpu_scaled_bits: [u32; 2],
    gpu_scaled_bits: [u32; 2],
    cpu_fraction: [f32; 2],
    gpu_fraction: [f32; 2],
    cpu_tie_distance: [f32; 2],
    gpu_tie_distance: [f32; 2],
    cpu_treated_as_tie: [bool; 2],
    gpu_treated_as_tie: [bool; 2],
    cpu_rounded_magnitude: [f32; 2],
    gpu_rounded_magnitude: [f32; 2],
    cpu_quantized: [i32; 2],
    gpu_quantized: [i32; 2],
}
#[derive(Serialize)]
struct QuantizationSweep {
    epsilon: f32,
    active_contact_mismatches: usize,
    contact_quantization_mismatches: usize,
    tie_classification_mismatches: usize,
    correction_mismatch_entities: usize,
    correction_component_mismatches: usize,
}
#[derive(Serialize)]
struct Iteration {
    iteration: usize,
    neighbor_count_mismatches: usize,
    active_count_mismatches: usize,
    neighbor_checksum_mismatches: usize,
    correction_mismatches: usize,
    first_mismatch: Option<usize>,
    position_bit_mismatch_entities: usize,
    position_component_mismatches: usize,
    first_position_mismatch: Option<PositionDiagnostic>,
    max_position_abs_error: f32,
    max_position_ulp_distance: u32,
    max_abs_cpu_accumulator: i64,
    max_abs_gpu_accumulator: i64,
    quantization_sweep: Vec<QuantizationSweep>,
    identical_input_quantization_mismatches: usize,
    identical_input_accumulator_mismatches: usize,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct V2 {
    xy: [f32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Stat {
    v: [u32; 4],
}

fn main() {
    if let Err(e) = pollster::block_on(run()) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
async fn run() -> Result<(), Box<dyn Error>> {
    let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
    let positions: Vec<[f32; 2]> = (0..N)
        .map(|i| {
            let i = i as u32;
            [
                ((i.wrapping_mul(37) % 10_007) as f32 / 10_007.0) * 1.9 - 0.95,
                ((i.wrapping_mul(91).wrapping_add(17) % 8_191) as f32 / 8_191.0) * 1.9 - 0.95,
            ]
        })
        .collect();
    for (i, p) in positions.iter().enumerate() {
        cells
            .entry((
                (p[0] / DIAMETER).floor() as i32,
                (p[1] / DIAMETER).floor() as i32,
            ))
            .or_default()
            .push(i as u32);
    }
    let mut contacts = Vec::new();
    for (i, p) in positions.iter().enumerate() {
        let (cx, cy) = (
            (p[0] / DIAMETER).floor() as i32,
            (p[1] / DIAMETER).floor() as i32,
        );
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(v) = cells.get(&(cx + dx, cy + dy)) {
                    for &j in v {
                        if j as usize <= i {
                            continue;
                        }
                        let q = positions[j as usize];
                        let x = p[0] - q[0];
                        let y = p[1] - q[1];
                        if x * x + y * y < DIAMETER * DIAMETER {
                            contacts.push((i as u32, j));
                        }
                    }
                }
            }
        }
    }
    let mut adj = vec![Vec::<u32>::new(); N];
    for &(a, b) in &contacts {
        adj[a as usize].push(b);
        adj[b as usize].push(a);
    }
    let mut offsets = Vec::with_capacity(N + 1);
    let mut neighbors = Vec::with_capacity(contacts.len() * 2);
    offsets.push(0);
    let mut max_degree = 0;
    for v in adj {
        max_degree = max_degree.max(v.len());
        neighbors.extend(v);
        offsets.push(neighbors.len() as u32);
    }
    let invalid = neighbors.iter().filter(|&&i| i as usize >= N).count();
    let nonmono = offsets.windows(2).filter(|w| w[0] > w[1]).count();
    let mut cpu_overflow = Vec::new();
    // Bound the fixed-point accumulator on every CPU Jacobi iteration.
    let mut cpu_pos = positions.clone();
    for _ in 0..ITERATIONS {
        let mut next = vec![[0i64; 2]; N];
        for i in 0..N {
            for &j in &neighbors[offsets[i] as usize..offsets[i + 1] as usize] {
                let d = [
                    cpu_pos[i][0] - cpu_pos[j as usize][0],
                    cpu_pos[i][1] - cpu_pos[j as usize][1],
                ];
                let ds = d[0] * d[0] + d[1] * d[1];
                if ds >= DIAMETER * DIAMETER {
                    continue;
                }
                let dist = ds.sqrt();
                let normal = if ds > 1e-12 {
                    [d[0] / dist, d[1] / dist]
                } else if (i as u32 + j) % 2 == 0 {
                    [if (i as u32) < j { 1.0 } else { -1.0 }, 0.0]
                } else {
                    [0.0, if (i as u32) < j { 1.0 } else { -1.0 }]
                };
                let pen = DIAMETER - dist;
                for k in 0..2 {
                    next[i][k] += quantize_fixed(normal[k] * pen * 0.5 * 0.8);
                }
            }
            if next[i]
                .iter()
                .any(|v| *v > i32::MAX as i64 || *v < i32::MIN as i64)
            {
                cpu_overflow.push(i);
            }
        }
        for i in 0..N {
            for k in 0..2 {
                cpu_pos[i][k] += next[i][k] as f32 * INV_SCALE;
            }
        }
    }
    if offsets.last().copied() != Some(neighbors.len() as u32) {
        return Err("CSR final offset nao corresponde ao tamanho de neighbors".into());
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await?;
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("csr-audit"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })
        .await?;
    let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader=device.create_shader_module(wgpu::ShaderModuleDescriptor {label:Some("csr-audit-shader"),source:wgpu::ShaderSource::Wgsl(r#"
        @group(0) @binding(0) var<storage,read_write> pos:array<vec2<f32>>;
        @group(0) @binding(1) var<storage,read> offs:array<u32>;
        @group(0) @binding(2) var<storage,read> nbrs:array<u32>;
        @group(0) @binding(3) var<storage,read_write> corr:array<vec2<i32>>;
        @group(0) @binding(4) var<storage,read_write> stats:array<vec4<u32>>;
        struct ContactDebug { distance_squared:f32, is_active:u32, normal:vec2<f32>, correction:vec2<f32>, quantized:vec2<i32>, scaled:vec2<f32>, rounded_magnitude:vec2<f32> };
        @group(0) @binding(5) var<storage,read_write> contact_debug:array<ContactDebug>;
        const D:f32=0.009; const S:f32=1000000.0; const INV_S:f32=0.000001;
        fn quant(v:f32)->i32 {let x=v*S;let magnitude=abs(x);let lower=floor(magnitude);let fraction=magnitude-lower;let m=select(floor(magnitude+0.5),lower,abs(fraction-0.5)<=0.002);if(x<0.0){return -i32(m);}return i32(m);}
        @compute @workgroup_size(256) fn audit_csr_step(@builtin(global_invocation_id) gid:vec3<u32>) {            let i=gid.x;if(i>=arrayLength(&pos)){return;}
            let a=offs[i];let b=offs[i+1u];var total=vec2<i32>(0);var active_count=0u;var hash=2166136261u;
            for(var c=a;c<b;c=c+1u){
                let j=nbrs[c];hash=(hash^j)*16777619u;
                let d=pos[i]-pos[j];let ds=d.x*d.x+d.y*d.y;var n=vec2<f32>(0.0);var correction=vec2<f32>(0.0);var q=vec2<i32>(0);var scaled=vec2<f32>(0.0);var rounded_magnitude=vec2<f32>(0.0);
                if(ds<D*D){active_count=active_count+1u;
                    let distance=sqrt(ds);
                    if(ds>1e-12){n=vec2<f32>(d.x/distance,d.y/distance);}else{
                        let axis=((i+j)&1u)==0u;let direction=select(-1.0,1.0,i<j);
                        if(axis){n=vec2<f32>(direction,0.0);}else{n=vec2<f32>(0.0,direction);}
                    }
                    let penetration=D-distance;correction=vec2<f32>(n.x*penetration*0.5*0.8,n.y*penetration*0.5*0.8);scaled=correction*S;q=vec2<i32>(quant(correction.x),quant(correction.y));rounded_magnitude=vec2<f32>(abs(q));total=total+q;
                }
                contact_debug[c]=ContactDebug(ds,select(0u,1u,ds<D*D),n,correction,q,scaled,rounded_magnitude);
            }
            corr[i]=total;stats[i]=vec4<u32>(b-a,active_count,hash,bitcast<u32>(total.x));
        }
        @group(0) @binding(7) var<storage,read> probe_input:array<vec2<f32>>;
        @group(0) @binding(8) var<storage,read_write> probe_quantized:array<vec2<i32>>;
        @group(0) @binding(9) var<storage,read_write> probe_accumulated:array<vec2<i32>>;
        @compute @workgroup_size(256) fn probe_quantize(@builtin(global_invocation_id) gid:vec3<u32>){
            let c=gid.x;if(c>=arrayLength(&probe_input)){return;}
            let v=probe_input[c];probe_quantized[c]=vec2<i32>(quant(v.x),quant(v.y));
        }
        @compute @workgroup_size(256) fn probe_accumulate(@builtin(global_invocation_id) gid:vec3<u32>){
            let i=gid.x;if(i>=arrayLength(&offs)-1u){return;}
            var total=vec2<i32>(0);for(var c=offs[i];c<offs[i+1u];c=c+1u){total=total+probe_quantized[c];}
            probe_accumulated[i]=total;
        }
        @group(0) @binding(6) var<storage,read_write> rounded_corr:array<vec2<f32>>;
        @compute @workgroup_size(256) fn convert(@builtin(global_invocation_id) gid:vec3<u32>){
            let i=gid.x;if(i>=arrayLength(&rounded_corr)){return;}
            rounded_corr[i]=vec2<f32>(corr[i])*INV_S;
        }
        @compute @workgroup_size(256) fn apply(@builtin(global_invocation_id) gid:vec3<u32>){
            let i=gid.x;if(i>=arrayLength(&pos)){return;}
            pos[i]=pos[i]+rounded_corr[i];
        }
    "#.into())});
    let compilation_info = shader.get_compilation_info().await;
    for message in &compilation_info.messages {
        eprintln!(
            "WGSL {:?}: {} (local: {:?})",
            message.message_type, message.message, message.location
        );
    }
    if let Some(error) = error_scope.pop().await {
        return Err(format!("Falha de validação do shader WGSL: {error}").into());
    }
    let step = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("csr-step"),
        layout: None,
        module: &shader,
        entry_point: Some("audit_csr_step"),
        compilation_options: Default::default(),
        cache: None,
    });
    let convert = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("csr-convert-corrections"),
        layout: None,
        module: &shader,
        entry_point: Some("convert"),
        compilation_options: Default::default(),
        cache: None,
    });
    let apply = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("csr-apply"),
        layout: None,
        module: &shader,
        entry_point: Some("apply"),
        compilation_options: Default::default(),
        cache: None,
    });
    let probe_input_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("identical-input-probe"),
        size: neighbors.len().max(1) as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let probe_quantized_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("identical-input-quantized"),
        size: neighbors.len().max(1) as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let probe_accumulated_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("identical-input-accumulated"),
        size: N as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let probe_quantize = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("probe-identical-input-quantize"),
        layout: None,
        module: &shader,
        entry_point: Some("probe_quantize"),
        compilation_options: Default::default(),
        cache: None,
    });
    let probe_accumulate = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("probe-identical-input-accumulate"),
        layout: None,
        module: &shader,
        entry_point: Some("probe_accumulate"),
        compilation_options: Default::default(),
        cache: None,
    });
    let probe_quantize_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("probe-quantize-bg"),
        layout: &probe_quantize.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 7,
                resource: probe_input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: probe_quantized_buffer.as_entire_binding(),
            },
        ],
    });
    let posbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("positions"),
        contents: bytemuck::cast_slice(
            &positions.iter().map(|p| V2 { xy: *p }).collect::<Vec<_>>(),
        ),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let offbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("offsets"),
        contents: bytemuck::cast_slice(&offsets),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let probe_accumulate_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("probe-accumulate-bg"),
        layout: &probe_accumulate.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 1,
                resource: offbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: probe_quantized_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: probe_accumulated_buffer.as_entire_binding(),
            },
        ],
    });
    let nbrbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("neighbors"),
        contents: bytemuck::cast_slice(&neighbors),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let corrbuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("corrections"),
        size: N as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let roundedbuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rounded-corrections"),
        size: N as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let statbuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stats"),
        size: N as u64 * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let contact_debug_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("all-contact-intermediate-debug"),
        size: neighbors.len().max(1) as u64 * CONTACT_DEBUG_STRIDE,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: N as u64 * 32
            + neighbors.len().max(1) as u64 * (CONTACT_DEBUG_STRIDE + 8)
            + N as u64 * 8,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("audit-bg"),
        layout: &step.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: posbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: offbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nbrbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: corrbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: statbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: contact_debug_buffer.as_entire_binding(),
            },
        ],
    });
    let convert_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("audit-convert-bg"),
        layout: &convert.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 3,
                resource: corrbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: roundedbuf.as_entire_binding(),
            },
        ],
    });
    let apply_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("audit-apply-bg"),
        layout: &apply.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: posbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: roundedbuf.as_entire_binding(),
            },
        ],
    });
    let mut iterations = Vec::new();
    let mut first_divergent_contacts = Vec::new();
    let diagnostic_iteration = 4usize;
    let diagnostic_agent = 26_488usize;
    let mut diagnostic_contact_mismatches = 0usize;
    let mut cpu_pos = positions.clone();
    for it in 0..ITERATIONS {
        // Exporta o estado da CPU antes de cada iteracao para permitir
        // comparar as politicas de quantizacao em varios pontos da simulacao.
        let snapshot = MathProbeSnapshot {
            iteration: it + 1,
            positions: cpu_pos.clone(),
            offsets: offsets.clone(),
            neighbors: neighbors.clone(),
        };
        let snapshot_path = if it + 1 == 4 {
            "gpu-overlap-csr-snapshot.json".to_string()
        } else {
            format!("gpu-overlap-csr-snapshot-iteration-{}.json", it + 1)
        };
        let file = fs::File::create(&snapshot_path)?;
        serde_json::to_writer(std::io::BufWriter::new(file), &snapshot)?;
        println!("Snapshot matematico salvo: {snapshot_path}");
        let mut cpu_corr = vec![[0i64; 2]; N];
        let mut cpu_active = vec![0u32; N];
        for i in 0..N {
            for &j in &neighbors[offsets[i] as usize..offsets[i + 1] as usize] {
                let d = [
                    cpu_pos[i][0] - cpu_pos[j as usize][0],
                    cpu_pos[i][1] - cpu_pos[j as usize][1],
                ];
                let ds = d[0] * d[0] + d[1] * d[1];
                if ds >= DIAMETER * DIAMETER {
                    continue;
                }
                cpu_active[i] += 1;
                let dist = ds.sqrt();
                let n = if ds > 1e-12 {
                    [d[0] / dist, d[1] / dist]
                } else if (i as u32 + j) % 2 == 0 {
                    [if (i as u32) < j { 1.0 } else { -1.0 }, 0.0]
                } else {
                    [0.0, if (i as u32) < j { 1.0 } else { -1.0 }]
                };
                for k in 0..2 {
                    cpu_corr[i][k] += quantize_fixed(n[k] * (DIAMETER - dist) * 0.5 * 0.8);
                }
            }
        }
        let probe_values: Vec<[f32; 2]> = (0..neighbors.len())
            .map(|c| {
                let agent = offsets
                    .partition_point(|&v| (v as usize) <= c)
                    .saturating_sub(1)
                    .min(N - 1);
                let neighbor = neighbors[c] as usize;
                let dx = cpu_pos[agent][0] - cpu_pos[neighbor][0];
                let dy = cpu_pos[agent][1] - cpu_pos[neighbor][1];
                let ds = dx * dx + dy * dy;
                if ds < DIAMETER * DIAMETER {
                    let distance = ds.sqrt();
                    let normal = if ds > 1e-12 {
                        [dx / distance, dy / distance]
                    } else if ((agent as u32) + neighbor as u32) % 2 == 0 {
                        [if agent < neighbor { 1.0 } else { -1.0 }, 0.0]
                    } else {
                        [0.0, if agent < neighbor { 1.0 } else { -1.0 }]
                    };
                    [
                        normal[0] * (DIAMETER - distance) * 0.5 * 0.8,
                        normal[1] * (DIAMETER - distance) * 0.5 * 0.8,
                    ]
                } else {
                    [0.0, 0.0]
                }
            })
            .collect();
        queue.write_buffer(&probe_input_buffer, 0, bytemuck::cast_slice(&probe_values));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("audit-encoder"),
        });
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("audit-csr-step"),
                timestamp_writes: None,
            });
            p.set_pipeline(&step);
            p.set_bind_group(0, &bg, &[]);
            p.dispatch_workgroups((N as u32).div_ceil(WG), 1, 1);
        }
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("probe-quantize"),
                timestamp_writes: None,
            });
            p.set_pipeline(&probe_quantize);
            p.set_bind_group(0, &probe_quantize_bg, &[]);
            p.dispatch_workgroups((neighbors.len() as u32).div_ceil(WG), 1, 1);
        }
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("probe-accumulate"),
                timestamp_writes: None,
            });
            p.set_pipeline(&probe_accumulate);
            p.set_bind_group(0, &probe_accumulate_bg, &[]);
            p.dispatch_workgroups((N as u32).div_ceil(WG), 1, 1);
        }
        enc.copy_buffer_to_buffer(
            &probe_quantized_buffer,
            0,
            &rb,
            N as u64 * 32 + neighbors.len() as u64 * CONTACT_DEBUG_STRIDE,
            neighbors.len() as u64 * 8,
        );
        enc.copy_buffer_to_buffer(
            &probe_accumulated_buffer,
            0,
            &rb,
            N as u64 * 32 + neighbors.len() as u64 * (CONTACT_DEBUG_STRIDE + 8),
            N as u64 * 8,
        );
        enc.copy_buffer_to_buffer(&corrbuf, 0, &rb, 0, N as u64 * 8);
        enc.copy_buffer_to_buffer(&statbuf, 0, &rb, N as u64 * 8, N as u64 * 16);
        {
            enc.copy_buffer_to_buffer(
                &contact_debug_buffer,
                0,
                &rb,
                N as u64 * 32,
                neighbors.len().max(1) as u64 * CONTACT_DEBUG_STRIDE,
            );
        }
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("convert-corrections"),
                timestamp_writes: None,
            });
            p.set_pipeline(&convert);
            p.set_bind_group(0, &convert_bg, &[]);
            p.dispatch_workgroups((N as u32).div_ceil(WG), 1, 1);
        }
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("apply"),
                timestamp_writes: None,
            });
            p.set_pipeline(&apply);
            p.set_bind_group(0, &apply_bg, &[]);
            p.dispatch_workgroups((N as u32).div_ceil(WG), 1, 1);
        }
        enc.copy_buffer_to_buffer(&posbuf, 0, &rb, N as u64 * 24, N as u64 * 8);
        let sub = queue.submit([enc.finish()]);
        let slice = rb.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::Wait {
            submission_index: sub,
            timeout: Some(Duration::from_secs(120)),
        })?;
        rx.recv_timeout(Duration::from_secs(120))??;
        let bytes = slice.get_mapped_range()?;
        let mut nm = 0;
        let mut am = 0;
        let mut hm = 0;
        let mut cm = 0;
        let mut first = None;
        let mut identical_input_quantization_mismatches = 0usize;
        let mut identical_input_accumulator_mismatches = 0usize;
        let probe_quant_offset = N * 32 + neighbors.len() * CONTACT_DEBUG_STRIDE as usize;
        let probe_accum_offset = probe_quant_offset + neighbors.len() * 8;
        for c in 0..neighbors.len() {
            let qx = i32::from_le_bytes(
                bytes[probe_quant_offset + c * 8..probe_quant_offset + c * 8 + 4].try_into()?,
            );
            let qy = i32::from_le_bytes(
                bytes[probe_quant_offset + c * 8 + 4..probe_quant_offset + c * 8 + 8].try_into()?,
            );
            if qx as i64 != quantize_fixed(probe_values[c][0])
                || qy as i64 != quantize_fixed(probe_values[c][1])
            {
                identical_input_quantization_mismatches += 1;
            }
        }
        for i in 0..N {
            let x = i32::from_le_bytes(
                bytes[probe_accum_offset + i * 8..probe_accum_offset + i * 8 + 4].try_into()?,
            );
            let y = i32::from_le_bytes(
                bytes[probe_accum_offset + i * 8 + 4..probe_accum_offset + i * 8 + 8].try_into()?,
            );
            let expected_x: i64 = (offsets[i] as usize..offsets[i + 1] as usize)
                .map(|c| quantize_fixed(probe_values[c][0]))
                .sum();
            let expected_y: i64 = (offsets[i] as usize..offsets[i + 1] as usize)
                .map(|c| quantize_fixed(probe_values[c][1]))
                .sum();
            if x as i64 != expected_x || y as i64 != expected_y {
                identical_input_accumulator_mismatches += 1;
            }
        }
        let mut maxcpu = 0i64;
        let mut maxgpu = 0i64;
        let mut position_bit_mismatch_entities = 0usize;
        let mut position_component_mismatches = 0usize;
        let mut first_position_mismatch = None;
        let mut max_position_abs_error = 0.0f32;
        let mut max_position_ulp_distance = 0u32;
        if it == diagnostic_iteration - 1 {
            let mut mismatch_count = 0usize;
            for agent in 0..N {
                for csr_index in offsets[agent] as usize..offsets[agent + 1] as usize {
                    let neighbor = neighbors[csr_index];
                    let d = [
                        cpu_pos[agent][0] - cpu_pos[neighbor as usize][0],
                        cpu_pos[agent][1] - cpu_pos[neighbor as usize][1],
                    ];
                    let ds = d[0] * d[0] + d[1] * d[1];
                    let mut normal = [0.0f32; 2];
                    let mut correction = [0.0f32; 2];
                    let mut scaled = [0.0f32; 2];
                    let mut quantized = [0i32; 2];
                    if ds < DIAMETER * DIAMETER {
                        let dist = ds.sqrt();
                        normal = if ds > 1e-12 {
                            [d[0] / dist, d[1] / dist]
                        } else if (agent as u32 + neighbor) % 2 == 0 {
                            [if (agent as u32) < neighbor { 1.0 } else { -1.0 }, 0.0]
                        } else {
                            [0.0, if (agent as u32) < neighbor { 1.0 } else { -1.0 }]
                        };
                        correction = [
                            normal[0] * (DIAMETER - dist) * 0.5 * 0.8,
                            normal[1] * (DIAMETER - dist) * 0.5 * 0.8,
                        ];
                        scaled = [correction[0] * SCALE, correction[1] * SCALE];
                        quantized = [
                            quantize_fixed(correction[0]) as i32,
                            quantize_fixed(correction[1]) as i32,
                        ];
                    }
                    let base = N * 32 + csr_index * CONTACT_DEBUG_STRIDE as usize;
                    let gpu_ds = f32::from_le_bytes(bytes[base..base + 4].try_into()?);
                    let gpu_active = u32::from_le_bytes(bytes[base + 4..base + 8].try_into()?) != 0;
                    let gpu_normal = [
                        f32::from_le_bytes(bytes[base + 8..base + 12].try_into()?),
                        f32::from_le_bytes(bytes[base + 12..base + 16].try_into()?),
                    ];
                    let gpu_correction = [
                        f32::from_le_bytes(bytes[base + 16..base + 20].try_into()?),
                        f32::from_le_bytes(bytes[base + 20..base + 24].try_into()?),
                    ];
                    let gpu_quantized = [
                        i32::from_le_bytes(bytes[base + 24..base + 28].try_into()?),
                        i32::from_le_bytes(bytes[base + 28..base + 32].try_into()?),
                    ];
                    let gpu_scaled = [
                        f32::from_le_bytes(bytes[base + 32..base + 36].try_into()?),
                        f32::from_le_bytes(bytes[base + 36..base + 40].try_into()?),
                    ];
                    let gpu_rounded_magnitude = [
                        f32::from_le_bytes(bytes[base + 40..base + 44].try_into()?),
                        f32::from_le_bytes(bytes[base + 44..base + 48].try_into()?),
                    ];
                    let mismatch = (ds < DIAMETER * DIAMETER) != gpu_active
                        || ds.to_bits() != gpu_ds.to_bits()
                        || normal[0].to_bits() != gpu_normal[0].to_bits()
                        || normal[1].to_bits() != gpu_normal[1].to_bits()
                        || correction[0].to_bits() != gpu_correction[0].to_bits()
                        || correction[1].to_bits() != gpu_correction[1].to_bits()
                        || scaled[0].to_bits() != gpu_scaled[0].to_bits()
                        || scaled[1].to_bits() != gpu_scaled[1].to_bits()
                        || quantized != gpu_quantized;
                    if mismatch {
                        mismatch_count += 1;
                        if agent == diagnostic_agent && first_divergent_contacts.len() < 128 {
                            first_divergent_contacts.push(ContactDiagnostic {
                                agent,
                                csr_index,
                                neighbor,
                                mismatch: true,
                                cpu_overlap: ds < DIAMETER * DIAMETER,
                                gpu_overlap: gpu_active,
                                cpu_distance_squared: ds,
                                gpu_distance_squared: gpu_ds,
                                cpu_normal: normal,
                                gpu_normal,
                                cpu_correction: correction,
                                gpu_correction,
                                cpu_scaled: scaled,
                                gpu_scaled,
                                cpu_scaled_bits: [scaled[0].to_bits(), scaled[1].to_bits()],
                                gpu_scaled_bits: [gpu_scaled[0].to_bits(), gpu_scaled[1].to_bits()],
                                cpu_fraction: scaled.map(|v| v.abs().fract()),
                                gpu_fraction: gpu_scaled.map(|v| v.abs().fract()),
                                cpu_tie_distance: scaled.map(|v| (v.abs().fract() - 0.5).abs()),
                                gpu_tie_distance: gpu_scaled.map(|v| (v.abs().fract() - 0.5).abs()),
                                cpu_treated_as_tie: scaled.map(|v| {
                                    (v.abs().fract() - 0.5).abs() <= QUANTIZATION_TIE_EPSILON
                                }),
                                gpu_treated_as_tie: gpu_scaled.map(|v| {
                                    (v.abs().fract() - 0.5).abs() <= QUANTIZATION_TIE_EPSILON
                                }),
                                cpu_rounded_magnitude: [
                                    quantized[0].abs() as f32,
                                    quantized[1].abs() as f32,
                                ],
                                gpu_rounded_magnitude,
                                cpu_quantized: quantized,
                                gpu_quantized,
                            });
                        }
                    }
                }
            }
            diagnostic_contact_mismatches = mismatch_count;
            println!(
                "Divergencias intermediarias por contato na iteracao {diagnostic_iteration}, agente {diagnostic_agent}: {mismatch_count}"
            );
        }
        for i in 0..N {
            let base = i * 8;
            let gx = i32::from_le_bytes(bytes[base..base + 4].try_into()?);
            let gy = i32::from_le_bytes(bytes[base + 4..base + 8].try_into()?);
            let sb = N * 8 + i * 16;
            let visited = u32::from_le_bytes(bytes[sb..sb + 4].try_into()?);
            let active = u32::from_le_bytes(bytes[sb + 4..sb + 8].try_into()?);
            let expected = (offsets[i + 1] - offsets[i]) as u32;
            if visited != expected {
                nm += 1;
                first.get_or_insert(i);
            }
            if active != cpu_active[i] {
                am += 1;
                first.get_or_insert(i);
            }
            let hash = u32::from_le_bytes(bytes[sb + 8..sb + 12].try_into()?);
            let mut expected_hash = 2166136261u32;
            for &neighbor in &neighbors[offsets[i] as usize..offsets[i + 1] as usize] {
                expected_hash = (expected_hash ^ neighbor).wrapping_mul(16777619);
            }
            if hash != expected_hash {
                hm += 1;
                first.get_or_insert(i);
            }
            if gx as i64 != cpu_corr[i][0] || gy as i64 != cpu_corr[i][1] {
                cm += 1;
                first.get_or_insert(i);
            }
            maxcpu = maxcpu.max(cpu_corr[i][0].abs()).max(cpu_corr[i][1].abs());
            maxgpu = maxgpu.max((gx as i64).abs()).max((gy as i64).abs());
        }
        let diagnostic_cpu_positions = cpu_pos.clone();
        for i in 0..N {
            let base = N * 24 + i * 8;
            let gpu_position = [
                f32::from_le_bytes(bytes[base..base + 4].try_into()?),
                f32::from_le_bytes(bytes[base + 4..base + 8].try_into()?), 
            ];
            let cpu_position = [
                cpu_pos[i][0] + cpu_corr[i][0] as f32 * INV_SCALE,
                cpu_pos[i][1] + cpu_corr[i][1] as f32 * INV_SCALE,
            ];
            let ulps = [
                ulp_distance(cpu_position[0], gpu_position[0]),
                ulp_distance(cpu_position[1], gpu_position[1]),
            ];
            let component_mismatch = [
                cpu_position[0].to_bits() != gpu_position[0].to_bits(),
                cpu_position[1].to_bits() != gpu_position[1].to_bits(),
            ];
            if component_mismatch[0] || component_mismatch[1] {
                position_bit_mismatch_entities += 1;
                position_component_mismatches += component_mismatch.iter().filter(|&&v| v).count();
                if first_position_mismatch.is_none() {
                    first_position_mismatch = Some(PositionDiagnostic {
                        agent: i,
                        cpu_position,
                        gpu_position,
                        cpu_bits: [cpu_position[0].to_bits(), cpu_position[1].to_bits()],
                        gpu_bits: [gpu_position[0].to_bits(), gpu_position[1].to_bits()],
                        ulp_distance: ulps,
                    });
                }
            }
            max_position_abs_error = max_position_abs_error
                .max((cpu_position[0] - gpu_position[0]).abs())
                .max((cpu_position[1] - gpu_position[1]).abs());
            max_position_ulp_distance = max_position_ulp_distance.max(ulps[0]).max(ulps[1]);
            cpu_pos[i] = cpu_position;
        }
        let mut quantization_sweep = Vec::with_capacity(QUANTIZATION_EPSILON_SWEEP.len());
        for &epsilon in &QUANTIZATION_EPSILON_SWEEP {
            let mut cpu_totals = vec![[0i64; 2]; N];
            let mut gpu_totals = vec![[0i64; 2]; N];
            let mut active_contact_mismatches = 0usize;
            let mut contact_quantization_mismatches = 0usize;
            let mut tie_classification_mismatches = 0usize;
            for agent in 0..N {
                for csr_index in offsets[agent] as usize..offsets[agent + 1] as usize {
                    let neighbor = neighbors[csr_index] as usize;
                    let dx =
                        diagnostic_cpu_positions[agent][0] - diagnostic_cpu_positions[neighbor][0];
                    let dy =
                        diagnostic_cpu_positions[agent][1] - diagnostic_cpu_positions[neighbor][1];
                    let ds = dx * dx + dy * dy;
                    let cpu_active = ds < DIAMETER * DIAMETER;
                    let base = N * 32 + csr_index * CONTACT_DEBUG_STRIDE as usize;
                    let gpu_active = u32::from_le_bytes(bytes[base + 4..base + 8].try_into()?) != 0;
                    if cpu_active != gpu_active {
                        active_contact_mismatches += 1;
                    }
                    if !cpu_active || !gpu_active {
                        continue;
                    }
                    let distance = ds.sqrt();
                    let normal = if ds > 1e-12 {
                        [dx / distance, dy / distance]
                    } else if ((agent as u32) + neighbor as u32) % 2 == 0 {
                        [if agent < neighbor { 1.0 } else { -1.0 }, 0.0]
                    } else {
                        [0.0, if agent < neighbor { 1.0 } else { -1.0 }]
                    };
                    let correction = [
                        normal[0] * (DIAMETER - distance) * 0.5 * 0.8,
                        normal[1] * (DIAMETER - distance) * 0.5 * 0.8,
                    ];
                    let gpu_scaled = [
                        f32::from_le_bytes(bytes[base + 32..base + 36].try_into()?),
                        f32::from_le_bytes(bytes[base + 36..base + 40].try_into()?),
                    ];
                    for axis in 0..2 {
                        let cpu_scaled = correction[axis] * SCALE;
                        let cpu_q = quantize_fixed_with_epsilon(cpu_scaled, epsilon);
                        let gpu_q = quantize_fixed_with_epsilon(gpu_scaled[axis], epsilon);
                        cpu_totals[agent][axis] += cpu_q;
                        gpu_totals[agent][axis] += gpu_q;
                        let cpu_tie = (cpu_scaled.abs().fract() - 0.5).abs() <= epsilon;
                        let gpu_tie = (gpu_scaled[axis].abs().fract() - 0.5).abs() <= epsilon;
                        if cpu_tie != gpu_tie {
                            tie_classification_mismatches += 1;
                        }
                        if cpu_q != gpu_q {
                            contact_quantization_mismatches += 1;
                        }
                    }
                }
            }
            let mut correction_mismatch_entities = 0usize;
            let mut correction_component_mismatches = 0usize;
            for agent in 0..N {
                let mut entity_mismatch = false;
                for axis in 0..2 {
                    if cpu_totals[agent][axis] != gpu_totals[agent][axis] {
                        entity_mismatch = true;
                        correction_component_mismatches += 1;
                    }
                }
                if entity_mismatch {
                    correction_mismatch_entities += 1;
                }
            }
            quantization_sweep.push(QuantizationSweep {
                epsilon,
                active_contact_mismatches,
                contact_quantization_mismatches,
                tie_classification_mismatches,
                correction_mismatch_entities,
                correction_component_mismatches,
            });
        }
        drop(bytes);
        rb.unmap();
        iterations.push(Iteration {
            iteration: it + 1,
            neighbor_count_mismatches: nm,
            active_count_mismatches: am,
            neighbor_checksum_mismatches: hm,
            correction_mismatches: cm,
            first_mismatch: first,
            position_bit_mismatch_entities,
            position_component_mismatches,
            first_position_mismatch,
            max_position_abs_error,
            max_position_ulp_distance,
            max_abs_cpu_accumulator: maxcpu,
            max_abs_gpu_accumulator: maxgpu,
            quantization_sweep,
            identical_input_quantization_mismatches,
            identical_input_accumulator_mismatches,
        });
        println!(
            "Iteracao {}: vizinhos divergentes {}, overlaps divergentes {}, checksum CSR divergente {}, correcoes divergentes {}",
            it + 1,
            nm,
            am,
            hm,
            cm
        );
    }
    let report = Report {
        experiment: "GPU-3C CSR and fixed-point audit",
        population: N,
        contacts: contacts.len(),
        csr_neighbors: neighbors.len(),
        csr_max_degree: max_degree,
        csr_invalid_indices: invalid,
        csr_non_monotonic_offsets: nonmono,
        cpu_i32_overflow_entities: cpu_overflow,
        iterations,
        diagnostic_iteration,
        diagnostic_contact_mismatches,
        first_divergent_contacts,
    };
    fs::write(
        "gpu-overlap-csr-audit.json",
        serde_json::to_string_pretty(&report)?,
    )?;
    println!("Auditoria salva em gpu-overlap-csr-audit.json");
    Ok(())
}