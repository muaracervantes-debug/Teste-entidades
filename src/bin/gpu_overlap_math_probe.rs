use serde::Deserialize;
use std::{error::Error, fs::File, io::BufReader, sync::mpsc, time::Duration};
use wgpu::util::DeviceExt;

const D: f32 = 0.009;
const SCALE: f32 = 1_000_000.0;
const INV_SCALE: f32 = 0.000001;
const WG: u32 = 256;
const STAGES: [&str; 87] = [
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
    "distance_custom_sqrt",
    "sqrt_initial_estimate",
    "sqrt_iter0_reciprocal",
    "sqrt_iter0_division_quotient",
    "sqrt_iter0_reciprocal_product",
    "sqrt_iter0_sum",
    "sqrt_iter0_estimate",
    "sqrt_iter1_reciprocal",
    "sqrt_iter1_division_quotient",
    "sqrt_iter1_reciprocal_product",
    "sqrt_iter1_sum",
    "sqrt_iter1_estimate",
    "sqrt_iter2_reciprocal",
    "sqrt_iter2_division_quotient",
    "sqrt_iter2_reciprocal_product",
    "sqrt_iter2_sum",
    "sqrt_iter2_estimate",
    "sqrt_iter3_reciprocal",
    "sqrt_iter3_division_quotient",
    "sqrt_iter3_reciprocal_product",
    "sqrt_iter3_sum",
    "sqrt_iter3_estimate",
    "sqrt_iter4_reciprocal",
    "sqrt_iter4_division_quotient",
    "sqrt_iter4_reciprocal_product",
    "sqrt_iter4_sum",
    "sqrt_iter4_estimate",
    "native_sqrt_reciprocal",
    "inverse_sqrt_builtin",
    "inverse_sqrt_product_x",
    "inverse_sqrt_normal_x",
    "inverse_sqrt_normal_y",
    "inverse_sqrt_distance",
    "inverse_sqrt_penetration",
    "inverse_sqrt_normal_x_times_penetration",
    "inverse_sqrt_normal_y_times_penetration",
    "inverse_sqrt_correction_x",
    "inverse_sqrt_correction_y",
    "isolated_sqrt_quotient_numerator",
    "isolated_sqrt_quotient_denominator",
    "isolated_sqrt_quotient_division",
    "isolated_sqrt_quotient_reciprocal_product",
    "isolated_sqrt_reciprocal_numerator",
    "isolated_sqrt_reciprocal_denominator",
    "isolated_sqrt_reciprocal_division",
    "isolated_sqrt_reciprocal_reciprocal_product",
    "isolated_normal_x_numerator",
    "isolated_normal_x_denominator",
    "isolated_normal_x_division",
    "isolated_normal_x_reciprocal_product",
    "isolated_normal_y_numerator",
    "isolated_normal_y_denominator",
    "isolated_normal_y_division",
    "isolated_normal_y_reciprocal_product",
    "sqrt_only_distance",
    "sqrt_only_normal_x",
    "sqrt_only_normal_y",
    "sqrt_only_penetration",
    "sqrt_only_correction_x",
    "sqrt_only_correction_y",
    "normal_only_distance",
    "normal_only_normal_x",
    "normal_only_normal_y",
    "normal_only_penetration",
    "normal_only_correction_x",
    "normal_only_correction_y",
    "combined_distance",
    "combined_normal_x",
    "combined_normal_y",
    "combined_penetration",
    "combined_correction_x",
    "combined_correction_y",
];

#[derive(Deserialize)]
struct MathProbeSnapshot {
    iteration: usize,
    positions: Vec<[f32; 2]>,
    offsets: Vec<u32>,
    neighbors: Vec<u32>,
}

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
    bits: [u32; 87],
}

fn deterministic_sqrt(value: f32) -> f32 {
    if value == 0.0 {
        return value;
    }
    let mut estimate = f32::from_bits((value.to_bits() >> 1) + 0x1fc0_0000);
    for _ in 0..5 {
        let quotient = value / estimate;
        let sum = estimate + quotient;
        estimate = sum * 0.5;
    }
    estimate
}

fn refined_division(a: f32, b: f32) -> f32 {
    let mut quotient = a / b;
    for _ in 0..2 {
        let residual = a - quotient * b;
        quotient += residual / b;
    }
    quotient
}
fn candidate_metrics(
    dx: f32,
    dy: f32,
    ds: f32,
    refine_sqrt: bool,
    refine_normal: bool,
) -> [f32; 6] {
    let mut estimate = f32::from_bits((ds.to_bits() >> 1) + 0x1fc0_0000);
    for _ in 0..5 {
        let quotient = if refine_sqrt {
            refined_division(ds, estimate)
        } else {
            ds / estimate
        };
        estimate = (estimate + quotient) * 0.5;
    }
    let nx = if refine_normal {
        refined_division(dx, estimate)
    } else {
        dx / estimate
    };
    let ny = if refine_normal {
        refined_division(dy, estimate)
    } else {
        dy / estimate
    };
    let penetration = D - estimate;
    [
        estimate,
        nx,
        ny,
        penetration,
        nx * penetration * 0.5 * 0.8,
        ny * penetration * 0.5 * 0.8,
    ]
}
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
    quantize_fixed_with_epsilon(value, 0.002)
}

fn quantize_fixed_policy(value: f32, policy: &str) -> i64 {
    let scaled = (value * SCALE).abs();
    let lower = scaled.floor();
    let fraction = scaled - lower;
    let rounded = match policy {
        "nearest_away" => (scaled + 0.5).floor(),
        "nearest_even" => {
            if fraction < 0.5 {
                lower
            } else if fraction > 0.5 {
                lower + 1.0
            } else if (lower as i64) % 2 == 0 {
                lower
            } else {
                lower + 1.0
            }
        }
        "truncate" => lower,
        "epsilon_002" => {
            if (fraction - 0.5).abs() <= 0.002 {
                lower
            } else {
                (scaled + 0.5).floor()
            }
        }
        _ => unreachable!("unknown quantization policy"),
    };
    let magnitude = rounded as i64;
    if value.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    }
}

fn quantization_details(value: f32) -> (f32, f32, f32, f32, i64) {
    let scaled = (value * SCALE).abs();
    let lower = scaled.floor();
    let fraction = scaled - lower;
    let tie_distance = (fraction - 0.5).abs();
    let rounded = if tie_distance <= 0.002 {
        lower
    } else {
        (scaled + 0.5).floor()
    };
    let magnitude = rounded as i64;
    let quantized = if value.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    };
    (scaled, lower, fraction, tie_distance, quantized)
}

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

fn main() {
    if let Err(error) = pollster::block_on(run()) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn Error>> {
    let snapshot_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "gpu-overlap-csr-snapshot.json".to_string());
    let snapshot: MathProbeSnapshot =
        serde_json::from_reader(BufReader::new(File::open(&snapshot_path)?))?;
    let positions = snapshot.positions;
    let offsets = snapshot.offsets;
    let neighbors = snapshot.neighbors;
    let n = positions.len();
    if offsets.len() != n + 1 || offsets.last().copied() != Some(neighbors.len() as u32) {
        return Err("Snapshot CSR invalido: offsets/neighbors nao correspondem".into());
    }
    let mut pairs = Vec::with_capacity(neighbors.len());
    for i in 0..n {
        let start = offsets[i] as usize;
        let end = offsets[i + 1] as usize;
        if start > end || end > neighbors.len() {
            return Err(format!("Snapshot CSR invalido no agente {i}").into());
        }
        for &j in &neighbors[start..end] {
            if j as usize >= n {
                return Err(format!("Indice de vizinho invalido: {j}").into());
            }
            let dx = positions[i][0] - positions[j as usize][0];
            let dy = positions[i][1] - positions[j as usize][1];
            let distance_squared = dx * dx + dy * dy;
            if distance_squared < D * D {
                pairs.push(Pair { ij: [i as u32, j] });
            }
        }
    }
    let cpu_values: Vec<[f32; 87]> = pairs
        .iter()
        .map(|pair| {
            let i = pair.ij[0] as usize;
            let j = pair.ij[1] as usize;
            let dx = positions[i][0] - positions[j][0];
            let dy = positions[i][1] - positions[j][1];
            let dx2 = dx * dx;
            let dy2 = dy * dy;
            let ds = dx2 + dy2;
            let native_distance = ds.sqrt();
            let native_sqrt_reciprocal = 1.0f32 / native_distance;
            let inverse_sqrt_builtin = 1.0f32 / ds.sqrt();
            let inverse_sqrt_product_x = dx * inverse_sqrt_builtin;
            let inverse_sqrt_normal_x = dx * inverse_sqrt_builtin;
            let inverse_sqrt_normal_y = dy * inverse_sqrt_builtin;
            let inverse_sqrt_distance = ds * inverse_sqrt_builtin;
            let inverse_sqrt_penetration = D - inverse_sqrt_distance;
            let inverse_sqrt_normal_x_times_penetration =
                inverse_sqrt_normal_x * inverse_sqrt_penetration;
            let inverse_sqrt_normal_y_times_penetration =
                inverse_sqrt_normal_y * inverse_sqrt_penetration;
            let inverse_sqrt_correction_x = inverse_sqrt_normal_x_times_penetration * 0.5 * 0.8;
            let inverse_sqrt_correction_y = inverse_sqrt_normal_y_times_penetration * 0.5 * 0.8;
            let mut estimate = f32::from_bits((ds.to_bits() >> 1) + 0x1fc0_0000);
            let mut sqrt_trace = [0.0f32; 26];
            sqrt_trace[0] = estimate;
            for iteration in 0..5 {
                let reciprocal = 1.0f32 / estimate;
                let quotient = ds / estimate;
                let reciprocal_product = ds * reciprocal;
                let sum = estimate + quotient;
                estimate = sum * 0.5;
                let base = 1 + iteration * 5;
                sqrt_trace[base] = reciprocal;
                sqrt_trace[base + 1] = quotient;
                sqrt_trace[base + 2] = reciprocal_product;
                sqrt_trace[base + 3] = sum;
                sqrt_trace[base + 4] = estimate;
            }
            let distance = estimate;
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
            let sqrt_only = candidate_metrics(dx, dy, ds, true, false);
            let normal_only = candidate_metrics(dx, dy, ds, false, true);
            let combined = candidate_metrics(dx, dy, ds, true, true);
            [
                dx,
                dy,
                dx2,
                dy2,
                ds,
                native_distance,
                normal[0],
                normal[1],
                penetration,
                nx_pen,
                ny_pen,
                cx,
                cy,
                cx * SCALE,
                cy * SCALE,
                distance,
                sqrt_trace[0],
                sqrt_trace[1],
                sqrt_trace[2],
                sqrt_trace[3],
                sqrt_trace[4],
                sqrt_trace[5],
                sqrt_trace[6],
                sqrt_trace[7],
                sqrt_trace[8],
                sqrt_trace[9],
                sqrt_trace[10],
                sqrt_trace[11],
                sqrt_trace[12],
                sqrt_trace[13],
                sqrt_trace[14],
                sqrt_trace[15],
                sqrt_trace[16],
                sqrt_trace[17],
                sqrt_trace[18],
                sqrt_trace[19],
                sqrt_trace[20],
                sqrt_trace[21],
                sqrt_trace[22],
                sqrt_trace[23],
                sqrt_trace[24],
                sqrt_trace[25],
                native_sqrt_reciprocal,
                inverse_sqrt_builtin,
                inverse_sqrt_product_x,
                inverse_sqrt_normal_x,
                inverse_sqrt_normal_y,
                inverse_sqrt_distance,
                inverse_sqrt_penetration,
                inverse_sqrt_normal_x_times_penetration,
                inverse_sqrt_normal_y_times_penetration,
                inverse_sqrt_correction_x,
                inverse_sqrt_correction_y,
                ds,
                sqrt_trace[0],
                ds / sqrt_trace[0],
                ds * (1.0 / sqrt_trace[0]),
                1.0,
                sqrt_trace[0],
                1.0 / sqrt_trace[0],
                1.0 * (1.0 / sqrt_trace[0]),
                dx,
                distance,
                dx / distance,
                dx * (1.0 / distance),
                dy,
                distance,
                dy / distance,
                dy * (1.0 / distance),
                sqrt_only[0],
                sqrt_only[1],
                sqrt_only[2],
                sqrt_only[3],
                sqrt_only[4],
                sqrt_only[5],
                normal_only[0],
                normal_only[1],
                normal_only[2],
                normal_only[3],
                normal_only[4],
                normal_only[5],
                combined[0],
                combined[1],
                combined[2],
                combined[3],
                combined[4],
                combined[5],
            ]
        })
        .collect();

    // Entradas CPU congeladas: a GPU calcula / e *(1/b) sobre exatamente os mesmos bits.
    let division_inputs: Vec<[f32; 8]> = cpu_values
        .iter()
        .map(|v| [v[4], v[16], 1.0, v[16], v[0], v[15], v[1], v[15]])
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
            struct Probe { bits: array<u32, 87> };
            struct DivisionInputs { values: array<f32, 8> };
            @group(0) @binding(0) var<storage, read> positions: array<vec2<f32>>;
            @group(0) @binding(1) var<storage, read> pairs: array<Pair>;
            @group(0) @binding(2) var<storage, read_write> output: array<Probe>;
            @group(0) @binding(3) var<storage, read> division_inputs: array<DivisionInputs>;
            const D: f32 = 0.009;
            fn refined_division(a: f32, b: f32) -> f32 {
                var q = a / b;
                for (var k = 0u; k < 2u; k = k + 1u) {
                    let residual = a - q * b;
                    q = q + residual / b;
                }
                return q;
            }
            fn candidate_metrics(dx: f32, dy: f32, ds: f32, refine_sqrt: bool, refine_normal: bool) -> array<f32, 6> {
                var estimate = bitcast<f32>((bitcast<u32>(ds) >> 1u) + 0x1fc00000u);
                for (var k = 0u; k < 5u; k = k + 1u) {
                    var quotient = ds / estimate;
                    if (refine_sqrt) { quotient = refined_division(ds, estimate); }
                    estimate = (estimate + quotient) * 0.5;
                }
                var nx = dx / estimate;
                var ny = dy / estimate;
                if (refine_normal) { nx = refined_division(dx, estimate); ny = refined_division(dy, estimate); }
                let penetration = D - estimate;
                return array<f32, 6>(estimate, nx, ny, penetration, nx * penetration * 0.5 * 0.8, ny * penetration * 0.5 * 0.8);
            }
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
                let native_distance = sqrt(ds);
                let native_sqrt_reciprocal = 1.0 / native_distance;
                let inverse_sqrt_builtin = inverseSqrt(ds);
                let inverse_sqrt_product_x = d.x * inverse_sqrt_builtin;
                let inverse_sqrt_normal_x = d.x * inverse_sqrt_builtin;
                let inverse_sqrt_normal_y = d.y * inverse_sqrt_builtin;
                let inverse_sqrt_distance = ds * inverse_sqrt_builtin;
                let inverse_sqrt_penetration = D - inverse_sqrt_distance;
                let inverse_sqrt_normal_x_times_penetration =
                    inverse_sqrt_normal_x * inverse_sqrt_penetration;
                let inverse_sqrt_normal_y_times_penetration =
                    inverse_sqrt_normal_y * inverse_sqrt_penetration;
                let inverse_sqrt_correction_x =
                    inverse_sqrt_normal_x_times_penetration * 0.5 * 0.8;
                let inverse_sqrt_correction_y =
                    inverse_sqrt_normal_y_times_penetration * 0.5 * 0.8;
                var estimate = bitcast<f32>((bitcast<u32>(ds) >> 1u) + 0x1fc00000u);
                var trace: array<f32, 26>;
                trace[0] = estimate;
                for (var iteration = 0u; iteration < 5u; iteration = iteration + 1u) {
                    let reciprocal = 1.0 / estimate;
                    let quotient = ds / estimate;
                    let reciprocal_product = ds * reciprocal;
                    let sum = estimate + quotient;
                    estimate = sum * 0.5;
                    let base = 1u + iteration * 5u;
                    trace[base] = reciprocal;
                    trace[base + 1u] = quotient;
                    trace[base + 2u] = reciprocal_product;
                    trace[base + 3u] = sum;
                    trace[base + 4u] = estimate;
                }
                let distance = estimate;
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
                let sqrt_only = candidate_metrics(d.x, d.y, ds, true, false);
                let normal_only = candidate_metrics(d.x, d.y, ds, false, true);
                let combined = candidate_metrics(d.x, d.y, ds, true, true);
                var v: array<f32, 87>;
                v[0] = d.x; v[1] = d.y; v[2] = dx2; v[3] = dy2;
                v[4] = ds; v[5] = native_distance; v[6] = n.x; v[7] = n.y;
                v[8] = penetration; v[9] = nx_pen; v[10] = ny_pen;
                v[11] = cx; v[12] = cy; v[13] = cx * 1000000.0; v[14] = cy * 1000000.0;
                v[15] = distance;
                for (var k = 0u; k < 26u; k = k + 1u) {
                    v[16u + k] = trace[k];
                }
                v[42] = native_sqrt_reciprocal;
                v[43] = inverse_sqrt_builtin;
                v[44] = inverse_sqrt_product_x;
                v[45] = inverse_sqrt_normal_x;
                v[46] = inverse_sqrt_normal_y;
                v[47] = inverse_sqrt_distance;
                v[48] = inverse_sqrt_penetration;
                v[49] = inverse_sqrt_normal_x_times_penetration;
                v[50] = inverse_sqrt_normal_y_times_penetration;
                v[51] = inverse_sqrt_correction_x;
                v[52] = inverse_sqrt_correction_y;
                let inputs = division_inputs[c].values;
                v[53] = inputs[0]; v[54] = inputs[1];
                v[55] = inputs[0] / inputs[1];
                v[56] = inputs[0] * (1.0 / inputs[1]);
                v[57] = inputs[2]; v[58] = inputs[3];
                v[59] = inputs[2] / inputs[3];
                v[60] = inputs[2] * (1.0 / inputs[3]);
                v[61] = inputs[4]; v[62] = inputs[5];
                v[63] = inputs[4] / inputs[5];
                v[64] = inputs[4] * (1.0 / inputs[5]);
                v[65] = inputs[6]; v[66] = inputs[7];
                v[67] = inputs[6] / inputs[7];
                v[68] = inputs[6] * (1.0 / inputs[7]);
                for (var k = 0u; k < 6u; k = k + 1u) {
                    v[69u + k] = sqrt_only[k];
                    v[75u + k] = normal_only[k];
                    v[81u + k] = combined[k];
                }
                for (var k = 0u; k < 87u; k = k + 1u) {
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
    let limits = device.limits();
    let bytes_per_probe = std::mem::size_of::<Probe>() as u64;
    let max_contacts_by_binding = limits.max_storage_buffer_binding_size as u64 / bytes_per_probe;
    let max_contacts_by_buffer = limits.max_buffer_size / bytes_per_probe;
    let max_contacts_by_dispatch = limits.max_compute_workgroups_per_dimension as u64 * WG as u64;
    let chunk_capacity = max_contacts_by_binding
        .min(max_contacts_by_buffer)
        .min(max_contacts_by_dispatch) as usize;
    if !pairs.is_empty() && chunk_capacity == 0 {
        return Err("Limite da GPU insuficiente para armazenar um registro Probe".into());
    }

    // Mantem os resultados GPU no host para que a auditoria posterior preserve
    // a ordem original dos contatos sem exigir um unico buffer GPU gigante.
    let mut gpu_values = Vec::<Probe>::with_capacity(pairs.len());
    for (chunk_index, pair_chunk) in pairs.chunks(chunk_capacity.max(1)).enumerate() {
        let pair_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("csr-contact-pairs-chunk"),
            contents: bytemuck::cast_slice(pair_chunk),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let output_size = pair_chunk.len() as u64 * bytes_per_probe;
        let chunk_start = chunk_index * chunk_capacity;
        let division_input_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cpu-frozen-division-operands-chunk"),
            contents: bytemuck::cast_slice(
                &division_inputs[chunk_start..chunk_start + pair_chunk.len()],
            ),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-intermediate-bit-patterns-chunk"),
            size: output_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("math-probe-readback-chunk"),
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
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: division_input_buffer.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("math-probe-encoder-chunk"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("math-probe-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((pair_chunk.len() as u32).div_ceil(WG), 1, 1);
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
        {
            let mapped = slice.get_mapped_range()?;
            let chunk_values: &[Probe] = bytemuck::cast_slice(&mapped);
            gpu_values.extend_from_slice(chunk_values);
        }
        readback.unmap();
        println!(
            "GPU_PROBE_CHUNK index={} contacts={} total={}/{}",
            chunk_index + 1,
            pair_chunk.len(),
            gpu_values.len(),
            pairs.len()
        );
    }

    let mut mismatch_counts = [0usize; 87];
    let mut max_ulp_distances = [0u32; 87];
    let mut first_mismatch: [Option<(usize, u32, u32, u32, u32, f32, f32, u32)>; 87] = [None; 87];
    for (contact, values) in cpu_values.iter().enumerate() {
        for stage in 0..87 {
            let gpu_bits = gpu_values[contact].bits[stage];
            let cpu_bits = values[stage].to_bits();
            let gpu_value = f32::from_bits(gpu_bits);
            let ulps = ulp_distance(values[stage], gpu_value);
            max_ulp_distances[stage] = max_ulp_distances[stage].max(ulps);
            if gpu_bits != cpu_bits {
                mismatch_counts[stage] += 1;
                if first_mismatch[stage].is_none() {
                    first_mismatch[stage] = Some((
                        contact,
                        pairs[contact].ij[0],
                        pairs[contact].ij[1],
                        cpu_bits,
                        gpu_bits,
                        values[stage],
                        gpu_value,
                        ulps,
                    ));
                }
            }
        }
    }
    // Compara divisao e multiplicacao pelo reciproco usando operandos CPU congelados.
    // A GPU recebe os mesmos bits de numerador/denominador; assim isolamos a operacao.
    for (name, base) in [
        ("sqrt_quotient", 53usize),
        ("sqrt_reciprocal", 57usize),
        ("normal_x", 61usize),
        ("normal_y", 65usize),
    ] {
        let first = (0..pairs.len()).find(|&contact| {
            cpu_values[contact][base + 2].to_bits() != gpu_values[contact].bits[base + 2]
                || cpu_values[contact][base + 3].to_bits() != gpu_values[contact].bits[base + 3]
        });
        if let Some(contact) = first {
            let pair = pairs[contact].ij;
            let numerator = cpu_values[contact][base];
            let denominator = cpu_values[contact][base + 1];
            let cpu_div = cpu_values[contact][base + 2];
            let gpu_div = f32::from_bits(gpu_values[contact].bits[base + 2]);
            let cpu_recip = cpu_values[contact][base + 3];
            let gpu_recip = f32::from_bits(gpu_values[contact].bits[base + 3]);
            println!(
                "DIVISION_ISOLATION operation={} contact={} pair=({}, {}) numerator={:.10e} numerator_bits=0x{:08x} denominator={:.10e} denominator_bits=0x{:08x} CPU_div={:.10e} CPU_div_bits=0x{:08x} GPU_div={:.10e} GPU_div_bits=0x{:08x} div_ULP={} CPU_a_times_inv_b={:.10e} CPU_recip_bits=0x{:08x} GPU_a_times_inv_b={:.10e} GPU_recip_bits=0x{:08x} reciprocal_product_ULP={}",
                name,
                contact,
                pair[0],
                pair[1],
                numerator,
                numerator.to_bits(),
                denominator,
                denominator.to_bits(),
                cpu_div,
                cpu_div.to_bits(),
                gpu_div,
                gpu_div.to_bits(),
                ulp_distance(cpu_div, gpu_div),
                cpu_recip,
                cpu_recip.to_bits(),
                gpu_recip,
                gpu_recip.to_bits(),
                ulp_distance(cpu_recip, gpu_recip)
            );
        } else {
            println!(
                "DIVISION_ISOLATION operation={} identical_results=true",
                name
            );
        }
    }

    // Resume a primeira divergencia observada na cadeia de operacoes.
    // A ordem segue STAGES, e os operandos anteriores sao exibidos em bits
    // para permitir verificar se CPU e GPU receberam exatamente as mesmas entradas.
    if let Some(stage) = first_mismatch.iter().position(Option::is_some) {
        let (contact, i, j, cpu_bits, gpu_bits, cpu, gpu, ulps) =
            first_mismatch[stage].expect("stage selecionado possui divergencia");
        println!(
            "FIRST_DIVERGENCE stage={} contact={} pair=({}, {}) CPU={:.10e} CPU_BITS=0x{:08x} GPU={:.10e} GPU_BITS=0x{:08x} ULP={}",
            STAGES[stage], contact, i, j, cpu, cpu_bits, gpu, gpu_bits, ulps
        );
        let context_start = stage.saturating_sub(5);
        for context_stage in context_start..stage {
            let context_cpu = cpu_values[contact][context_stage];
            let context_gpu = f32::from_bits(gpu_values[contact].bits[context_stage]);
            println!(
                "FIRST_DIVERGENCE_INPUT stage={} CPU={:.10e} CPU_BITS=0x{:08x} GPU={:.10e} GPU_BITS=0x{:08x} equal={}",
                STAGES[context_stage],
                context_cpu,
                context_cpu.to_bits(),
                context_gpu,
                context_gpu.to_bits(),
                context_cpu.to_bits() == context_gpu.to_bits()
            );
        }
    } else {
        println!("FIRST_DIVERGENCE none");
    }

    let mut contacts_with_divergence = 0usize;
    let mut first_contact_divergences = 0usize;
    for (contact, values) in cpu_values.iter().enumerate() {
        let first_stage = (0..STAGES.len())
            .find(|&stage| values[stage].to_bits() != gpu_values[contact].bits[stage]);
        if let Some(stage) = first_stage {
            contacts_with_divergence += 1;
            if first_contact_divergences < 20 {
                let pair = pairs[contact].ij;
                let cpu = values[stage];
                let gpu = f32::from_bits(gpu_values[contact].bits[stage]);
                println!(
                    "CONTACT_FIRST_DIVERGENCE contact={} pair=({}, {}) stage={} CPU={:.10e} CPU_BITS=0x{:08x} GPU={:.10e} GPU_BITS=0x{:08x} ULP={}",
                    contact,
                    pair[0],
                    pair[1],
                    STAGES[stage],
                    cpu,
                    cpu.to_bits(),
                    gpu,
                    gpu.to_bits(),
                    ulp_distance(cpu, gpu)
                );
                first_contact_divergences += 1;
            }
        }
    }
    println!(
        "DIVERGENCE_COVERAGE contacts_with_any_stage_divergence={} total_contacts={} first_contacts_printed={}",
        contacts_with_divergence,
        pairs.len(),
        first_contact_divergences
    );

    // Avalia o efeito da quantizacao fixa e da acumulacao por entidade
    // usando os valores efetivamente produzidos pela GPU para cada contato.
    // A quantizacao e reproduzida no host com a mesma regra do audit CSR.
    let mut baseline_cpu_totals = vec![[0i64; 2]; n];
    let mut baseline_gpu_totals = vec![[0i64; 2]; n];
    let mut inverse_cpu_totals = vec![[0i64; 2]; n];
    let mut inverse_gpu_totals = vec![[0i64; 2]; n];
    let mut baseline_contact_quantization_mismatches = 0usize;
    let mut inverse_contact_quantization_mismatches = 0usize;
    for (contact, pair) in pairs.iter().enumerate() {
        let agent = pair.ij[0] as usize;
        let base = contact * std::mem::size_of::<Probe>();
        for axis in 0..2 {
            let baseline_stage = 11 + axis;
            let inverse_stage = 51 + axis;
            let baseline_gpu = f32::from_bits(gpu_values[contact].bits[baseline_stage]);
            let inverse_gpu = f32::from_bits(gpu_values[contact].bits[inverse_stage]);
            let baseline_cpu_q = quantize_fixed(cpu_values[contact][baseline_stage]);
            let baseline_gpu_q = quantize_fixed(baseline_gpu);
            let inverse_cpu_q = quantize_fixed(cpu_values[contact][inverse_stage]);
            let inverse_gpu_q = quantize_fixed(inverse_gpu);
            baseline_cpu_totals[agent][axis] += baseline_cpu_q;
            baseline_gpu_totals[agent][axis] += baseline_gpu_q;
            inverse_cpu_totals[agent][axis] += inverse_cpu_q;
            inverse_gpu_totals[agent][axis] += inverse_gpu_q;
            if baseline_cpu_q != baseline_gpu_q {
                baseline_contact_quantization_mismatches += 1;
            }
            if inverse_cpu_q != inverse_gpu_q {
                inverse_contact_quantization_mismatches += 1;
                let cpu_value = cpu_values[contact][inverse_stage];
                let (cpu_scaled, cpu_lower, cpu_fraction, cpu_tie_distance, _) =
                    quantization_details(cpu_value);
                let (gpu_scaled, gpu_lower, gpu_fraction, gpu_tie_distance, _) =
                    quantization_details(inverse_gpu);
                println!(
                    "INVERSE_CONTACT_MISMATCH contato={} agente={} vizinho={} eixo={} CPU={:.10e} scaled={:.9} lower={:.0} fraction={:.9} tie_distance={:.9} tie={} q={} GPU={:.10e} scaled={:.9} lower={:.0} fraction={:.9} tie_distance={:.9} tie={} q={} delta_scaled={:.9}",
                    contact,
                    pair.ij[0],
                    pair.ij[1],
                    if axis == 0 { "x" } else { "y" },
                    cpu_value,
                    cpu_scaled,
                    cpu_lower,
                    cpu_fraction,
                    cpu_tie_distance,
                    cpu_tie_distance <= 0.002,
                    inverse_cpu_q,
                    inverse_gpu,
                    gpu_scaled,
                    gpu_lower,
                    gpu_fraction,
                    gpu_tie_distance,
                    gpu_tie_distance <= 0.002,
                    inverse_gpu_q,
                    gpu_scaled - cpu_scaled
                );
            }
        }
    }
    // Mede se a janela de empate de 0.002 esta causando os dois casos
    // restantes: compara a mesma cadeia inverseSqrt em varios epsilons.
    let epsilon_values = [
        0.0f32,
        0.0005,
        0.001,
        0.0015,
        0.001953125,
        0.002,
        0.00205,
        0.0021,
        0.0022,
        0.0025,
        0.003,
    ];
    for epsilon in epsilon_values {
        let mut contact_mismatches = 0usize;
        let mut cpu_totals = vec![[0i64; 2]; n];
        let mut gpu_totals = vec![[0i64; 2]; n];
        for (contact, pair) in pairs.iter().enumerate() {
            let agent = pair.ij[0] as usize;
            for axis in 0..2 {
                let stage = 51 + axis;
                let gpu_value = f32::from_bits(gpu_values[contact].bits[stage]);
                let cpu_q = quantize_fixed_with_epsilon(cpu_values[contact][stage], epsilon);
                let gpu_q = quantize_fixed_with_epsilon(gpu_value, epsilon);
                cpu_totals[agent][axis] += cpu_q;
                gpu_totals[agent][axis] += gpu_q;
                if cpu_q != gpu_q {
                    contact_mismatches += 1;
                }
            }
        }
        let mut entity_mismatches = 0usize;
        let mut component_mismatches = 0usize;
        for agent in 0..n {
            let mut entity_mismatch = false;
            for axis in 0..2 {
                if cpu_totals[agent][axis] != gpu_totals[agent][axis] {
                    entity_mismatch = true;
                    component_mismatches += 1;
                }
            }
            if entity_mismatch {
                entity_mismatches += 1;
            }
        }
        println!(
            "INVERSE_EPSILON_SWEEP epsilon={:.9} divergencias_contato={} entidades_acumulador={} componentes_acumulador={}",
            epsilon, contact_mismatches, entity_mismatches, component_mismatches
        );
    }

    // Compara politicas de arredondamento sem alterar o solver. Todas recebem
    // exatamente os mesmos valores f32 de correcao calculados por CPU e GPU.
    for policy in ["nearest_away", "nearest_even", "truncate", "epsilon_002"] {
        let mut contact_mismatches = 0usize;
        let mut cpu_totals = vec![[0i64; 2]; n];
        let mut gpu_totals = vec![[0i64; 2]; n];
        for (contact, pair) in pairs.iter().enumerate() {
            let agent = pair.ij[0] as usize;
            for axis in 0..2 {
                let stage = 51 + axis;
                let gpu_value = f32::from_bits(gpu_values[contact].bits[stage]);
                let cpu_value = cpu_values[contact][stage];
                let cpu_q = quantize_fixed_policy(cpu_value, policy);
                let gpu_q = quantize_fixed_policy(gpu_value, policy);
                cpu_totals[agent][axis] += cpu_q;
                gpu_totals[agent][axis] += gpu_q;
                if cpu_q != gpu_q {
                    contact_mismatches += 1;
                    if policy == "epsilon_002" {
                        let (cpu_scaled, cpu_lower, cpu_fraction, cpu_tie_distance, _) =
                            quantization_details(cpu_value);
                        let (gpu_scaled, gpu_lower, gpu_fraction, gpu_tie_distance, _) =
                            quantization_details(gpu_value);
                        println!(
                            "ROUNDING_BOUNDARY policy={} contact={} pair=({}, {}) axis={} CPU_bits=0x{:08x} CPU_scaled={:.9} CPU_lower={:.0} CPU_fraction={:.9} CPU_tie_distance={:.9} CPU_q={} GPU_bits=0x{:08x} GPU_scaled={:.9} GPU_lower={:.0} GPU_fraction={:.9} GPU_tie_distance={:.9} GPU_q={} scaled_delta={:.9}",
                            policy,
                            contact,
                            pair.ij[0],
                            pair.ij[1],
                            if axis == 0 { "x" } else { "y" },
                            cpu_value.to_bits(),
                            cpu_scaled,
                            cpu_lower,
                            cpu_fraction,
                            cpu_tie_distance,
                            cpu_q,
                            gpu_value.to_bits(),
                            gpu_scaled,
                            gpu_lower,
                            gpu_fraction,
                            gpu_tie_distance,
                            gpu_q,
                            gpu_scaled - cpu_scaled
                        );
                    }
                }
            }
        }
        let mut entity_mismatches = 0usize;
        let mut component_mismatches = 0usize;
        for agent in 0..n {
            let mut entity_mismatch = false;
            for axis in 0..2 {
                if cpu_totals[agent][axis] != gpu_totals[agent][axis] {
                    entity_mismatch = true;
                    component_mismatches += 1;
                }
            }
            if entity_mismatch {
                entity_mismatches += 1;
            }
        }
        println!(
            "ROUNDING_POLICY policy={} contact_mismatches={} entity_mismatches={} component_mismatches={}",
            policy, contact_mismatches, entity_mismatches, component_mismatches
        );
    }

    let mut baseline_accumulator_mismatch_entities = 0usize;
    let mut inverse_accumulator_mismatch_entities = 0usize;
    let mut baseline_accumulator_component_mismatches = 0usize;
    let mut inverse_accumulator_component_mismatches = 0usize;
    let mut baseline_position_mismatch_entities = 0usize;
    let mut inverse_position_mismatch_entities = 0usize;
    let mut baseline_max_position_abs_error = 0.0f32;
    let mut inverse_max_position_abs_error = 0.0f32;
    for agent in 0..n {
        let mut baseline_entity_mismatch = false;
        let mut inverse_entity_mismatch = false;
        let mut baseline_position_mismatch = false;
        let mut inverse_position_mismatch = false;
        for axis in 0..2 {
            if baseline_cpu_totals[agent][axis] != baseline_gpu_totals[agent][axis] {
                baseline_entity_mismatch = true;
                baseline_accumulator_component_mismatches += 1;
            }
            if inverse_cpu_totals[agent][axis] != inverse_gpu_totals[agent][axis] {
                inverse_entity_mismatch = true;
                inverse_accumulator_component_mismatches += 1;
            }
            let baseline_cpu_position =
                positions[agent][axis] + baseline_cpu_totals[agent][axis] as f32 * INV_SCALE;
            let baseline_gpu_position =
                positions[agent][axis] + baseline_gpu_totals[agent][axis] as f32 * INV_SCALE;
            let inverse_cpu_position =
                positions[agent][axis] + inverse_cpu_totals[agent][axis] as f32 * INV_SCALE;
            let inverse_gpu_position =
                positions[agent][axis] + inverse_gpu_totals[agent][axis] as f32 * INV_SCALE;
            if baseline_cpu_position.to_bits() != baseline_gpu_position.to_bits() {
                baseline_position_mismatch = true;
                baseline_max_position_abs_error = baseline_max_position_abs_error
                    .max((baseline_cpu_position - baseline_gpu_position).abs());
            }
            if inverse_cpu_position.to_bits() != inverse_gpu_position.to_bits() {
                inverse_position_mismatch = true;
                inverse_max_position_abs_error = inverse_max_position_abs_error
                    .max((inverse_cpu_position - inverse_gpu_position).abs());
            }
        }
        if baseline_entity_mismatch {
            baseline_accumulator_mismatch_entities += 1;
        }
        if inverse_entity_mismatch {
            inverse_accumulator_mismatch_entities += 1;
            println!(
                "INVERSE_ENTITY_MISMATCH agente={} CPU_total=({}, {}) GPU_total=({}, {}) posicao_base=({:.9e}, {:.9e}) CPU_pos=({:.9e}, {:.9e}) GPU_pos=({:.9e}, {:.9e}) delta_total=({}, {})",
                agent,
                inverse_cpu_totals[agent][0],
                inverse_cpu_totals[agent][1],
                inverse_gpu_totals[agent][0],
                inverse_gpu_totals[agent][1],
                positions[agent][0],
                positions[agent][1],
                positions[agent][0] + inverse_cpu_totals[agent][0] as f32 * INV_SCALE,
                positions[agent][1] + inverse_cpu_totals[agent][1] as f32 * INV_SCALE,
                positions[agent][0] + inverse_gpu_totals[agent][0] as f32 * INV_SCALE,
                positions[agent][1] + inverse_gpu_totals[agent][1] as f32 * INV_SCALE,
                inverse_gpu_totals[agent][0] - inverse_cpu_totals[agent][0],
                inverse_gpu_totals[agent][1] - inverse_cpu_totals[agent][1]
            );
        }
        if baseline_position_mismatch {
            baseline_position_mismatch_entities += 1;
        }
        if inverse_position_mismatch {
            inverse_position_mismatch_entities += 1;
        }
    }
    println!(
        "Quantizacao/acumulacao baseline: divergencias_contato={} entidades_acumulador={} componentes_acumulador={} entidades_com_posicao_divergente={}",
        baseline_contact_quantization_mismatches,
        baseline_accumulator_mismatch_entities,
        baseline_accumulator_component_mismatches,
        baseline_position_mismatch_entities
    );
    println!(
        "Quantizacao/acumulacao inverseSqrt: divergencias_contato={} entidades_acumulador={} componentes_acumulador={} entidades_com_posicao_divergente={}",
        inverse_contact_quantization_mismatches,
        inverse_accumulator_mismatch_entities,
        inverse_accumulator_component_mismatches,
        inverse_position_mismatch_entities
    );
    println!(
        "Erro maximo posicao apos quantizacao baseline={:.9e} inverseSqrt={:.9e}",
        baseline_max_position_abs_error, inverse_max_position_abs_error
    );

    println!(
        "Snapshot: CPU antes da iteracao {}; contatos ativos direcionados: {}",
        snapshot.iteration,
        pairs.len()
    );
    for stage in 0..STAGES.len() {
        match first_mismatch[stage] {
            Some((contact, i, j, cpu_bits, gpu_bits, cpu, gpu, ulps)) => println!(
                "{}: divergencias={} max_ulp={} primeiro_contato={} par=({}, {}) CPU={:.9e} [0x{:08x}] GPU={:.9e} [0x{:08x}] delta_ulp={}",
                STAGES[stage],
                mismatch_counts[stage],
                max_ulp_distances[stage],
                contact,
                i,
                j,
                cpu,
                cpu_bits,
                gpu,
                gpu_bits,
                ulps
            ),
            None => println!(
                "{}: divergencias=0 max_ulp={}",
                STAGES[stage], max_ulp_distances[stage]
            ),
        }
    }
    // Rastreia os dois sentidos do contato apontado pela auditoria.
    for i in 0..pairs.len() {
        let pair = pairs[i].ij;
        if pair == [26488, 26758] || pair == [26758, 26488] {
            println!(
                "TARGET_CONTACT contact={} pair=({}, {})",
                i, pair[0], pair[1]
            );
            for stage in 0..STAGES.len() {
                let gpu_bits = gpu_values[i].bits[stage];
                let cpu_bits = cpu_values[i][stage].to_bits();
                let gpu_value = f32::from_bits(gpu_bits);
                println!(
                    "TARGET_STAGE {} CPU={:.10e} CPU_BITS=0x{:08x} GPU={:.10e} GPU_BITS=0x{:08x} ULP={}",
                    STAGES[stage],
                    cpu_values[i][stage],
                    cpu_bits,
                    gpu_value,
                    gpu_bits,
                    ulp_distance(cpu_values[i][stage], gpu_value)
                );
            }
        }
    }
    Ok(())
}
