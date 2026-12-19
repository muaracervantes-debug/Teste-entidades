use serde::Deserialize;
use std::{error::Error, fs::File, io::BufReader};
use wgpu::util::DeviceExt;

const D: f32 = 0.009;
const WG: u32 = 256;

#[derive(Deserialize)]
struct Snapshot {
    iteration: usize,
    positions: Vec<[f32; 2]>,
    offsets: Vec<u32>,
    neighbors: Vec<u32>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DivisionInput {
    values: [f32; 8],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DivisionOutput {
    bits: [u32; 16],
}

fn ordered_bits(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

fn ulp(a: f32, b: f32) -> u32 {
    ordered_bits(a).abs_diff(ordered_bits(b))
}

// Candidate only: reciprocal seed plus one/two residual corrections.
// Explicit temporaries keep the operation sequence visible for CPU/GPU comparison.
fn refined_div(a: f32, b: f32, refinements: usize) -> f32 {
    let reciprocal = 1.0f32 / b;
    let mut quotient = a * reciprocal;
    for _ in 0..refinements {
        let product = quotient * b;
        let residual = a - product;
        let correction = residual * reciprocal;
        quotient = quotient + correction;
    }
    quotient
}

fn main() {
    if let Err(error) = pollster::block_on(run()) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "gpu-overlap-csr-snapshot.json".to_string());
    let snapshot: Snapshot = serde_json::from_reader(BufReader::new(File::open(path)?))?;
    let n = snapshot.positions.len();
    if snapshot.offsets.len() != n + 1
        || snapshot.offsets.last().copied() != Some(snapshot.neighbors.len() as u32)
    {
        return Err("Snapshot CSR invalido: offsets/neighbors nao correspondem".into());
    }

    let mut inputs = Vec::with_capacity(snapshot.neighbors.len());
    for i in 0..n {
        let start = snapshot.offsets[i] as usize;
        let end = snapshot.offsets[i + 1] as usize;
        if start > end || end > snapshot.neighbors.len() {
            return Err(format!("Snapshot CSR invalido no agente {i}").into());
        }
        for &neighbor in &snapshot.neighbors[start..end] {
            let j = neighbor as usize;
            if j >= n {
                return Err(format!("Indice de vizinho invalido: {neighbor}").into());
            }
            let dx = snapshot.positions[i][0] - snapshot.positions[j][0];
            let dy = snapshot.positions[i][1] - snapshot.positions[j][1];
            let ds = dx * dx + dy * dy;
            if ds >= D * D {
                continue;
            }

            let mut estimate = f32::from_bits((ds.to_bits() >> 1) + 0x1fc0_0000);
            let initial_estimate = estimate;
            for _ in 0..5 {
                let quotient = ds / estimate;
                estimate = (estimate + quotient) * 0.5;
            }
            // Four isolated divisions, using CPU-frozen operands for both devices.
            inputs.push(DivisionInput {
                values: [
                    ds,
                    initial_estimate,
                    1.0,
                    initial_estimate,
                    dx,
                    estimate,
                    dy,
                    estimate,
                ],
            });
        }
    }

    if inputs.is_empty() {
        println!("DIVISION_PROBE iteration={} contacts=0", snapshot.iteration);
        return Ok(());
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await?;
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("division-determinism-probe"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })
        .await?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("division-candidate-comparison"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            struct Input { values: array<f32, 8> };
            struct Output { bits: array<u32, 16> };
            @group(0) @binding(0) var<storage, read> inputs: array<Input>;
            @group(0) @binding(1) var<storage, read_write> outputs: array<Output>;

            fn refined_div(a: f32, b: f32, refinements: u32) -> f32 {
                let reciprocal = 1.0 / b;
                var quotient = a * reciprocal;
                for (var k = 0u; k < refinements; k = k + 1u) {
                    let product = quotient * b;
                    let residual = a - product;
                    let correction = residual * reciprocal;
                    quotient = quotient + correction;
                }
                return quotient;
            }

            @compute @workgroup_size(256)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                let index = gid.x;
                if (index >= arrayLength(&inputs)) { return; }
                let v = inputs[index].values;
                var result: array<f32, 16>;
                for (var op = 0u; op < 4u; op = op + 1u) {
                    let a = v[op * 2u];
                    let b = v[op * 2u + 1u];
                    let base = op * 4u;
                    result[base] = a / b;
                    result[base + 1u] = a * (1.0 / b);
                    result[base + 2u] = refined_div(a, b, 1u);
                    result[base + 3u] = refined_div(a, b, 2u);
                }
                for (var k = 0u; k < 16u; k = k + 1u) {
                    outputs[index].bits[k] = bitcast<u32>(result[k]);
                }
            }
        "#
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("division-candidate-pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let input_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("frozen-division-inputs"),
        contents: bytemuck::cast_slice(&inputs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output_size = (inputs.len() * std::mem::size_of::<DivisionOutput>()) as u64;
    if output_size > device.limits().max_storage_buffer_binding_size as u64 {
        return Err(format!(
            "Output buffer de {} bytes excede limite de binding GPU",
            output_size
        )
        .into());
    }
    let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("division-candidate-output"),
        size: output_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("division-candidate-readback"),
        size: output_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("division-candidate-bind-group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output_buffer.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("division-candidate-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("division-candidate-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((inputs.len() as u32).div_ceil(WG), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback, 0, output_size);
    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    })?;
    receiver.recv()??;
    let mapped = slice.get_mapped_range()?;
    let gpu: &[DivisionOutput] = bytemuck::cast_slice(&mapped);
    let op_names = ["sqrt_quotient", "sqrt_reciprocal", "normal_x", "normal_y"];
    let method_names = ["native", "reciprocal_product", "refined_1", "refined_2"];
    let mut mismatch = [[0usize; 4]; 4];
    let mut max_ulp = [[0u32; 4]; 4];
    let mut worse_than_1ulp = [[0usize; 4]; 4];
    let mut total = 0usize;

    for (index, input) in inputs.iter().enumerate() {
        for op in 0..4 {
            let a = input.values[op * 2];
            let b = input.values[op * 2 + 1];
            let cpu = [
                a / b,
                a * (1.0f32 / b),
                refined_div(a, b, 1),
                refined_div(a, b, 2),
            ];
            for method in 0..4 {
                let gpu_value = f32::from_bits(gpu[index].bits[op * 4 + method]);
                let distance = ulp(cpu[method], gpu_value);
                if cpu[method].to_bits() != gpu_value.to_bits() {
                    mismatch[op][method] += 1;
                }
                max_ulp[op][method] = max_ulp[op][method].max(distance);
                if distance > 1 {
                    worse_than_1ulp[op][method] += 1;
                }
            }
        }
        total += 1;
    }
    drop(mapped);
    readback.unmap();

    println!(
        "DIVISION_PROBE iteration={} contacts={}",
        snapshot.iteration, total
    );
    for op in 0..4 {
        for method in 0..4 {
            println!(
                "DIVISION_CANDIDATE op={} method={} mismatches={} max_ulp={} over_1_ulp={}",
                op_names[op],
                method_names[method],
                mismatch[op][method],
                max_ulp[op][method],
                worse_than_1ulp[op][method]
            );
        }
    }
    Ok(())
}
