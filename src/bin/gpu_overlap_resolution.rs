use serde::Serialize;
use std::{
    collections::HashMap,
    error::Error,
    fs,
    path::PathBuf,
    sync::mpsc,
    time::{Duration, Instant},
};
use wgpu::util::DeviceExt;

const POPULATIONS: [usize; 4] = [1_000, 10_000, 50_000, 100_000];
const WARMUPS: usize = 1;
const REPETITIONS: usize = 5;
const ITERATIONS: usize = 8;
const WORKGROUP_SIZE: u32 = 256;
const CELL_SIZE: f32 = 0.009;
const HASH_SIZE: u32 = 131_072;
const BUCKET_CAPACITY: u32 = 32;
const MAX_CANDIDATES_PER_AGENT: usize = 72;
const RADIUS: f32 = 0.0045;
const RELAXATION: f32 = 0.8;
const FIXED_POINT_SCALE: f32 = 1_000_000.0;
const POSITION_TOLERANCE: f32 = 0.00002;

#[derive(Clone, Copy)]
struct Agent {
    position: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuPosition {
    value: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuPair {
    indices: [u32; 2],
}

#[derive(Serialize)]
struct Report {
    schema_version: u32,
    experiment: &'static str,
    methodology: &'static str,
    configuration: Configuration,
    hardware: Hardware,
    results: Vec<PopulationResult>,
}

#[derive(Serialize)]
struct Configuration {
    jacobi_iterations: usize,
    relaxation: f32,
    fixed_point_scale: f32,
    warmup_runs: usize,
    measured_repetitions: usize,
    position_tolerance: f32,
    contact_set: &'static str,
    timing_note: &'static str,
}

#[derive(Serialize)]
struct Hardware {
    adapter: String,
    backend: String,
    device_type: String,
    vendor_id: u32,
    device_id: u32,
}

#[derive(Serialize)]
struct PopulationResult {
    population: usize,
    initial_collision_pairs: usize,
    cpu_final_collision_pairs: usize,
    gpu_final_collision_pairs: usize,
    cpu_unresolved_pairs: usize,
    gpu_unresolved_pairs: usize,
    max_position_error: f32,
    validation_passed: bool,
    cpu_reference_ns: Vec<u128>,
    gpu_end_to_end_ns: Vec<u128>,
    cpu_median_ns: u128,
    gpu_median_ns: u128,
}

fn main() {
    if let Err(error) = pollster::block_on(run()) {
        eprintln!("GPU-3C overlap resolution falhou: {error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn Error>> {
    let output = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("gpu-overlap-resolution-results.json"));

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|error| format!("nao foi possivel selecionar adaptador GPU: {error}"))?;
    let info = adapter.get_info();
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu-overlap-resolution-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })
        .await
        .map_err(|error| format!("nao foi possivel criar device GPU: {error}"))?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("jacobi-positional-correction-shader"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
                struct Pair {
                    indices: vec2<u32>,
                };

                @group(0) @binding(0)
                var<storage, read_write> corrections: array<atomic<i32>>;

                @compute @workgroup_size(256)
                fn clear_corrections(@builtin(global_invocation_id) id: vec3<u32>) {
                    let index = id.x;
                    if (index < arrayLength(&corrections)) {
                        atomicStore(&corrections[index], 0);
                    }
                }

                @group(1) @binding(0)
                var<storage, read_write> positions: array<vec2<f32>>;
                @group(1) @binding(1)
                var<storage, read> pairs: array<Pair>;
                @group(1) @binding(2)
                var<storage, read_write> pair_corrections: array<atomic<i32>>;

                const DIAMETER: f32 = 0.009;
                const DIAMETER_SQUARED: f32 = DIAMETER * DIAMETER;
                const RELAXATION: f32 = 0.8;
                const SCALE: f32 = 1000000.0;

                fn quantize(value: f32) -> i32 {
                    let scaled = value * SCALE;
                    let magnitude = floor(abs(scaled) + 0.5);
                    if (scaled < 0.0) {
                        return -i32(magnitude);
                    }
                    return i32(magnitude);
                }

                @compute @workgroup_size(256)
                fn accumulate_pair_corrections(@builtin(global_invocation_id) id: vec3<u32>) {
                    let pair_index = id.x;
                    if (pair_index >= arrayLength(&pairs)) { return; }

                    let pair = pairs[pair_index].indices;
                    let a = pair.x;
                    let b = pair.y;
                    let delta = positions[a] - positions[b];
                    let distance_squared = dot(delta, delta);
                    if (distance_squared >= DIAMETER_SQUARED) { return; }

                    var normal: vec2<f32>;
                    if (distance_squared > 0.000000000001) {
                        normal = delta / sqrt(distance_squared);
                    } else if (((a + b) & 1u) == 0u) {
                        normal = vec2<f32>(1.0, 0.0);
                    } else {
                        normal = vec2<f32>(0.0, 1.0);
                    }

                    let penetration = DIAMETER - sqrt(distance_squared);
                    let correction = normal * (penetration * 0.5 * RELAXATION);
                    let qx = quantize(correction.x);
                    let qy = quantize(correction.y);
                    atomicAdd(&pair_corrections[a * 2u], qx);
                    atomicAdd(&pair_corrections[a * 2u + 1u], qy);
                    atomicAdd(&pair_corrections[b * 2u], -qx);
                    atomicAdd(&pair_corrections[b * 2u + 1u], -qy);
                }

                @group(2) @binding(0)
                var<storage, read_write> apply_positions: array<vec2<f32>>;
                @group(2) @binding(1)
                var<storage, read> apply_corrections: array<atomic<i32>>;

                @compute @workgroup_size(256)
                fn apply_corrections(@builtin(global_invocation_id) id: vec3<u32>) {
                    let index = id.x;
                    if (index >= arrayLength(&apply_positions)) { return; }
                    let x = f32(atomicLoad(&apply_corrections[index * 2u])) / SCALE;
                    let y = f32(atomicLoad(&apply_corrections[index * 2u + 1u])) / SCALE;
                    apply_positions[index] = apply_positions[index] + vec2<f32>(x, y);
                }
            "#
            .into(),
        ),
    });

    let clear_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("jacobi-clear-corrections"),
        layout: None,
        module: &shader,
        entry_point: Some("clear_corrections"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let accumulate_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("jacobi-accumulate-pair-corrections"),
        layout: None,
        module: &shader,
        entry_point: Some("accumulate_pair_corrections"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let apply_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("jacobi-apply-corrections"),
        layout: None,
        module: &shader,
        entry_point: Some("apply_corrections"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let mut results = Vec::new();
    for population in POPULATIONS {
        println!("Populacao: {population}");
        let initial_agents = make_agents(population);
        let initial_positions: Vec<[f32; 2]> =
            initial_agents.iter().map(|agent| agent.position).collect();
        let contacts = cpu_initial_contacts(&initial_agents);
        let gpu_pairs: Vec<GpuPair> = contacts
            .iter()
            .map(|&(a, b)| GpuPair { indices: [a, b] })
            .collect();
        let cpu_positions_buffer = initial_positions.clone();
        let cpu_contacts = contacts.clone();

        let position_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("jacobi-agent-positions"),
            contents: bytemuck::cast_slice(
                &initial_positions
                    .iter()
                    .copied()
                    .map(|value| GpuPosition { value })
                    .collect::<Vec<_>>(),
            ),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let pair_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("jacobi-contact-pairs"),
            contents: bytemuck::cast_slice(&gpu_pairs),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let correction_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("jacobi-accumulated-corrections"),
            size: (population as u64) * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("jacobi-position-readback"),
            size: (population as u64) * 8,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let clear_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jacobi-clear-bind-group"),
            layout: &clear_pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: correction_buffer.as_entire_binding(),
            }],
        });
        let accumulate_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jacobi-accumulate-bind-group"),
            layout: &accumulate_pipeline.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: position_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pair_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: correction_buffer.as_entire_binding(),
                },
            ],
        });
        let apply_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jacobi-apply-bind-group"),
            layout: &apply_pipeline.get_bind_group_layout(2),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: position_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: correction_buffer.as_entire_binding(),
                },
            ],
        });

        let mut cpu_times = Vec::with_capacity(REPETITIONS);
        let mut gpu_times = Vec::with_capacity(REPETITIONS);
        let mut final_gpu_positions = Vec::new();
        for run_index in 0..(WARMUPS + REPETITIONS) {
            let cpu_start = Instant::now();
            let cpu_positions = solve_jacobi_cpu(&cpu_positions_buffer, &cpu_contacts);
            let cpu_elapsed = cpu_start.elapsed().as_nanos();

            let gpu_start = Instant::now();
            queue.write_buffer(
                &position_buffer,
                0,
                bytemuck::cast_slice(
                    &initial_positions
                        .iter()
                        .copied()
                        .map(|value| GpuPosition { value })
                        .collect::<Vec<_>>(),
                ),
            );
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("jacobi-resolution-encoder"),
            });
            for _ in 0..ITERATIONS {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("jacobi-clear-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&clear_pipeline);
                    pass.set_bind_group(0, &clear_bind_group, &[]);
                    pass.dispatch_workgroups(
                        (population as u32 * 2).div_ceil(WORKGROUP_SIZE),
                        1,
                        1,
                    );
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("jacobi-accumulate-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&accumulate_pipeline);
                    pass.set_bind_group(1, &accumulate_bind_group, &[]);
                    pass.dispatch_workgroups(
                        (contacts.len() as u32).div_ceil(WORKGROUP_SIZE).max(1),
                        1,
                        1,
                    );
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("jacobi-apply-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&apply_pipeline);
                    pass.set_bind_group(2, &apply_bind_group, &[]);
                    pass.dispatch_workgroups((population as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
                }
            }
            encoder.copy_buffer_to_buffer(
                &position_buffer,
                0,
                &readback,
                0,
                (population as u64) * 8,
            );
            let submission = queue.submit([encoder.finish()]);
            let mapped = map_readback(&device, &readback, submission)?;
            let gpu_elapsed = gpu_start.elapsed().as_nanos();
            let mut current_positions = Vec::with_capacity(population);
            for chunk in mapped.chunks_exact(8) {
                let x = f32::from_le_bytes(chunk[0..4].try_into()?);
                let y = f32::from_le_bytes(chunk[4..8].try_into()?);
                current_positions.push([x, y]);
            }
            drop(mapped);
            readback.unmap();

            if run_index >= WARMUPS {
                cpu_times.push(cpu_elapsed);
                gpu_times.push(gpu_elapsed);
                final_gpu_positions = current_positions;
                let cpu_unresolved = count_overlaps(&cpu_positions, &cpu_contacts);
                let gpu_unresolved = count_overlaps(&final_gpu_positions, &cpu_contacts);
                let max_error = max_position_error(&cpu_positions, &final_gpu_positions);
                let validation_passed =
                    max_error <= POSITION_TOLERANCE && cpu_unresolved == gpu_unresolved;
                println!(
                    "  contatos iniciais: {} | nao resolvidos CPU/GPU: {}/{} | erro maximo: {:.8} | validacao: {}",
                    contacts.len(),
                    cpu_unresolved,
                    gpu_unresolved,
                    max_error,
                    if validation_passed { "OK" } else { "FALHOU" }
                );
                if !validation_passed {
                    return Err(format!("Jacobi GPU divergiu da referencia CPU em {population} entidades (erro {max_error})").into());
                }
            }
        }

        let cpu_final = solve_jacobi_cpu(&cpu_positions_buffer, &cpu_contacts);
        let cpu_unresolved = count_overlaps(&cpu_final, &cpu_contacts);
        let gpu_unresolved = count_overlaps(&final_gpu_positions, &cpu_contacts);
        let max_error = max_position_error(&cpu_final, &final_gpu_positions);
        results.push(PopulationResult {
            population,
            initial_collision_pairs: contacts.len(),
            cpu_final_collision_pairs: cpu_unresolved,
            gpu_final_collision_pairs: gpu_unresolved,
            cpu_unresolved_pairs: cpu_unresolved,
            gpu_unresolved_pairs: gpu_unresolved,
            max_position_error: max_error,
            validation_passed: max_error <= POSITION_TOLERANCE && cpu_unresolved == gpu_unresolved,
            cpu_reference_ns: cpu_times.clone(),
            gpu_end_to_end_ns: gpu_times.clone(),
            cpu_median_ns: median(&cpu_times),
            gpu_median_ns: median(&gpu_times),
        });
    }

    let report = Report {
        schema_version: 1,
        experiment: "GPU-3C: Jacobi-style Positional Correction",
        methodology: "A lista de contatos iniciais e gerada pela referencia CPU Spatial Hash + Circle-Circle para isolar a etapa de overlap resolution. Em cada iteracao, cada contato calcula uma correcao a partir do mesmo snapshot; correcoes quantizadas em ponto fixo sao acumuladas atomicamente por entidade e aplicadas em um dispatch separado. CPU e GPU usam a mesma lista fixa de contatos e oito iteracoes.",
        configuration: Configuration {
            jacobi_iterations: ITERATIONS,
            relaxation: RELAXATION,
            fixed_point_scale: FIXED_POINT_SCALE,
            warmup_runs: WARMUPS,
            measured_repetitions: REPETITIONS,
            position_tolerance: POSITION_TOLERANCE,
            contact_set: "fixed initial contact set; broadphase/narrow phase are intentionally outside this isolated stage",
            timing_note: "GPU end-to-end includes position upload, eight Jacobi iterations (clear, pair accumulation, apply) and readback. CPU measures the matching eight-iteration solver. GPU timestamps are not enabled.",
        },
        hardware: Hardware {
            adapter: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            vendor_id: info.vendor,
            device_id: info.device,
        },
        results,
    };
    fs::write(&output, serde_json::to_string_pretty(&report)?)?;
    println!("JSON salvo em: {}", output.display());
    println!("GPU-3C concluido.");
    Ok(())
}

fn make_agents(count: usize) -> Vec<Agent> {
    (0..count)
        .map(|index| {
            let i = index as u32;
            let x = ((i.wrapping_mul(37) % 10_007) as f32 / 10_007.0) * 1.9 - 0.95;
            let y = ((i.wrapping_mul(91).wrapping_add(17) % 8_191) as f32 / 8_191.0) * 1.9 - 0.95;
            Agent { position: [x, y] }
        })
        .collect()
}

fn cpu_initial_contacts(agents: &[Agent]) -> Vec<(u32, u32)> {
    let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
    for (index, agent) in agents.iter().enumerate() {
        let cell = (
            (agent.position[0] / CELL_SIZE).floor() as i32,
            (agent.position[1] / CELL_SIZE).floor() as i32,
        );
        cells.entry(cell).or_default().push(index as u32);
    }
    let diameter_squared = (RADIUS * 2.0).powi(2);
    let mut contacts = Vec::new();
    for (index, agent) in agents.iter().enumerate() {
        let cx = (agent.position[0] / CELL_SIZE).floor() as i32;
        let cy = (agent.position[1] / CELL_SIZE).floor() as i32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(others) = cells.get(&(cx + dx, cy + dy)) {
                    for &other in others {
                        if other <= index as u32 {
                            continue;
                        }
                        let b = agents[other as usize].position;
                        let delta = [agent.position[0] - b[0], agent.position[1] - b[1]];
                        if delta[0] * delta[0] + delta[1] * delta[1] < diameter_squared {
                            contacts.push((index as u32, other));
                        }
                    }
                }
            }
        }
    }
    contacts
}

fn solve_jacobi_cpu(initial: &[[f32; 2]], contacts: &[(u32, u32)]) -> Vec<[f32; 2]> {
    let mut positions = initial.to_vec();
    let mut corrections = vec![[0i64; 2]; positions.len()];
    let diameter = RADIUS * 2.0;
    for _ in 0..ITERATIONS {
        corrections.fill([0, 0]);
        for &(a, b) in contacts {
            let pa = positions[a as usize];
            let pb = positions[b as usize];
            let delta = [pa[0] - pb[0], pa[1] - pb[1]];
            let distance_squared = delta[0] * delta[0] + delta[1] * delta[1];
            if distance_squared >= diameter * diameter {
                continue;
            }
            let distance = distance_squared.sqrt();
            let normal = if distance_squared > 1.0e-12 {
                [delta[0] / distance, delta[1] / distance]
            } else if (a + b) % 2 == 0 {
                [1.0, 0.0]
            } else {
                [0.0, 1.0]
            };
            let penetration = diameter - distance;
            let correction = [
                normal[0] * penetration * 0.5 * RELAXATION,
                normal[1] * penetration * 0.5 * RELAXATION,
            ];
            let qx = (correction[0] * FIXED_POINT_SCALE).round() as i64;
            let qy = (correction[1] * FIXED_POINT_SCALE).round() as i64;
            corrections[a as usize][0] += qx;
            corrections[a as usize][1] += qy;
            corrections[b as usize][0] -= qx;
            corrections[b as usize][1] -= qy;
        }
        for (position, correction) in positions.iter_mut().zip(&corrections) {
            position[0] += correction[0] as f32 / FIXED_POINT_SCALE;
            position[1] += correction[1] as f32 / FIXED_POINT_SCALE;
        }
    }
    positions
}

fn count_overlaps(positions: &[[f32; 2]], contacts: &[(u32, u32)]) -> usize {
    let diameter_squared = (RADIUS * 2.0).powi(2);
    contacts
        .iter()
        .filter(|&&(a, b)| {
            let dx = positions[a as usize][0] - positions[b as usize][0];
            let dy = positions[a as usize][1] - positions[b as usize][1];
            dx * dx + dy * dy < diameter_squared
        })
        .count()
}

fn max_position_error(a: &[[f32; 2]], b: &[[f32; 2]]) -> f32 {
    a.iter().zip(b).fold(0.0f32, |maximum, (left, right)| {
        maximum
            .max((left[0] - right[0]).abs())
            .max((left[1] - right[1]).abs())
    })
}

fn median(values: &[u128]) -> u128 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

fn map_readback<'a>(
    device: &'a wgpu::Device,
    buffer: &'a wgpu::Buffer,
    submission: Option<wgpu::SubmissionIndex>,
) -> Result<wgpu::BufferView, Box<dyn Error>> {
    let slice = buffer.slice(..);
    let (sender, receiver) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device.poll(wgpu::PollType::Wait {
        submission_index: submission,
        timeout: Some(Duration::from_secs(120)),
    })?;
    receiver.recv_timeout(Duration::from_secs(120))??;
    Ok(slice.get_mapped_range()?)
}
