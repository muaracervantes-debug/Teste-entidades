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
const FIXED_POINT_INV_SCALE: f32 = 0.000001;
const QUANTIZATION_TIE_EPSILON: f32 = 0.001;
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

#[derive(Serialize)]
struct DebugReport {
    schema_version: u32,
    experiment: &'static str,
    population: usize,
    hardware_adapter: String,
    hardware_backend: String,
    methodology: &'static str,
    configuration: DebugConfiguration,
    iterations: Vec<DebugIteration>,
}

#[derive(Serialize)]
struct DebugConfiguration {
    jacobi_iterations: usize,
    relaxation: f32,
    fixed_point_scale: f32,
    position_tolerance: f32,
    contact_count: usize,
    neighbor_count: usize,
}

#[derive(Serialize)]
struct DebugIteration {
    iteration: usize,
    max_position_error: f32,
    mean_position_error: f32,
    entities_above_tolerance: usize,
    unresolved_pairs_cpu: usize,
    unresolved_pairs_gpu: usize,
    max_correction_cpu: f32,
    max_correction_gpu: f32,
    max_correction_error: f32,
    first_divergent_entity: Option<DebugEntity>,
    top_divergent_entities: Vec<DebugEntity>,
}

#[derive(Clone, Serialize)]
struct DebugEntity {
    index: usize,
    position_cpu: [f32; 2],
    position_gpu: [f32; 2],
    correction_cpu: [f32; 2],
    correction_gpu: [f32; 2],
    position_error: f32,
    correction_error: f32,
}

struct JacobiTraceStep {
    positions: Vec<[f32; 2]>,
    corrections: Vec<[f32; 2]>,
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
    max_error_pair_cpu_vs_agent_cpu: f32,
    max_error_agent_cpu_vs_gpu: f32,
    validation_passed: bool,
    cpu_reference_ns: Vec<u128>,
    gpu_end_to_end_ns: Vec<u128>,
    cpu_median_ns: u128,
    gpu_median_ns: u128,
}

fn quantize_fixed(value: f32) -> i64 {
    let scaled = (value * FIXED_POINT_SCALE).abs();
    let lower = scaled.floor();
    let fraction = scaled - lower;
    let rounded = if (fraction - 0.5).abs() <= QUANTIZATION_TIE_EPSILON {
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
                @group(1) @binding(0)
                var<storage, read> positions: array<vec2<f32>>;
                @group(1) @binding(1)
                var<storage, read> neighbor_offsets: array<u32>;
                @group(1) @binding(2)
                var<storage, read> neighbors: array<u32>;
                @group(1) @binding(3)
                var<storage, read_write> corrections: array<vec2<i32>>;

                const DIAMETER: f32 = 0.009;
                const DIAMETER_SQUARED: f32 = DIAMETER * DIAMETER;
                const RELAXATION: f32 = 0.8;
                const SCALE: f32 = 1000000.0;
                const INV_SCALE: f32 = 0.000001;

                fn quantize(value: f32) -> i32 {
                    let scaled = value * SCALE;
                    let magnitude_value = abs(scaled);
                    let lower = floor(magnitude_value);
                    let fraction = magnitude_value - lower;
                    let magnitude = select(
                        floor(magnitude_value + 0.5),
                        lower,
                        abs(fraction - 0.5) <= 0.001
                    );
                    if (scaled < 0.0) {
                        return -i32(magnitude);
                    }
                    return i32(magnitude);
                }

                @compute @workgroup_size(256)
                fn accumulate_agent_correction(
                    @builtin(global_invocation_id) id: vec3<u32>
                ) {
                    let index = id.x;
                    if (index >= arrayLength(&positions)) { return; }

                    var total = vec2<i32>(0, 0);
                    let start = neighbor_offsets[index];
                    let end = neighbor_offsets[index + 1u];

                    for (var cursor = start; cursor < end; cursor = cursor + 1u) {
                        let other = neighbors[cursor];
                        let delta = positions[index] - positions[other];
                        // Keep the operation sequence aligned with the Rust reference:
                        // two explicit component products, one addition, then one sqrt.
                        let distance_squared = delta.x * delta.x + delta.y * delta.y;
                        if (distance_squared >= DIAMETER_SQUARED) {
                            continue;
                        }
                        let distance = sqrt(distance_squared);

                        var normal: vec2<f32>;
                        if (distance_squared > 0.000000000001) {
                            normal = vec2<f32>(delta.x / distance, delta.y / distance);
                        } else {
                            let axis = ((index + other) & 1u) == 0u;
                            let direction = select(-1.0, 1.0, index < other);
                            if (axis) {
                                normal = vec2<f32>(direction, 0.0);
                            } else {
                                normal = vec2<f32>(0.0, direction);
                            }
                        }

                        let penetration = DIAMETER - distance;
                        let correction = (normal * penetration) * 0.5 * RELAXATION;
                        total = total + vec2<i32>(
                            quantize(correction.x),
                            quantize(correction.y)
                        );
                    }

                    corrections[index] = total;
                }

                @group(2) @binding(0)
                var<storage, read_write> apply_positions: array<vec2<f32>>;
                @group(2) @binding(1)
                var<storage, read> correction_values: array<vec2<i32>>;
                @group(2) @binding(2)
                var<storage, read_write> rounded_corrections: array<vec2<f32>>;

                // Materialize the f32 conversion before position addition. A separate
                // dispatch prevents contraction of conversion/scaling with the add.
                @compute @workgroup_size(256)
                fn convert_corrections(@builtin(global_invocation_id) id: vec3<u32>) {
                    let index = id.x;
                    if (index >= arrayLength(&rounded_corrections)) { return; }
                    rounded_corrections[index] = vec2<f32>(correction_values[index]) * INV_SCALE;
                }

                @compute @workgroup_size(256)
                fn apply_corrections(@builtin(global_invocation_id) id: vec3<u32>) {
                    let index = id.x;
                    if (index >= arrayLength(&apply_positions)) { return; }
                    apply_positions[index] = apply_positions[index] + rounded_corrections[index];
                }
            "#
            .into(),
        ),
    });

    let accumulate_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("jacobi-accumulate-agent-corrections"),
        layout: None,
        module: &shader,
        entry_point: Some("accumulate_agent_correction"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let convert_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("jacobi-convert-corrections"),
        layout: None,
        module: &shader,
        entry_point: Some("convert_corrections"),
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
        let (neighbor_offsets, neighbor_indices) = build_adjacency(population, &contacts);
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
        let neighbor_offsets_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("jacobi-neighbor-offsets"),
                contents: bytemuck::cast_slice(&neighbor_offsets),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let neighbors_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("jacobi-neighbor-indices"),
            contents: bytemuck::cast_slice(&neighbor_indices),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let correction_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("jacobi-accumulated-corrections"),
            size: (population as u64) * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let rounded_correction_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("jacobi-rounded-f32-corrections"),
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
                    resource: neighbor_offsets_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: neighbors_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: correction_buffer.as_entire_binding(),
                },
            ],
        });
        let convert_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jacobi-convert-bind-group"),
            layout: &convert_pipeline.get_bind_group_layout(2),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: correction_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: rounded_correction_buffer.as_entire_binding(),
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
                    binding: 2,
                    resource: rounded_correction_buffer.as_entire_binding(),
                },
            ],
        });

        let mut cpu_times = Vec::with_capacity(REPETITIONS);
        let mut gpu_times = Vec::with_capacity(REPETITIONS);
        let mut final_gpu_positions = Vec::new();
        for run_index in 0..(WARMUPS + REPETITIONS) {
            let pair_cpu_positions = solve_jacobi_cpu(&cpu_positions_buffer, &cpu_contacts);
            let cpu_start = Instant::now();
            let cpu_positions = solve_jacobi_cpu_per_agent(
                &cpu_positions_buffer,
                &neighbor_offsets,
                &neighbor_indices,
            );
            let cpu_elapsed = cpu_start.elapsed().as_nanos();
            let pair_vs_agent_error = max_position_error(&pair_cpu_positions, &cpu_positions);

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
                        label: Some("jacobi-accumulate-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&accumulate_pipeline);
                    pass.set_bind_group(1, &accumulate_bind_group, &[]);
                    pass.dispatch_workgroups((population as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("jacobi-convert-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&convert_pipeline);
                    pass.set_bind_group(2, &convert_bind_group, &[]);
                    pass.dispatch_workgroups((population as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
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
                    "  contatos: {} | pares nao resolvidos CPU-par/CPU-agente/GPU: {}/{}/{} | erro par-agente: {:.8} | erro agente-GPU: {:.8} | validacao: {}",
                    contacts.len(),
                    count_overlaps(&pair_cpu_positions, &cpu_contacts),
                    cpu_unresolved,
                    gpu_unresolved,
                    pair_vs_agent_error,
                    max_error,
                    if validation_passed { "OK" } else { "FALHOU" }
                );
                if !validation_passed {
                    let debug_output = std::env::args()
                        .nth(2)
                        .map(PathBuf::from)
                        .unwrap_or_else(|| PathBuf::from("gpu-overlap-resolution-debug.json"));
                    let cpu_trace = solve_jacobi_cpu_per_agent_trace(
                        &initial_positions,
                        &neighbor_offsets,
                        &neighbor_indices,
                    );
                    let gpu_trace = run_gpu_diagnostic(
                        &device,
                        &queue,
                        &initial_positions,
                        &neighbor_offsets_buffer,
                        &neighbors_buffer,
                        &accumulate_pipeline,
                        &convert_pipeline,
                        &apply_pipeline,
                    )?;
                    let debug_report = build_debug_report(
                        population,
                        &info.name,
                        format!("{:?}", info.backend),
                        &contacts,
                        neighbor_indices.len(),
                        &cpu_trace,
                        &gpu_trace,
                    );
                    fs::write(&debug_output, serde_json::to_string_pretty(&debug_report)?)?;
                    println!("Diagnostico detalhado salvo em: {}", debug_output.display());
                    return Err(format!(
                        "Jacobi GPU divergiu da referencia CPU em {population} entidades (erro {max_error}); consulte o arquivo de diagnostico"
                    ).into());
                }
            }
        }

        let pair_cpu_final = solve_jacobi_cpu(&cpu_positions_buffer, &cpu_contacts);
        let cpu_final =
            solve_jacobi_cpu_per_agent(&cpu_positions_buffer, &neighbor_offsets, &neighbor_indices);
        let pair_vs_agent_error = max_position_error(&pair_cpu_final, &cpu_final);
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
            max_error_pair_cpu_vs_agent_cpu: pair_vs_agent_error,
            max_error_agent_cpu_vs_gpu: max_error,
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
        methodology: "A lista fixa de contatos e convertida em CSR. Sao comparadas duas referencias CPU: acumulacao por pares e acumulacao independente por entidade; a GPU tambem acumula por entidade. CPU e GPU usam as mesmas vizinhancas, quantizacao em ponto fixo e oito iteracoes Jacobi.",
        configuration: Configuration {
            jacobi_iterations: ITERATIONS,
            relaxation: RELAXATION,
            fixed_point_scale: FIXED_POINT_SCALE,
            warmup_runs: WARMUPS,
            measured_repetitions: REPETITIONS,
            position_tolerance: POSITION_TOLERANCE,
            contact_set: "fixed initial contact set; broadphase/narrow phase are intentionally outside this isolated stage",
            timing_note: "CPU reference timing measures the per-agent CSR solver. Diagnostic max_error_pair_cpu_vs_agent_cpu compares the pair-wise CPU reference with per-agent CPU; max_error_agent_cpu_vs_gpu compares per-agent CPU with GPU. GPU end-to-end includes position upload, eight Jacobi iterations and readback; GPU timestamps are not enabled.",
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

fn build_adjacency(population: usize, contacts: &[(u32, u32)]) -> (Vec<u32>, Vec<u32>) {
    let mut adjacency = vec![Vec::new(); population];
    for &(a, b) in contacts {
        adjacency[a as usize].push(b);
        adjacency[b as usize].push(a);
    }

    let mut offsets = Vec::with_capacity(population + 1);
    let mut neighbors = Vec::with_capacity(contacts.len() * 2);
    offsets.push(0);
    for adjacent in adjacency {
        neighbors.extend(adjacent);
        offsets.push(neighbors.len() as u32);
    }
    (offsets, neighbors)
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
            let qx = quantize_fixed(correction[0]);
            let qy = quantize_fixed(correction[1]);
            corrections[a as usize][0] += qx;
            corrections[a as usize][1] += qy;
            corrections[b as usize][0] -= qx;
            corrections[b as usize][1] -= qy;
        }
        for (position, correction) in positions.iter_mut().zip(&corrections) {
            position[0] += correction[0] as f32 * FIXED_POINT_INV_SCALE;
            position[1] += correction[1] as f32 * FIXED_POINT_INV_SCALE;
        }
    }
    positions
}

fn solve_jacobi_cpu_per_agent_trace(
    initial: &[[f32; 2]],
    neighbor_offsets: &[u32],
    neighbors: &[u32],
) -> Vec<JacobiTraceStep> {
    let mut positions = initial.to_vec();
    let mut trace = Vec::with_capacity(ITERATIONS);
    let diameter = RADIUS * 2.0;

    for _ in 0..ITERATIONS {
        let mut corrections = vec![[0i64; 2]; positions.len()];
        for index in 0..positions.len() {
            let mut total = [0i64; 2];
            for &other in
                &neighbors[neighbor_offsets[index] as usize..neighbor_offsets[index + 1] as usize]
            {
                let delta = [
                    positions[index][0] - positions[other as usize][0],
                    positions[index][1] - positions[other as usize][1],
                ];
                let distance_squared = delta[0] * delta[0] + delta[1] * delta[1];
                if distance_squared >= diameter * diameter {
                    continue;
                }
                let distance = distance_squared.sqrt();
                let axis_is_x = (index as u32 + other) % 2 == 0;
                let normal = if distance_squared > 1.0e-12 {
                    [delta[0] / distance, delta[1] / distance]
                } else if axis_is_x {
                    [if (index as u32) < other { 1.0 } else { -1.0 }, 0.0]
                } else {
                    [0.0, if (index as u32) < other { 1.0 } else { -1.0 }]
                };
                let penetration = diameter - distance;
                let correction = [
                    normal[0] * penetration * 0.5 * RELAXATION,
                    normal[1] * penetration * 0.5 * RELAXATION,
                ];
                total[0] += quantize_fixed(correction[0]);
                total[1] += quantize_fixed(correction[1]);
            }
            corrections[index] = total;
        }

        let corrections_f32: Vec<[f32; 2]> = corrections
            .iter()
            .map(|value| {
                [
                    value[0] as f32 * FIXED_POINT_INV_SCALE,
                    value[1] as f32 * FIXED_POINT_INV_SCALE,
                ]
            })
            .collect();
        for (position, correction) in positions.iter_mut().zip(&corrections) {
            position[0] += correction[0] as f32 * FIXED_POINT_INV_SCALE;
            position[1] += correction[1] as f32 * FIXED_POINT_INV_SCALE;
        }
        trace.push(JacobiTraceStep {
            positions: positions.clone(),
            corrections: corrections_f32,
        });
    }
    trace
}

fn run_gpu_diagnostic(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    initial_positions: &[[f32; 2]],
    neighbor_offsets_buffer: &wgpu::Buffer,
    neighbors_buffer: &wgpu::Buffer,
    accumulate_pipeline: &wgpu::ComputePipeline,
    convert_pipeline: &wgpu::ComputePipeline,
    apply_pipeline: &wgpu::ComputePipeline,
) -> Result<Vec<JacobiTraceStep>, Box<dyn Error>> {
    let population = initial_positions.len();
    let gpu_positions: Vec<GpuPosition> = initial_positions
        .iter()
        .copied()
        .map(|value| GpuPosition { value })
        .collect();
    let position_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("jacobi-debug-positions"),
        contents: bytemuck::cast_slice(&gpu_positions),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let correction_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("jacobi-debug-corrections"),
        size: population as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let rounded_correction_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("jacobi-debug-rounded-corrections"),
        size: population as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let correction_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("jacobi-debug-correction-readback"),
        size: population as u64 * 8,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let position_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("jacobi-debug-position-readback"),
        size: population as u64 * 8,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let accumulate_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("jacobi-debug-accumulate-bind-group"),
        layout: &accumulate_pipeline.get_bind_group_layout(1),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: position_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: neighbor_offsets_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: neighbors_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: correction_buffer.as_entire_binding(),
            },
        ],
    });
    let convert_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("jacobi-debug-convert-bind-group"),
        layout: &convert_pipeline.get_bind_group_layout(2),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 1,
                resource: correction_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: rounded_correction_buffer.as_entire_binding(),
            },
        ],
    });
    let apply_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("jacobi-debug-apply-bind-group"),
        layout: &apply_pipeline.get_bind_group_layout(2),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: position_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: rounded_correction_buffer.as_entire_binding(),
            },
        ],
    });

    let mut trace = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("jacobi-debug-iteration-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("jacobi-debug-accumulate-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(accumulate_pipeline);
            pass.set_bind_group(1, &accumulate_bind_group, &[]);
            pass.dispatch_workgroups((population as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &correction_buffer,
            0,
            &correction_readback,
            0,
            population as u64 * 8,
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("jacobi-debug-convert-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(convert_pipeline);
            pass.set_bind_group(2, &convert_bind_group, &[]);
            pass.dispatch_workgroups((population as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("jacobi-debug-apply-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(apply_pipeline);
            pass.set_bind_group(2, &apply_bind_group, &[]);
            pass.dispatch_workgroups((population as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &position_buffer,
            0,
            &position_readback,
            0,
            population as u64 * 8,
        );
        let submission = queue.submit([encoder.finish()]);

        let correction_bytes = {
            let mapped = map_readback(device, &correction_readback, submission)?;
            let bytes = mapped.to_vec();
            drop(mapped);
            correction_readback.unmap();
            bytes
        };
        let position_bytes = {
            let mapped = map_readback(device, &position_readback, None)?;
            let bytes = mapped.to_vec();
            drop(mapped);
            position_readback.unmap();
            bytes
        };
        let mut corrections = Vec::with_capacity(population);
        for chunk in correction_bytes.chunks_exact(8) {
            let x = i32::from_le_bytes(chunk[0..4].try_into()?);
            let y = i32::from_le_bytes(chunk[4..8].try_into()?);
            corrections.push([
                x as f32 * FIXED_POINT_INV_SCALE,
                y as f32 * FIXED_POINT_INV_SCALE,
            ]);
        }
        let mut positions = Vec::with_capacity(population);
        for chunk in position_bytes.chunks_exact(8) {
            let x = f32::from_le_bytes(chunk[0..4].try_into()?);
            let y = f32::from_le_bytes(chunk[4..8].try_into()?);
            positions.push([x, y]);
        }
        trace.push(JacobiTraceStep {
            positions,
            corrections,
        });
    }
    Ok(trace)
}

fn build_debug_report(
    population: usize,
    adapter: &str,
    backend: String,
    contacts: &[(u32, u32)],
    neighbor_count: usize,
    cpu_trace: &[JacobiTraceStep],
    gpu_trace: &[JacobiTraceStep],
) -> DebugReport {
    let mut iterations = Vec::with_capacity(cpu_trace.len());
    for (iteration_index, (cpu, gpu)) in cpu_trace.iter().zip(gpu_trace).enumerate() {
        let mut errors = Vec::with_capacity(population);
        let mut max_correction_cpu = 0.0f32;
        let mut max_correction_gpu = 0.0f32;
        let mut max_correction_error = 0.0f32;
        for index in 0..population {
            let position_error = (cpu.positions[index][0] - gpu.positions[index][0])
                .abs()
                .max((cpu.positions[index][1] - gpu.positions[index][1]).abs());
            let correction_error = (cpu.corrections[index][0] - gpu.corrections[index][0])
                .abs()
                .max((cpu.corrections[index][1] - gpu.corrections[index][1]).abs());
            max_correction_cpu = max_correction_cpu.max(
                cpu.corrections[index][0]
                    .abs()
                    .max(cpu.corrections[index][1].abs()),
            );
            max_correction_gpu = max_correction_gpu.max(
                gpu.corrections[index][0]
                    .abs()
                    .max(gpu.corrections[index][1].abs()),
            );
            max_correction_error = max_correction_error.max(correction_error);
            errors.push(DebugEntity {
                index,
                position_cpu: cpu.positions[index],
                position_gpu: gpu.positions[index],
                correction_cpu: cpu.corrections[index],
                correction_gpu: gpu.corrections[index],
                position_error,
                correction_error,
            });
        }
        let max_position_error = errors.iter().fold(0.0f32, |m, e| m.max(e.position_error));
        let mean_position_error =
            errors.iter().map(|e| e.position_error).sum::<f32>() / population.max(1) as f32;
        let entities_above_tolerance = errors
            .iter()
            .filter(|e| e.position_error > POSITION_TOLERANCE)
            .count();
        let first_divergent_entity = errors
            .iter()
            .find(|e| e.position_error > POSITION_TOLERANCE)
            .cloned();
        errors.sort_by(|a, b| b.position_error.total_cmp(&a.position_error));
        let top_divergent_entities = errors
            .into_iter()
            .filter(|e| e.position_error > POSITION_TOLERANCE)
            .take(20)
            .collect();
        iterations.push(DebugIteration {
            iteration: iteration_index + 1,
            max_position_error,
            mean_position_error,
            entities_above_tolerance,
            unresolved_pairs_cpu: count_overlaps(&cpu.positions, contacts),
            unresolved_pairs_gpu: count_overlaps(&gpu.positions, contacts),
            max_correction_cpu,
            max_correction_gpu,
            max_correction_error,
            first_divergent_entity,
            top_divergent_entities,
        });
    }

    DebugReport {
        schema_version: 1,
        experiment: "GPU-3C Jacobi per-iteration diagnostic",
        population,
        hardware_adapter: adapter.to_owned(),
        hardware_backend: backend,
        methodology: "Diagnostic run outside benchmark timing. CPU and GPU states and per-agent corrections are read after every Jacobi iteration. Only the first divergent entity and the 20 largest position-error entities are retained per iteration.",
        configuration: DebugConfiguration {
            jacobi_iterations: ITERATIONS,
            relaxation: RELAXATION,
            fixed_point_scale: FIXED_POINT_SCALE,
            position_tolerance: POSITION_TOLERANCE,
            contact_count: contacts.len(),
            neighbor_count,
        },
        iterations,
    }
}

fn solve_jacobi_cpu_per_agent(
    initial: &[[f32; 2]],
    neighbor_offsets: &[u32],
    neighbors: &[u32],
) -> Vec<[f32; 2]> {
    let mut positions = initial.to_vec();
    let mut corrections = vec![[0i64; 2]; positions.len()];
    let diameter = RADIUS * 2.0;

    for _ in 0..ITERATIONS {
        for index in 0..positions.len() {
            let mut total = [0i64; 2];
            for &other in
                &neighbors[neighbor_offsets[index] as usize..neighbor_offsets[index + 1] as usize]
            {
                let delta = [
                    positions[index][0] - positions[other as usize][0],
                    positions[index][1] - positions[other as usize][1],
                ];
                let distance_squared = delta[0] * delta[0] + delta[1] * delta[1];
                if distance_squared >= diameter * diameter {
                    continue;
                }
                let distance = distance_squared.sqrt();
                let axis_is_x = (index as u32 + other) % 2 == 0;
                let normal = if distance_squared > 1.0e-12 {
                    [delta[0] / distance, delta[1] / distance]
                } else if axis_is_x {
                    [if (index as u32) < other { 1.0 } else { -1.0 }, 0.0]
                } else {
                    [0.0, if (index as u32) < other { 1.0 } else { -1.0 }]
                };
                let penetration = diameter - distance;
                let correction = [
                    normal[0] * penetration * 0.5 * RELAXATION,
                    normal[1] * penetration * 0.5 * RELAXATION,
                ];
                total[0] += quantize_fixed(correction[0]);
                total[1] += quantize_fixed(correction[1]);
            }
            corrections[index] = total;
        }

        for (position, correction) in positions.iter_mut().zip(&corrections) {
            position[0] += correction[0] as f32 * FIXED_POINT_INV_SCALE;
            position[1] += correction[1] as f32 * FIXED_POINT_INV_SCALE;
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
