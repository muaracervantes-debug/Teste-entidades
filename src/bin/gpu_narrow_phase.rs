use serde::Serialize;
use std::{
    collections::{HashMap, HashSet},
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
const WORKGROUP_SIZE: u32 = 256;
const CELL_SIZE: f32 = 0.009;
const HASH_SIZE: u32 = 131_072;
const BUCKET_CAPACITY: u32 = 32;
const MAX_CANDIDATES_PER_AGENT: u32 = 72;
const AGENT_RADIUS: f32 = 0.0045;

#[derive(Clone, Copy)]
struct Agent {
    position: [f32; 2],
    velocity: [f32; 2],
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
    cell_size: f32,
    hash_table_buckets: u32,
    bucket_capacity: u32,
    max_candidates_per_agent: u32,
    warmup_runs: usize,
    measured_repetitions: usize,
    timing_note: &'static str,
    overflow_policy: &'static str,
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
    validation_passed: bool,
    cpu_candidate_pairs: usize,
    gpu_candidate_pairs: usize,
    candidate_pairs_match: bool,
    bucket_overflow_count: u32,
    candidate_overflow_count: u32,
    cpu_reference_ns: Vec<u128>,
    gpu_end_to_end_ns: Vec<u128>,
    cpu_reference_median_ns: u128,
    gpu_end_to_end_median_ns: u128,
    cpu_collision_pairs: usize,
    gpu_collision_pairs: usize,
    collision_pairs_match: bool,
    cpu_narrow_phase_ns: u128,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuAgent {
    position: [f32; 2],
    velocity: [f32; 2],
}

fn main() {
    if let Err(error) = pollster::block_on(run()) {
        eprintln!("GPU broadphase falhou: {error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn Error>> {
    let output = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("gpu-narrow-phase-results.json"));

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
            label: Some("collision-lab-gpu-broadphase-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })
        .await
        .map_err(|error| format!("nao foi possivel criar device GPU: {error}"))?;

    println!("Collision Lab | GPU-3A Spatial Hash");
    println!(
        "Adaptador: {} | {:?} | {:?}",
        info.name, info.device_type, info.backend
    );

    // Captura erros de validacao do WGSL para evitar panic antes do diagnostico.
    let shader_error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gpu-spatial-hash-shader"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
                struct Agent {
                    position: vec2<f32>,
                    velocity: vec2<f32>,
                };

                @group(0) @binding(0)
                var<storage, read> agents: array<Agent>;
                @group(0) @binding(1)
                var<storage, read_write> bucket_counts: array<atomic<u32>>;
                @group(0) @binding(2)
                var<storage, read_write> bucket_entries: array<vec4<u32>>;
                @group(0) @binding(3)
                var<storage, read_write> candidate_counts: array<u32>;
                @group(0) @binding(4)
                var<storage, read_write> candidates: array<u32>;
                @group(0) @binding(5)
                var<storage, read_write> overflow: array<atomic<u32>>;
                @group(0) @binding(6)
                var<storage, read_write> collision_flags: array<u32>;

                const CELL_SIZE: f32 = 0.009;
                const HASH_SIZE: u32 = 131072u;
                const BUCKET_CAPACITY: u32 = 32u;
                const MAX_CANDIDATES: u32 = 72u;
                const DIAMETER_SQUARED: f32 = 0.000081;

                fn cell_of(position: vec2<f32>) -> vec2<i32> {
                    return vec2<i32>(floor(position / CELL_SIZE));
                }

                fn hash_cell(cell: vec2<i32>) -> u32 {
                    let x = bitcast<u32>(cell.x) * 73856093u;
                    let y = bitcast<u32>(cell.y) * 19349663u;
                    return (x ^ y) & (HASH_SIZE - 1u);
                }

                @compute @workgroup_size(256)
                fn insert_agents(@builtin(global_invocation_id) id: vec3<u32>) {
                    let index = id.x;
                    if (index >= arrayLength(&agents)) { return; }
                    let cell = cell_of(agents[index].position);
                    let bucket = hash_cell(cell);
                    let slot = atomicAdd(&bucket_counts[bucket], 1u);
                    if (slot >= BUCKET_CAPACITY) {
                        atomicAdd(&overflow[0], 1u);
                        return;
                    }
                    let offset = bucket * BUCKET_CAPACITY + slot;
                    bucket_entries[offset] = vec4<u32>(
                        index, bitcast<u32>(cell.x), bitcast<u32>(cell.y), 0u
                    );
                }

                @compute @workgroup_size(256)
                fn find_candidates(@builtin(global_invocation_id) id: vec3<u32>) {
                    let index = id.x;
                    if (index >= arrayLength(&agents)) { return; }

                    let base_cell = cell_of(agents[index].position);
                    var found = 0u;
                    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
                        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                            let neighbor_cell = base_cell + vec2<i32>(dx, dy);
                            let bucket = hash_cell(neighbor_cell);
                            let entries = min(atomicLoad(&bucket_counts[bucket]), BUCKET_CAPACITY);
                            for (var slot = 0u; slot < entries; slot = slot + 1u) {
                                let entry = bucket_entries[bucket * BUCKET_CAPACITY + slot];
                                let entry_cell = vec2<i32>(
                                    bitcast<i32>(entry.y), bitcast<i32>(entry.z)
                                );
                                let other = entry.x;
                                if (all(entry_cell == neighbor_cell) && other > index) {
                                    if (found < MAX_CANDIDATES) {
                                        candidates[index * MAX_CANDIDATES + found] = other;
                                    } else {
                                        atomicAdd(&overflow[1], 1u);
                                    }
                                    found = found + 1u;
                                }
                            }
                        }
                    }
                    candidate_counts[index] = min(found, MAX_CANDIDATES);
                }

                @compute @workgroup_size(256)
                fn circle_narrow_phase(@builtin(global_invocation_id) id: vec3<u32>) {
                    let index = id.x;
                    if (index >= arrayLength(&agents)) { return; }
                    let count = candidate_counts[index];
                    for (var slot = 0u; slot < count; slot = slot + 1u) {
                        let other = candidates[index * MAX_CANDIDATES + slot];
                        let delta = agents[index].position - agents[other].position;
                        let distance_squared = dot(delta, delta);
                        collision_flags[index * MAX_CANDIDATES + slot] =
                            select(0u, 1u, distance_squared < DIAMETER_SQUARED);
                    }
                }
            "#
            .into(),
        ),
    });

    let compilation_info = pollster::block_on(shader.get_compilation_info());
    let validation_error = pollster::block_on(shader_error_scope.pop());
    let shader_errors: Vec<_> = compilation_info
        .messages
        .iter()
        .filter(|message| message.message_type == wgpu::CompilationMessageType::Error)
        .collect();
    if let Some(error) = validation_error {
        eprintln!("Falha de validacao ao criar o modulo WGSL: {error}");
    }
    if !shader_errors.is_empty() {
        for message in shader_errors {
            if let Some(location) = message.location {
                eprintln!(
                    "Erro WGSL na linha {}, coluna {}: {}",
                    location.line_number, location.line_position, message.message
                );
            } else {
                eprintln!("Erro WGSL: {}", message.message);
            }
        }
        return Err("o shader WGSL de GPU-3A nao compilou".into());
    }

    let insert_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("spatial-hash-insert-pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("insert_agents"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let narrow_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("circle-narrow-phase-pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("circle_narrow_phase"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let candidate_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("spatial-hash-candidate-pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("find_candidates"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let mut results = Vec::new();
    for population in POPULATIONS {
        println!("Populacao: {population}");
        let agents = make_agents(population);
        let gpu_agents: Vec<GpuAgent> = agents
            .iter()
            .map(|a| GpuAgent {
                position: a.position,
                velocity: a.velocity,
            })
            .collect();
        let cpu_start = Instant::now();
        let cpu_pairs = cpu_spatial_hash_pairs(&agents);
        let cpu_elapsed = cpu_start.elapsed().as_nanos();
        let cpu_set: HashSet<(u32, u32)> = cpu_pairs.iter().copied().collect();
        let cpu_narrow_start = Instant::now();
        let cpu_collision_set = cpu_circle_narrow_phase(&agents, &cpu_pairs);
        let cpu_narrow_elapsed = cpu_narrow_start.elapsed().as_nanos();

        let agent_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("spatial-hash-agents"),
            contents: bytemuck::cast_slice(&gpu_agents),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bucket_counts_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spatial-hash-bucket-counts"),
            size: (HASH_SIZE * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bucket_entries_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spatial-hash-bucket-entries"),
            size: (HASH_SIZE * BUCKET_CAPACITY * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let candidate_counts_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spatial-hash-candidate-counts"),
            size: (population * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let candidates_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spatial-hash-candidates"),
            size: (population as u64) * (MAX_CANDIDATES_PER_AGENT as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let collision_flags_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("circle-narrow-phase-flags"),
            size: (population as u64) * (MAX_CANDIDATES_PER_AGENT as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let overflow_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spatial-hash-overflow"),
            size: 8,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback_size = (population as u64) * 4
            + (population as u64) * (MAX_CANDIDATES_PER_AGENT as u64) * 4
            + (population as u64) * (MAX_CANDIDATES_PER_AGENT as u64) * 4
            + 8;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spatial-hash-readback"),
            size: readback_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let insert_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spatial-hash-insert-bind-group"),
            layout: &insert_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: agent_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bucket_counts_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bucket_entries_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: overflow_buffer.as_entire_binding(),
                },
            ],
        });
        let candidate_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spatial-hash-candidate-bind-group"),
            layout: &candidate_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: agent_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bucket_counts_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bucket_entries_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: candidate_counts_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: candidates_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: overflow_buffer.as_entire_binding(),
                },
            ],
        });
        let narrow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("circle-narrow-phase-bind-group"),
            layout: &narrow_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: agent_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: candidate_counts_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: candidates_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: collision_flags_buffer.as_entire_binding(),
                },
            ],
        });

        let mut gpu_times = Vec::with_capacity(REPETITIONS);
        let mut gpu_pairs = HashSet::new();
        let mut gpu_collision_pairs = HashSet::new();
        let mut bucket_overflow = 0;
        let mut candidate_overflow = 0;
        for run_index in 0..(WARMUPS + REPETITIONS) {
            let start = Instant::now();
            queue.write_buffer(&bucket_counts_buffer, 0, &vec![0u8; HASH_SIZE as usize * 4]);
            queue.write_buffer(&overflow_buffer, 0, &[0u8; 8]);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spatial-hash-encoder"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("spatial-hash-insert-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&insert_pipeline);
                pass.set_bind_group(0, &insert_bind_group, &[]);
                pass.dispatch_workgroups(population.div_ceil(WORKGROUP_SIZE as usize) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("spatial-hash-candidate-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&candidate_pipeline);
                pass.set_bind_group(0, &candidate_bind_group, &[]);
                pass.dispatch_workgroups(population.div_ceil(WORKGROUP_SIZE as usize) as u32, 1, 1);
            }
            let counts_offset = 0;
            let candidates_offset = (population as u64) * 4;
            let flags_offset =
                candidates_offset + (population as u64) * (MAX_CANDIDATES_PER_AGENT as u64) * 4;
            let overflow_offset =
                flags_offset + (population as u64) * (MAX_CANDIDATES_PER_AGENT as u64) * 4;
            encoder.copy_buffer_to_buffer(
                &candidate_counts_buffer,
                0,
                &readback,
                counts_offset,
                (population as u64) * 4,
            );
            encoder.copy_buffer_to_buffer(
                &candidates_buffer,
                0,
                &readback,
                candidates_offset,
                (population as u64) * (MAX_CANDIDATES_PER_AGENT as u64) * 4,
            );
            encoder.copy_buffer_to_buffer(&overflow_buffer, 0, &readback, overflow_offset, 8);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("circle-narrow-phase-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&narrow_pipeline);
                pass.set_bind_group(0, &narrow_bind_group, &[]);
                pass.dispatch_workgroups(population.div_ceil(WORKGROUP_SIZE as usize) as u32, 1, 1);
            }
            encoder.copy_buffer_to_buffer(
                &collision_flags_buffer,
                0,
                &readback,
                flags_offset,
                (population as u64) * (MAX_CANDIDATES_PER_AGENT as u64) * 4,
            );
            let submission = queue.submit([encoder.finish()]);
            let mapped = map_readback(&device, &readback, submission)?;
            let gpu_elapsed_ns = start.elapsed().as_nanos();
            let bytes = &mapped;
            let mut current_pairs = HashSet::new();
            let mut current_collisions = HashSet::new();
            for i in 0..population {
                let count_offset = i * 4;
                let count = u32::from_le_bytes(bytes[count_offset..count_offset + 4].try_into()?);
                for slot in 0..count as usize {
                    let offset = candidates_offset as usize
                        + (i * MAX_CANDIDATES_PER_AGENT as usize + slot) * 4;
                    let other = u32::from_le_bytes(bytes[offset..offset + 4].try_into()?);
                    current_pairs.insert((i as u32, other));
                    let flag_offset =
                        flags_offset as usize + (i * MAX_CANDIDATES_PER_AGENT as usize + slot) * 4;
                    let is_collision =
                        u32::from_le_bytes(bytes[flag_offset..flag_offset + 4].try_into()?) != 0;
                    if is_collision {
                        current_collisions.insert((i as u32, other));
                    }
                }
            }
            let overflow_start = overflow_offset as usize;
            let bucket_count =
                u32::from_le_bytes(bytes[overflow_start..overflow_start + 4].try_into()?);
            let candidate_count =
                u32::from_le_bytes(bytes[overflow_start + 4..overflow_start + 8].try_into()?);
            drop(mapped);
            readback.unmap();
            if run_index == WARMUPS {
                gpu_pairs = current_pairs;
                gpu_collision_pairs = current_collisions;
                bucket_overflow = bucket_count;
                candidate_overflow = candidate_count;
            }
            if run_index >= WARMUPS {
                gpu_times.push(gpu_elapsed_ns);
            }
        }

        let candidate_pairs_match = cpu_set == gpu_pairs;
        let collision_pairs_match = cpu_collision_set == gpu_collision_pairs;
        let validation_passed = candidate_pairs_match
            && collision_pairs_match
            && bucket_overflow == 0
            && candidate_overflow == 0;
        println!(
            "  candidatos CPU/GPU: {}/{} | colisoes CPU/GPU: {}/{} | validacao: {} | overflow: {}/{}",
            cpu_set.len(),
            gpu_pairs.len(),
            cpu_collision_set.len(),
            gpu_collision_pairs.len(),
            if validation_passed { "OK" } else { "FALHOU" },
            bucket_overflow,
            candidate_overflow
        );
        results.push(PopulationResult {
            population,
            validation_passed,
            cpu_candidate_pairs: cpu_set.len(),
            gpu_candidate_pairs: gpu_pairs.len(),
            candidate_pairs_match,
            bucket_overflow_count: bucket_overflow,
            candidate_overflow_count: candidate_overflow,
            cpu_reference_ns: vec![cpu_elapsed],
            gpu_end_to_end_ns: gpu_times.clone(),
            cpu_reference_median_ns: cpu_elapsed,
            gpu_end_to_end_median_ns: median(&gpu_times),
            cpu_collision_pairs: cpu_collision_set.len(),
            gpu_collision_pairs: gpu_collision_pairs.len(),
            collision_pairs_match,
            cpu_narrow_phase_ns: cpu_narrow_elapsed,
        });
        if !validation_passed {
            return Err(format!(
                "Spatial Hash GPU divergiu da referencia CPU em {population} entidades"
            )
            .into());
        }
    }

    let report = Report {
        schema_version: 1,
        experiment: "GPU-3B: narrow phase Circle-Circle sobre candidatos GPU-3A",
        methodology: "Executa broadphase Spatial Hash e, em seguida, narrow phase Circle-Circle nos pares candidatos. A narrow phase testa distancia ao quadrado < (raio_a + raio_b)^2, sem raiz quadrada. Candidatos e colisoes confirmadas na GPU sao comparados exatamente com referencias CPU.",
        configuration: Configuration {
            cell_size: CELL_SIZE,
            hash_table_buckets: HASH_SIZE,
            bucket_capacity: BUCKET_CAPACITY,
            max_candidates_per_agent: MAX_CANDIDATES_PER_AGENT,
            warmup_runs: WARMUPS,
            measured_repetitions: REPETITIONS,
            timing_note: "GPU end-to-end inclui zeragem, broadphase, narrow phase, copia e readback. CPU broadphase e narrow phase sao cronometradas separadamente. Sem timestamp queries, o custo isolado do dispatch narrow phase nao e reportado.",
            overflow_policy: "Qualquer overflow de bucket ou de candidatos invalida o caso; nenhum resultado truncado e aceito.",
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
    println!("GPU-3B concluido.");
    Ok(())
}

fn make_agents(count: usize) -> Vec<Agent> {
    (0..count)
        .map(|index| {
            let i = index as u32;
            let x = ((i.wrapping_mul(37) % 10_007) as f32 / 10_007.0) * 1.9 - 0.95;
            let y = ((i.wrapping_mul(91).wrapping_add(17) % 8_191) as f32 / 8_191.0) * 1.9 - 0.95;
            let vx = (((i.wrapping_mul(13) % 101) as f32) - 50.0) * 0.002;
            let vy = (((i.wrapping_mul(29).wrapping_add(7) % 97) as f32) - 48.0) * 0.002;
            Agent {
                position: [x, y],
                velocity: [vx, vy],
            }
        })
        .collect()
}

fn cpu_spatial_hash_pairs(agents: &[Agent]) -> Vec<(u32, u32)> {
    let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
    for (index, agent) in agents.iter().enumerate() {
        let cell = (
            (agent.position[0] / CELL_SIZE).floor() as i32,
            (agent.position[1] / CELL_SIZE).floor() as i32,
        );
        cells.entry(cell).or_default().push(index as u32);
    }
    let mut pairs = Vec::new();
    for (index, agent) in agents.iter().enumerate() {
        let cx = (agent.position[0] / CELL_SIZE).floor() as i32;
        let cy = (agent.position[1] / CELL_SIZE).floor() as i32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(others) = cells.get(&(cx + dx, cy + dy)) {
                    for &other in others {
                        if other > index as u32 {
                            pairs.push((index as u32, other));
                        }
                    }
                }
            }
        }
    }
    pairs
}

fn cpu_circle_narrow_phase(agents: &[Agent], candidates: &[(u32, u32)]) -> HashSet<(u32, u32)> {
    let diameter = AGENT_RADIUS * 2.0;
    let diameter_squared = diameter * diameter;
    candidates
        .iter()
        .copied()
        .filter(|&(a, b)| {
            let dx = agents[a as usize].position[0] - agents[b as usize].position[0];
            let dy = agents[a as usize].position[1] - agents[b as usize].position[1];
            dx * dx + dy * dy < diameter_squared
        })
        .collect()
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
        timeout: Some(Duration::from_secs(60)),
    })?;
    receiver.recv_timeout(Duration::from_secs(60))??;
    Ok(slice.get_mapped_range()?)
}
