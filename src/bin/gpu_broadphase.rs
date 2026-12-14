use collision_lab::{
    collision::{BruteForceDetector, CollisionDetector, SpatialHashDetector},
    core::{Agent as WorldAgent, World},
};
use glam::Vec2;
use serde::Serialize;
use std::{
    collections::HashSet,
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

#[derive(Clone, Copy)]
struct Agent {
    position: [f32; 2],
    velocity: [f32; 2],
    radius: f32,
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
    brute_force_match: Option<bool>,
    bucket_overflow_count: u32,
    candidate_overflow_count: u32,
    cpu_reference_ns: Vec<u128>,
    gpu_end_to_end_ns: Vec<u128>,
    cpu_reference_median_ns: u128,
    gpu_end_to_end_median_ns: u128,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuAgent {
    position: [f32; 2],
    velocity: [f32; 2],
    radius: f32,
    padding: f32,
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
        .unwrap_or_else(|| PathBuf::from("gpu-broadphase-results.json"));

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
                    radius: f32,
                    _padding: f32,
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

                const CELL_SIZE: f32 = 0.009;
                const HASH_SIZE: u32 = 131072u;
                const BUCKET_CAPACITY: u32 = 32u;
                const MAX_CANDIDATES: u32 = 72u;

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
                                    let delta = agents[index].position - agents[other].position;
                                    let radius_sum = agents[index].radius + agents[other].radius;
                                    if (dot(delta, delta) < radius_sum * radius_sum) {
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
                    }
                    candidate_counts[index] = min(found, MAX_CANDIDATES);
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
    let candidate_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("spatial-hash-candidate-pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("find_candidates"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let mut results = Vec::new();
    let mut validation_failure = None;
    for population in POPULATIONS {
        println!("Populacao: {population}");
        let agents = make_agents(population);
        let (cell_ranges, expected_references) = prepare_cell_ranges(&agents, CELL_SIZE)?;
        let gpu3a_pairs = validate_gpu_cell_insertion(
            &device,
            &queue,
            &agents,
            &cell_ranges,
            expected_references,
        )?;
        println!(
            "  inserção multicélula: {} referências verificadas",
            expected_references
        );
        let gpu_agents: Vec<GpuAgent> = agents
            .iter()
            .map(|a| GpuAgent {
                position: a.position,
                velocity: a.velocity,
                radius: a.radius,
                padding: 0.0,
            })
            .collect();
        // Usa o mesmo numero de aquecimentos e repeticoes da GPU para evitar
        // comparar uma unica medicao fria da CPU com varias medicoes aquecidas.
        let world = World::new(
            agents
                .iter()
                .map(|a| WorldAgent::new(Vec2::new(a.position[0], a.position[1]), a.radius, 1.0))
                .collect(),
        );
        let spatial_hash = SpatialHashDetector::new(CELL_SIZE)?;
        let mut cpu_times = Vec::with_capacity(REPETITIONS);
        let mut cpu_set = HashSet::new();
        for run_index in 0..(WARMUPS + REPETITIONS) {
            let cpu_start = Instant::now();
            let cpu_pairs = spatial_hash.detect(&world)?;
            let elapsed = cpu_start.elapsed().as_nanos();
            if run_index == WARMUPS {
                cpu_set = cpu_pairs
                    .into_iter()
                    .map(|p| (p.a as u32, p.b as u32))
                    .collect();
            }
            if run_index >= WARMUPS {
                cpu_times.push(elapsed);
            }
        }
        if gpu3a_pairs != cpu_set {
            let missing = cpu_set.difference(&gpu3a_pairs).count();
            let extra = gpu3a_pairs.difference(&cpu_set).count();
            return Err(format!(
                "GPU-3A divergiu do SpatialHashDetector: {missing} pares ausentes, {extra} extras"
            )
            .into());
        }
        println!(
            "  consulta GPU-3A: {} pares exatos verificados",
            gpu3a_pairs.len()
        );
        let cpu_elapsed = median(&cpu_times);
        // A referencia O(n^2) e limitada a 10k para nao inviabilizar o benchmark.
        let brute_force_match = if population <= 10_000 {
            let brute_pairs = BruteForceDetector.detect(&world)?;
            let brute_set: HashSet<_> = brute_pairs
                .into_iter()
                .map(|p| (p.a as u32, p.b as u32))
                .collect();
            Some(brute_set == cpu_set)
        } else {
            None
        };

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

        let mut gpu_times = Vec::with_capacity(REPETITIONS);
        let mut gpu_pairs = HashSet::new();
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
            let overflow_offset =
                candidates_offset + (population as u64) * (MAX_CANDIDATES_PER_AGENT as u64) * 4;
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
            let submission = queue.submit([encoder.finish()]);
            let mapped = map_readback(&device, &readback, submission)?;
            let gpu_elapsed_ns = start.elapsed().as_nanos();
            let bytes = &mapped;
            let mut current_pairs = HashSet::new();
            for i in 0..population {
                let count_offset = i * 4;
                let count = u32::from_le_bytes(bytes[count_offset..count_offset + 4].try_into()?);
                for slot in 0..count as usize {
                    let offset = candidates_offset as usize
                        + (i * MAX_CANDIDATES_PER_AGENT as usize + slot) * 4;
                    let other = u32::from_le_bytes(bytes[offset..offset + 4].try_into()?);
                    current_pairs.insert((i as u32, other));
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
                bucket_overflow = bucket_count;
                candidate_overflow = candidate_count;
            }
            if run_index >= WARMUPS {
                gpu_times.push(gpu_elapsed_ns);
            }
        }

        let candidate_pairs_match = cpu_set == gpu_pairs;
        let validation_passed = candidate_pairs_match
            && brute_force_match.unwrap_or(true)
            && bucket_overflow == 0
            && candidate_overflow == 0;
        println!(
            "  CPU pares: {} | GPU pares: {} | validacao: {} | overflow: {}/{}",
            cpu_set.len(),
            gpu_pairs.len(),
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
            brute_force_match,
            bucket_overflow_count: bucket_overflow,
            candidate_overflow_count: candidate_overflow,
            cpu_reference_ns: cpu_times.clone(),
            gpu_end_to_end_ns: gpu_times.clone(),
            cpu_reference_median_ns: cpu_elapsed,
            gpu_end_to_end_median_ns: median(&gpu_times),
        });
        if !validation_passed {
            validation_failure = Some(format!(
                "Spatial Hash GPU divergiu da referencia CPU em {population} entidades"
            ));
            break;
        }
    }

    let report = Report {
        schema_version: 1,
        experiment: "GPU-3A: broadphase Spatial Hash",
        methodology: "Agentes circulares de raio fixo sao inseridos na celula central; como o diametro maximo e menor que CELL_SIZE, qualquer sobreposicao ocorre na mesma celula ou em uma das oito vizinhas. O shader aplica o teste circular e os pares sao comparados com SpatialHashDetector; ate 10.000 agentes, tambem com BruteForceDetector. A tabela hash ainda possui capacidades fixas e reporta qualquer overflow.",
        configuration: Configuration {
            cell_size: CELL_SIZE,
            hash_table_buckets: HASH_SIZE,
            bucket_capacity: BUCKET_CAPACITY,
            max_candidates_per_agent: MAX_CANDIDATES_PER_AGENT,
            warmup_runs: WARMUPS,
            measured_repetitions: REPETITIONS,
            timing_note: "CPU e GPU usam um aquecimento e cinco repeticoes; medianas sao reportadas. GPU end-to-end inclui zeragem dos contadores, uploads, dois dispatches, copia e readback; CPU e referencia espacial sem transferencias, portanto os tempos nao isolam o custo do shader.",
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
    if let Some(error) = validation_failure {
        return Err(error.into());
    }
    println!("GPU-3A concluido.");
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuCellNode {
    agent: u32,
    cell_x: u32,
    cell_y: u32,
    next: u32,
}

/// Executa a primeira etapa da GPU-3A e audita toda a lista hash no readback.
fn validate_gpu_cell_insertion(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    agents: &[Agent],
    ranges: &[GpuCellRange],
    expected_references: u64,
) -> Result<HashSet<(u32, u32)>, Box<dyn Error>> {
    if ranges.is_empty() {
        if expected_references == 0 {
            return Ok(HashSet::new());
        }
        return Err("contagem inconsistente de referências".into());
    }
    u32::try_from(expected_references).map_err(|_| "quantidade de referências excede u32")?;
    let expected_references_usize = usize::try_from(expected_references)
        .map_err(|_| "quantidade de referências excede usize")?;
    let hash_capacity = expected_references
        .checked_mul(2)
        .and_then(|v| u32::try_from(v.max(2)).ok())
        .and_then(u32::checked_next_power_of_two)
        .ok_or("tabela hash excede u32")?;
    let hash_capacity_usize =
        usize::try_from(hash_capacity).map_err(|_| "tamanho hash excede usize")?;
    let node_bytes = expected_references
        .checked_mul(16)
        .ok_or("buffer de nós excede u64")?;
    let head_bytes = u64::from(hash_capacity)
        .checked_mul(4)
        .ok_or("buffer hash excede u64")?;
    let range_bytes = u64::try_from(ranges.len())
        .ok()
        .and_then(|count| count.checked_mul(16))
        .ok_or("buffer de ranges excede u64")?;
    let workgroups = u32::try_from(ranges.len())
        .map_err(|_| "quantidade de agentes excede u32")?
        .div_ceil(128);
    let limits = device.limits();
    for (name, size) in [
        ("ranges", range_bytes),
        ("nodes", node_bytes),
        ("heads", head_bytes),
    ] {
        if size > limits.max_buffer_size || size > u64::from(limits.max_storage_buffer_binding_size)
        {
            return Err(
                format!("buffer {name} ({size} bytes) excede os limites do adaptador").into(),
            );
        }
    }
    if workgroups > limits.max_compute_workgroups_per_dimension {
        return Err("quantidade de workgroups excede o limite do adaptador".into());
    }

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gpu3a-multicell-insert-shader"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            struct CellRange { min: vec2<u32>, max: vec2<u32> };
            struct CellNode { agent: u32, cell_x: u32, cell_y: u32, next: u32 };
            @group(0) @binding(0) var<storage, read> ranges: array<CellRange>;
            @group(0) @binding(1) var<storage, read_write> heads: array<atomic<u32>>;
            @group(0) @binding(2) var<storage, read_write> nodes: array<CellNode>;
            @group(0) @binding(3) var<storage, read_write> allocator: atomic<u32>;
            @group(0) @binding(4) var<storage, read_write> overflow: atomic<u32>;

            fn cell_hash(x: u32, y: u32) -> u32 {
                return ((x * 73856093u) ^ (y * 19349663u)) % arrayLength(&heads);
            }

            @compute @workgroup_size(128)
            fn insert_multicell(@builtin(global_invocation_id) id: vec3<u32>) {
                let agent = id.x;
                if (agent >= arrayLength(&ranges)) { return; }
                let bounds = ranges[agent];
                var y = bounds.min.y;
                loop {
                    var x = bounds.min.x;
                    loop {
                        let node_index = atomicAdd(&allocator, 1u);
                        if (node_index >= arrayLength(&nodes)) {
                            atomicAdd(&overflow, 1u);
                        } else {
                            let bucket = cell_hash(x, y);
                            let previous = atomicExchange(&heads[bucket], node_index);
                            nodes[node_index] = CellNode(agent, x, y, previous);
                        }
                        if (x == bounds.max.x) { break; }
                        x = x + 1u;
                    }
                    if (y == bounds.max.y) { break; }
                    y = y + 1u;
                }
            }
        "#
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gpu3a-multicell-insert-pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("insert_multicell"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let range_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gpu3a-cell-ranges"),
        contents: bytemuck::cast_slice(ranges),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let heads_init = vec![u32::MAX; hash_capacity_usize];
    let heads_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gpu3a-hash-heads"),
        contents: bytemuck::cast_slice(&heads_init),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let nodes_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu3a-cell-nodes"),
        size: node_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let zero = [0u32; 1];
    let allocator_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gpu3a-node-allocator"),
        contents: bytemuck::cast_slice(&zero),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let overflow_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gpu3a-insert-overflow"),
        contents: bytemuck::cast_slice(&zero),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gpu3a-multicell-insert-bind-group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: range_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: heads_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nodes_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: allocator_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: overflow_buffer.as_entire_binding(),
            },
        ],
    });

    let nodes_offset = 8u64;
    let heads_offset = nodes_offset
        .checked_add(node_bytes)
        .ok_or("offset de readback excede u64")?;
    let readback_size = heads_offset
        .checked_add(head_bytes)
        .ok_or("readback excede u64")?;
    if readback_size > limits.max_buffer_size {
        return Err("readback excede o limite máximo de buffer do adaptador".into());
    }
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu3a-insert-readback"),
        size: readback_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gpu3a-insert-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu3a-multicell-insert-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&allocator_buffer, 0, &readback, 0, 4);
    encoder.copy_buffer_to_buffer(&overflow_buffer, 0, &readback, 4, 4);
    encoder.copy_buffer_to_buffer(&nodes_buffer, 0, &readback, nodes_offset, node_bytes);
    encoder.copy_buffer_to_buffer(&heads_buffer, 0, &readback, heads_offset, head_bytes);
    let submission = queue.submit([encoder.finish()]);
    let mapped = map_readback(device, &readback, submission)?;
    let bytes = &mapped;
    let allocated = u32::from_le_bytes(bytes[0..4].try_into()?);
    let overflow_count = u32::from_le_bytes(bytes[4..8].try_into()?);
    if u64::from(allocated) != expected_references || overflow_count != 0 {
        return Err(format!("inserção GPU inconsistente: {allocated}/{expected_references} nós, overflow={overflow_count}").into());
    }

    let nodes_offset_usize =
        usize::try_from(nodes_offset).map_err(|_| "offset de nós excede usize")?;
    let heads_offset_usize =
        usize::try_from(heads_offset).map_err(|_| "offset hash excede usize")?;
    let mut expected = HashSet::with_capacity(expected_references_usize);
    for (agent_index, range) in ranges.iter().enumerate() {
        for y in range.min[1]..=range.max[1] {
            for x in range.min[0]..=range.max[0] {
                expected.insert((agent_index as u32, x, y));
            }
        }
    }
    let mut actual = HashSet::with_capacity(expected_references_usize);
    let mut next_indices = Vec::with_capacity(expected_references_usize);
    for index in 0..expected_references_usize {
        let offset = nodes_offset_usize
            .checked_add(index.checked_mul(16).ok_or("offset de nó excede usize")?)
            .ok_or("offset de nó excede usize")?;
        let node = (
            u32::from_le_bytes(bytes[offset..offset + 4].try_into()?),
            u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into()?),
            u32::from_le_bytes(bytes[offset + 8..offset + 12].try_into()?),
        );
        let next = u32::from_le_bytes(bytes[offset + 12..offset + 16].try_into()?);
        if !actual.insert(node) {
            return Err("GPU gerou referência agente-célula duplicada".into());
        }
        next_indices.push(next);
    }
    if actual != expected {
        return Err("referências agente-célula da GPU diferem dos AABBs calculados na CPU".into());
    }

    let mut visited = vec![false; expected_references_usize];
    for bucket in 0..hash_capacity_usize {
        let offset = heads_offset_usize
            .checked_add(
                bucket
                    .checked_mul(4)
                    .ok_or("offset de bucket excede usize")?,
            )
            .ok_or("offset de bucket excede usize")?;
        let mut node = u32::from_le_bytes(bytes[offset..offset + 4].try_into()?);
        while node != u32::MAX {
            let index = usize::try_from(node).map_err(|_| "índice de nó excede usize")?;
            if index >= visited.len() || visited[index] {
                return Err(
                    "lista encadeada hash contém índice inválido, ciclo ou nó repetido".into(),
                );
            }
            visited[index] = true;
            let offset = nodes_offset_usize
                .checked_add(index.checked_mul(16).ok_or("offset de nó excede usize")?)
                .ok_or("offset de nó excede usize")?;
            let x = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into()?);
            let y = u32::from_le_bytes(bytes[offset + 8..offset + 12].try_into()?);
            let hash = (x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663)) % hash_capacity;
            if usize::try_from(hash).map_err(|_| "hash excede usize")? != bucket {
                return Err("nó foi armazenado no bucket hash incorreto".into());
            }
            node = next_indices[index];
        }
    }
    if visited.iter().any(|seen| !seen) {
        return Err("há nós agente-célula inalcançáveis nas listas hash".into());
    }
    drop(mapped);
    readback.unmap();

    // A consulta ocorre em dispatches separados da inserção: todas as escritas
    // dos nós estão concluídas antes de qualquer leitura das listas encadeadas.
    let gpu_agents: Vec<GpuAgent> = agents
        .iter()
        .map(|agent| GpuAgent {
            position: agent.position,
            velocity: agent.velocity,
            radius: agent.radius,
            padding: 0.0,
        })
        .collect();
    let agent_bytes = u64::try_from(gpu_agents.len())
        .ok()
        .and_then(|count| count.checked_mul(std::mem::size_of::<GpuAgent>() as u64))
        .ok_or("buffer de agentes excede u64")?;
    if agent_bytes > limits.max_buffer_size
        || agent_bytes > u64::from(limits.max_storage_buffer_binding_size)
    {
        return Err(
            format!("buffer de agentes ({agent_bytes} bytes) excede os limites do adaptador")
                .into(),
        );
    }
    let agents_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gpu3a-query-agents"),
        contents: bytemuck::cast_slice(&gpu_agents),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let count_bytes = u64::try_from(agents.len())
        .ok()
        .and_then(|count| count.checked_mul(4))
        .ok_or("buffer de contagens excede u64")?;
    let counts_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu3a-pair-counts"),
        size: count_bytes.max(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let query_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gpu3a-pair-count-shader"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            struct Agent { position: vec2<f32>, velocity: vec2<f32>, radius: f32, padding: f32 };
            struct CellRange { min: vec2<u32>, max: vec2<u32> };
            struct CellNode { agent: u32, cell_x: u32, cell_y: u32, next: u32 };
            @group(0) @binding(0) var<storage, read> agents: array<Agent>;
            @group(0) @binding(1) var<storage, read> ranges: array<CellRange>;
            @group(0) @binding(2) var<storage, read_write> heads: array<atomic<u32>>;
            @group(0) @binding(3) var<storage, read> nodes: array<CellNode>;
            @group(0) @binding(4) var<storage, read_write> counts: array<u32>;

            fn cell_hash(x: u32, y: u32) -> u32 {
                return ((x * 73856093u) ^ (y * 19349663u)) % arrayLength(&heads);
            }

            @compute @workgroup_size(128)
            fn count_pairs(@builtin(global_invocation_id) id: vec3<u32>) {
                let agent = id.x;
                if (agent >= arrayLength(&agents)) { return; }
                let bounds = ranges[agent];
                var count = 0u;
                var y = bounds.min.y;
                loop {
                    var x = bounds.min.x;
                    loop {
                        let bucket = cell_hash(x, y);
                        var node = atomicLoad(&heads[bucket]);
                        loop {
                            if (node == 0xffffffffu) { break; }
                            let entry = nodes[node];
                            if (entry.cell_x == x && entry.cell_y == y && entry.agent > agent) {
                                let other_bounds = ranges[entry.agent];
                                let canonical_x = max(bounds.min.x, other_bounds.min.x);
                                let canonical_y = max(bounds.min.y, other_bounds.min.y);
                                if (x == canonical_x && y == canonical_y) {
                                    let delta = agents[agent].position - agents[entry.agent].position;
                                    let radius_sum = agents[agent].radius + agents[entry.agent].radius;
                                    if (dot(delta, delta) < radius_sum * radius_sum) {
                                        count = count + 1u;
                                    }
                                }
                            }
                            node = entry.next;
                        }
                        if (x == bounds.max.x) { break; }
                        x = x + 1u;
                    }
                    if (y == bounds.max.y) { break; }
                    y = y + 1u;
                }
                counts[agent] = count;
            }
            "#
            .into(),
        ),
    });
    let count_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gpu3a-pair-count-pipeline"),
        layout: None,
        module: &query_shader,
        entry_point: Some("count_pairs"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let count_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gpu3a-pair-count-bind-group"),
        layout: &count_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: agents_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: range_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: heads_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: nodes_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: counts_buffer.as_entire_binding(),
            },
        ],
    });
    let counts_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu3a-counts-readback"),
        size: count_bytes.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut count_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gpu3a-count-encoder"),
    });
    {
        let mut pass = count_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu3a-count-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&count_pipeline);
        pass.set_bind_group(0, &count_bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    count_encoder.copy_buffer_to_buffer(&counts_buffer, 0, &counts_readback, 0, count_bytes);
    let count_submission = queue.submit([count_encoder.finish()]);
    let counts_mapped = map_readback(device, &counts_readback, count_submission)?;
    let mut offsets = Vec::with_capacity(agents.len());
    let mut total_pairs = 0u64;
    for index in 0..agents.len() {
        let offset = index * 4;
        let count = u32::from_le_bytes(counts_mapped[offset..offset + 4].try_into()?);
        offsets.push(u32::try_from(total_pairs).map_err(|_| "pares excedem u32")?);
        total_pairs = total_pairs
            .checked_add(u64::from(count))
            .ok_or("overflow na contagem de pares")?;
        if total_pairs > u64::from(u32::MAX) {
            return Err("quantidade total de pares excede os offsets u32 da GPU".into());
        }
    }
    drop(counts_mapped);
    counts_readback.unmap();
    let pair_bytes = total_pairs
        .checked_mul(8)
        .ok_or("buffer de pares excede u64")?;
    if pair_bytes > limits.max_buffer_size
        || pair_bytes > u64::from(limits.max_storage_buffer_binding_size)
    {
        return Err(
            format!("buffer de pares ({pair_bytes} bytes) excede os limites do adaptador").into(),
        );
    }
    let offsets_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gpu3a-pair-offsets"),
        contents: bytemuck::cast_slice(&offsets),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let pairs_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu3a-pairs"),
        size: pair_bytes.max(8),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let write_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gpu3a-pair-write-shader"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            struct Agent { position: vec2<f32>, velocity: vec2<f32>, radius: f32, padding: f32 };
            struct CellRange { min: vec2<u32>, max: vec2<u32> };
            struct CellNode { agent: u32, cell_x: u32, cell_y: u32, next: u32 };
            @group(0) @binding(0) var<storage, read> agents: array<Agent>;
            @group(0) @binding(1) var<storage, read> ranges: array<CellRange>;
            @group(0) @binding(2) var<storage, read_write> heads: array<atomic<u32>>;
            @group(0) @binding(3) var<storage, read> nodes: array<CellNode>;
            @group(0) @binding(4) var<storage, read> offsets: array<u32>;
            @group(0) @binding(5) var<storage, read_write> pairs: array<vec2<u32>>;
            @group(0) @binding(6) var<storage, read> counts: array<u32>;
            @group(0) @binding(7) var<storage, read_write> overflow: atomic<u32>;

            fn cell_hash(x: u32, y: u32) -> u32 {
                return ((x * 73856093u) ^ (y * 19349663u)) % arrayLength(&heads);
            }

            @compute @workgroup_size(128)
            fn write_pairs(@builtin(global_invocation_id) id: vec3<u32>) {
                let agent = id.x;
                if (agent >= arrayLength(&agents)) { return; }
                let bounds = ranges[agent];
                var written = 0u;
                let expected_count = counts[agent];
                var y = bounds.min.y;
                loop {
                    var x = bounds.min.x;
                    loop {
                        let bucket = cell_hash(x, y);
                        var node = atomicLoad(&heads[bucket]);
                        loop {
                            if (node == 0xffffffffu) { break; }
                            let entry = nodes[node];
                            if (entry.cell_x == x && entry.cell_y == y && entry.agent > agent) {
                                let other_bounds = ranges[entry.agent];
                                let canonical_x = max(bounds.min.x, other_bounds.min.x);
                                let canonical_y = max(bounds.min.y, other_bounds.min.y);
                                if (x == canonical_x && y == canonical_y) {
                                    let delta = agents[agent].position - agents[entry.agent].position;
                                    let radius_sum = agents[agent].radius + agents[entry.agent].radius;
                                    if (dot(delta, delta) < radius_sum * radius_sum) {
                                        if (written < expected_count) {
                                            pairs[offsets[agent] + written] = vec2<u32>(agent, entry.agent);
                                        } else {
                                            atomicAdd(&overflow, 1u);
                                        }
                                        written = written + 1u;
                                    }
                                }
                            }
                            node = entry.next;
                        }
                        if (x == bounds.max.x) { break; }
                        x = x + 1u;
                    }
                    if (y == bounds.max.y) { break; }
                    y = y + 1u;
                }
                if (written != expected_count) {
                    atomicAdd(&overflow, 1u);
                }
            }
            "#
            .into(),
        ),
    });
    let write_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gpu3a-pair-write-pipeline"),
        layout: None,
        module: &write_shader,
        entry_point: Some("write_pairs"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let write_overflow_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gpu3a-pair-write-overflow"),
        contents: bytemuck::cast_slice(&[0u32]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let write_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gpu3a-pair-write-bind-group"),
        layout: &write_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: agents_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: range_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: heads_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: nodes_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: offsets_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: pairs_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: counts_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: write_overflow_buffer.as_entire_binding(),
            },
        ],
    });
    let write_overflow_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu3a-pair-write-overflow-readback"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let pairs_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu3a-pairs-readback"),
        size: pair_bytes.max(8),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut write_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gpu3a-pair-write-encoder"),
    });
    {
        let mut pass = write_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu3a-pair-write-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&write_pipeline);
        pass.set_bind_group(0, &write_bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    if pair_bytes > 0 {
        write_encoder.copy_buffer_to_buffer(&pairs_buffer, 0, &pairs_readback, 0, pair_bytes);
    }
    write_encoder.copy_buffer_to_buffer(&write_overflow_buffer, 0, &write_overflow_readback, 0, 4);
    let write_submission = queue.submit([write_encoder.finish()]);
    let pairs_mapped = map_readback(device, &pairs_readback, write_submission)?;
    let overflow_mapped = map_readback(device, &write_overflow_readback, None)?;
    let write_overflow = u32::from_le_bytes(overflow_mapped[0..4].try_into()?);
    drop(overflow_mapped);
    write_overflow_readback.unmap();
    if write_overflow != 0 {
        return Err(format!(
            "shader de escrita GPU-3A divergiu das contagens: overflow={write_overflow}"
        )
        .into());
    }
    let mut result =
        HashSet::with_capacity(usize::try_from(total_pairs).map_err(|_| "pares excedem usize")?);
    for index in 0..usize::try_from(total_pairs).map_err(|_| "pares excedem usize")? {
        let offset = index * 8;
        let pair = (
            u32::from_le_bytes(pairs_mapped[offset..offset + 4].try_into()?),
            u32::from_le_bytes(pairs_mapped[offset + 4..offset + 8].try_into()?),
        );
        if !result.insert(pair) {
            return Err("GPU-3A emitiu um par duplicado".into());
        }
    }
    if result.len() as u64 != total_pairs {
        return Err("quantidade de pares GPU difere da soma das contagens".into());
    }
    drop(pairs_mapped);
    pairs_readback.unmap();
    Ok(result)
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
                radius: 0.0025,
            }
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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuCellRange {
    min: [u32; 2],
    max: [u32; 2],
}

/// Converte os AABBs circulares para coordenadas de célula relativas.
/// O cálculo em f64 replica a semântica do SpatialHashDetector.
fn prepare_cell_ranges(
    agents: &[Agent],
    cell_size: f32,
) -> Result<(Vec<GpuCellRange>, u64), Box<dyn Error>> {
    if !cell_size.is_finite() || cell_size <= 0.0 {
        return Err("cell_size deve ser finito e positivo".into());
    }

    let size = f64::from(cell_size);
    let mut absolute = Vec::with_capacity(agents.len());
    let mut origin = [i64::MAX; 2];

    for agent in agents {
        if !agent.position.iter().all(|v| v.is_finite())
            || !agent.radius.is_finite()
            || agent.radius < 0.0
        {
            return Err("agente possui posição ou raio inválido".into());
        }

        let x = f64::from(agent.position[0]);
        let y = f64::from(agent.position[1]);
        let radius = f64::from(agent.radius);
        let values = [
            ((x - radius) / size).floor(),
            ((y - radius) / size).floor(),
            ((x + radius) / size).floor(),
            ((y + radius) / size).floor(),
        ];
        if values
            .iter()
            .any(|v| !v.is_finite() || *v < i64::MIN as f64 || *v >= i64::MAX as f64)
        {
            return Err("AABB excede o intervalo de coordenadas i64".into());
        }
        let bounds = [
            values[0] as i64,
            values[1] as i64,
            values[2] as i64,
            values[3] as i64,
        ];
        origin[0] = origin[0].min(bounds[0]);
        origin[1] = origin[1].min(bounds[1]);
        absolute.push(bounds);
    }

    if agents.is_empty() {
        return Ok((Vec::new(), 0));
    }

    let mut ranges = Vec::with_capacity(agents.len());
    let mut total_references = 0u64;
    for [min_x, min_y, max_x, max_y] in absolute {
        let relative_min_x = min_x.checked_sub(origin[0]).ok_or("overflow no eixo x")?;
        let relative_min_y = min_y.checked_sub(origin[1]).ok_or("overflow no eixo y")?;
        let relative_max_x = max_x.checked_sub(origin[0]).ok_or("overflow no eixo x")?;
        let relative_max_y = max_y.checked_sub(origin[1]).ok_or("overflow no eixo y")?;

        let min_x = u32::try_from(relative_min_x)
            .map_err(|_| "extensão do domínio excede coordenadas GPU u32")?;
        let min_y = u32::try_from(relative_min_y)
            .map_err(|_| "extensão do domínio excede coordenadas GPU u32")?;
        let max_x = u32::try_from(relative_max_x)
            .map_err(|_| "extensão do domínio excede coordenadas GPU u32")?;
        let max_y = u32::try_from(relative_max_y)
            .map_err(|_| "extensão do domínio excede coordenadas GPU u32")?;

        let width = u64::from(max_x - min_x)
            .checked_add(1)
            .ok_or("overflow na largura do AABB")?;
        let height = u64::from(max_y - min_y)
            .checked_add(1)
            .ok_or("overflow na altura do AABB")?;
        let references = width
            .checked_mul(height)
            .ok_or("overflow na quantidade de referências do agente")?;
        total_references = total_references
            .checked_add(references)
            .ok_or("overflow no total de referências agente-célula")?;

        ranges.push(GpuCellRange {
            min: [min_x, min_y],
            max: [max_x, max_y],
        });
    }

    Ok((ranges, total_references))
}

/// Célula canônica compartilhada pelos dois AABBs, usada para emitir cada par uma única vez.
fn canonical_shared_cell(a: &GpuCellRange, b: &GpuCellRange) -> Option<[u32; 2]> {
    let cell = [a.min[0].max(b.min[0]), a.min[1].max(b.min[1])];
    (cell[0] <= a.max[0].min(b.max[0]) && cell[1] <= a.max[1].min(b.max[1])).then_some(cell)
}

#[cfg(test)]
mod gpu_cell_range_tests {
    use super::*;

    fn agent(x: f32, y: f32, radius: f32) -> Agent {
        Agent {
            position: [x, y],
            velocity: [0.0, 0.0],
            radius,
        }
    }

    #[test]
    fn canonical_shared_cell_exists_only_for_intersecting_ranges() {
        let a = GpuCellRange {
            min: [1, 2],
            max: [5, 7],
        };
        let b = GpuCellRange {
            min: [3, 0],
            max: [8, 4],
        };
        assert_eq!(canonical_shared_cell(&a, &b), Some([3, 2]));

        let disjoint_x = GpuCellRange {
            min: [6, 2],
            max: [9, 4],
        };
        assert_eq!(canonical_shared_cell(&a, &disjoint_x), None);

        let disjoint_y = GpuCellRange {
            min: [2, 8],
            max: [4, 10],
        };
        assert_eq!(canonical_shared_cell(&a, &disjoint_y), None);
    }

    #[test]
    fn cell_ranges_cover_varied_radii_and_negative_coordinates() {
        let agents = [agent(-2.0, -1.0, 0.5), agent(1.0, 2.0, 1.0)];
        let (ranges, references) = prepare_cell_ranges(&agents, 1.0).unwrap();
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0].min, [0, 0]);
        assert_eq!(ranges[0].max, [1, 1]);
        assert_eq!(ranges[1].min, [3, 3]);
        assert_eq!(ranges[1].max, [5, 5]);
        assert_eq!(references, 13);
    }

    #[test]
    fn zero_radius_on_negative_cell_boundary_uses_floor_semantics() {
        let agents = [agent(-1.0, -1.0, 0.0), agent(0.0, 0.0, 0.0)];
        let (ranges, references) = prepare_cell_ranges(&agents, 1.0).unwrap();
        assert_eq!(ranges[0].min, [0, 0]);
        assert_eq!(ranges[0].max, [0, 0]);
        assert_eq!(ranges[1].min, [1, 1]);
        assert_eq!(ranges[1].max, [1, 1]);
        assert_eq!(references, 2);
    }

    #[test]
    fn rejects_invalid_cell_size_and_agent_data() {
        assert!(prepare_cell_ranges(&[], 0.0).is_err());
        assert!(prepare_cell_ranges(&[agent(0.0, 0.0, f32::NAN)], 1.0).is_err());
    }

    #[test]
    fn rejects_cell_domain_that_cannot_fit_gpu_coordinates() {
        let agents = [agent(-1.0e30, 0.0, 0.0), agent(1.0e30, 0.0, 0.0)];
        assert!(prepare_cell_ranges(&agents, 1.0).is_err());
    }
}
