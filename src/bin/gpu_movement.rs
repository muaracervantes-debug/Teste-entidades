use serde::Serialize;
use std::{
    error::Error,
    fs,
    path::PathBuf,
    process::Command,
    sync::mpsc,
    time::{Duration, Instant},
};

const POPULATIONS: [usize; 4] = [1_000, 10_000, 50_000, 100_000];
const WARMUPS: usize = 1;
const REPETITIONS: usize = 5;
const WORKGROUP_SIZE: u32 = 256;
const DT: f32 = 1.0 / 60.0;

#[derive(Clone, Copy, Debug)]
struct Agent {
    position: [f32; 2],
    velocity: [f32; 2],
}

#[derive(Serialize)]
struct Report {
    format_version: u32,
    experiment: &'static str,
    methodology: &'static str,
    environment: Environment,
    configuration: Configuration,
    results: Vec<PopulationResult>,
}

#[derive(Serialize)]
struct Environment {
    adapter_name: String,
    vendor_id: u32,
    device_id: u32,
    device_type: String,
    backend: String,
    max_compute_workgroups_per_dimension: u32,
    max_compute_invocations_per_workgroup: u32,
    os: String,
    architecture: String,
    rustc_version: String,
    crate_version: String,
}

#[derive(Serialize)]
struct Configuration {
    timestep_seconds: f32,
    workgroup_size: u32,
    warmup_runs: usize,
    measured_repetitions: usize,
    seed_description: &'static str,
    timing_notes: &'static str,
}

#[derive(Serialize)]
struct PopulationResult {
    population: usize,
    validation: Validation,
    cpu_integration_ns: Vec<u128>,
    gpu_upload_and_sync_ns: Vec<u128>,
    gpu_dispatch_encode_cpu_ns: Vec<u128>,
    gpu_compute_plus_readback_sync_ns: Vec<u128>,
    gpu_end_to_end_ns: Vec<u128>,
    summary: TimingSummary,
}

#[derive(Serialize)]
struct Validation {
    passed: bool,
    compared_agents: usize,
    max_absolute_error: f32,
    tolerance: f32,
}

#[derive(Serialize)]
struct TimingSummary {
    cpu_integration_median_ns: u128,
    gpu_upload_and_sync_median_ns: u128,
    gpu_dispatch_encode_cpu_median_ns: u128,
    gpu_compute_plus_readback_sync_median_ns: u128,
    gpu_end_to_end_median_ns: u128,
    speedup_cpu_over_gpu_end_to_end: f64,
}

fn main() {
    if let Err(error) = pollster::block_on(run()) {
        eprintln!("GPU movement benchmark falhou: {error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn Error>> {
    let output = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("gpu-movement-results.json"));

    println!("Collision Lab | GPU-1 movement benchmark");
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
    let limits = adapter.limits();
    println!(
        "Adaptador: {} | {:?} | {:?}",
        info.name, info.device_type, info.backend
    );

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("collision-lab-gpu-movement-device"),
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
        label: Some("gpu-movement-shader"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
                struct Agent {
                    position: vec2<f32>,
                    velocity: vec2<f32>,
                };

                @group(0) @binding(0)
                var<storage, read_write> agents: array<Agent>;

                @group(0) @binding(1)
                var<uniform> params: vec4<f32>;

                @compute @workgroup_size(256)
                fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
                    let index = global_id.x;
                    if (index >= arrayLength(&agents)) {
                        return;
                    }
                    agents[index].position =
                        agents[index].position + agents[index].velocity * params.x;
                }
            "#
            .into(),
        ),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gpu-movement-bind-group-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gpu-movement-pipeline-layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gpu-movement-pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu-movement-params"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&uniform, 0, &uniform_bytes(DT));

    let mut results = Vec::new();
    for population in POPULATIONS {
        println!("Populacao: {population}");
        let initial = make_agents(population);
        let mut cpu_times = Vec::with_capacity(REPETITIONS);
        let mut upload_times = Vec::with_capacity(REPETITIONS);
        let mut encode_times = Vec::with_capacity(REPETITIONS);
        let mut compute_readback_times = Vec::with_capacity(REPETITIONS);
        let mut end_to_end_times = Vec::with_capacity(REPETITIONS);
        let mut final_cpu_agents = Vec::new();
        let mut final_gpu_agents = Vec::new();

        for run_index in 0..(WARMUPS + REPETITIONS) {
            let measured = run_index >= WARMUPS;
            let mut cpu_agents = initial.clone();
            let cpu_start = Instant::now();
            integrate_cpu(&mut cpu_agents);
            let cpu_elapsed = cpu_start.elapsed();

            let end_to_end_start = Instant::now();
            let mut gpu_agents = initial.clone();
            let bytes = encode_agents(&gpu_agents);
            let buffer_size = bytes.len() as u64;
            let storage = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu-movement-agent-storage"),
                size: buffer_size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu-movement-readback"),
                size: buffer_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gpu-movement-bind-group"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: storage.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: uniform.as_entire_binding(),
                    },
                ],
            });

            let upload_start = Instant::now();
            queue.write_buffer(&storage, 0, &bytes);
            let upload_submission = queue.submit([]);
            wait_for_submission(&device, upload_submission)?;
            let upload_elapsed = upload_start.elapsed();

            let encode_start = Instant::now();
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu-movement-encoder"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gpu-movement-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                let workgroups = population.div_ceil(WORKGROUP_SIZE as usize) as u32;
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&storage, 0, &readback, 0, buffer_size);
            let command_buffer = encoder.finish();
            let encode_elapsed = encode_start.elapsed();

            let compute_start = Instant::now();
            let submission = queue.submit([command_buffer]);
            let mapped_bytes = map_readback(&device, &readback, submission)?;
            let compute_readback_elapsed = compute_start.elapsed();
            let end_to_end_elapsed = end_to_end_start.elapsed();

            decode_agents(&mapped_bytes, &mut gpu_agents);
            drop(mapped_bytes);
            readback.unmap();

            if measured {
                cpu_times.push(cpu_elapsed.as_nanos());
                upload_times.push(upload_elapsed.as_nanos());
                encode_times.push(encode_elapsed.as_nanos());
                compute_readback_times.push(compute_readback_elapsed.as_nanos());
                end_to_end_times.push(end_to_end_elapsed.as_nanos());
                final_cpu_agents = cpu_agents;
                final_gpu_agents = gpu_agents;
            }
        }

        let validation = validate(&final_cpu_agents, &final_gpu_agents)?;
        println!(
            "  validacao: {} | erro maximo: {:.8e} | CPU mediana: {:.3} ms | GPU total mediana: {:.3} ms",
            if validation.passed { "OK" } else { "FALHOU" },
            validation.max_absolute_error,
            nanos_to_ms(median(&cpu_times)),
            nanos_to_ms(median(&end_to_end_times)),
        );
        if !validation.passed {
            return Err(format!("validacao numerica falhou para {population} agentes").into());
        }

        let summary = TimingSummary {
            cpu_integration_median_ns: median(&cpu_times),
            gpu_upload_and_sync_median_ns: median(&upload_times),
            gpu_dispatch_encode_cpu_median_ns: median(&encode_times),
            gpu_compute_plus_readback_sync_median_ns: median(&compute_readback_times),
            gpu_end_to_end_median_ns: median(&end_to_end_times),
            speedup_cpu_over_gpu_end_to_end: median(&cpu_times) as f64
                / median(&end_to_end_times).max(1) as f64,
        };

        results.push(PopulationResult {
            population,
            validation,
            cpu_integration_ns: cpu_times,
            gpu_upload_and_sync_ns: upload_times,
            gpu_dispatch_encode_cpu_ns: encode_times,
            gpu_compute_plus_readback_sync_ns: compute_readback_times,
            gpu_end_to_end_ns: end_to_end_times,
            summary,
        });
    }

    let report = Report {
        format_version: 1,
        experiment: "GPU-1: integracao de movimento sem colisoes",
        methodology: "Cada populacao parte do mesmo estado deterministico. CPU executa p += v * dt; GPU executa a mesma operacao em compute shader. Um warmup e cinco repeticoes medidas por populacao. A validacao compara todas as posicoes GPU com a referencia CPU.",
        environment: Environment {
            adapter_name: info.name,
            vendor_id: info.vendor,
            device_id: info.device,
            device_type: format!("{:?}", info.device_type),
            backend: format!("{:?}", info.backend),
            max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            os: std::env::consts::OS.to_owned(),
            architecture: std::env::consts::ARCH.to_owned(),
            rustc_version: rustc_version(),
            crate_version: env!("CARGO_PKG_VERSION").to_owned(),
        },
        configuration: Configuration {
            timestep_seconds: DT,
            workgroup_size: WORKGROUP_SIZE,
            warmup_runs: WARMUPS,
            measured_repetitions: REPETITIONS,
            seed_description: "Deterministic arithmetic sequence; same initial values are cloned for CPU and GPU.",
            timing_notes: "upload_and_sync includes queue.write_buffer plus queue completion; dispatch_encode_cpu is CPU command encoding only; compute_plus_readback_sync includes GPU dispatch, buffer copy and mapping wait. No GPU timestamp-query feature is used, so shader-only time is not claimed. end_to_end includes upload, synchronization, dispatch, readback and decode is excluded.",
        },
        results,
    };

    fs::write(&output, serde_json::to_string_pretty(&report)?)?;
    println!("Relatorio JSON salvo em: {}", output.display());
    println!("GPU-1 concluido: todas as populacoes passaram na validacao.");
    Ok(())
}

fn make_agents(count: usize) -> Vec<Agent> {
    (0..count)
        .map(|index| {
            let i = index as u32;
            let x = ((i.wrapping_mul(37) % 10_007) as f32) * 0.125;
            let y = ((i.wrapping_mul(91).wrapping_add(17) % 8_191) as f32) * 0.125;
            let vx = (((i.wrapping_mul(13) % 101) as f32) - 50.0) * 0.01;
            let vy = (((i.wrapping_mul(29).wrapping_add(7) % 97) as f32) - 48.0) * 0.01;
            Agent {
                position: [x, y],
                velocity: [vx, vy],
            }
        })
        .collect()
}

fn integrate_cpu(agents: &mut [Agent]) {
    for agent in agents {
        agent.position[0] += agent.velocity[0] * DT;
        agent.position[1] += agent.velocity[1] * DT;
    }
}

fn encode_agents(agents: &[Agent]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(agents.len() * 16);
    for agent in agents {
        for value in agent.position.into_iter().chain(agent.velocity) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

fn decode_agents(bytes: &[u8], agents: &mut [Agent]) {
    for (index, agent) in agents.iter_mut().enumerate() {
        let offset = index * 16;
        agent.position = [
            f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()),
            f32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap()),
        ];
        agent.velocity = [
            f32::from_le_bytes(bytes[offset + 8..offset + 12].try_into().unwrap()),
            f32::from_le_bytes(bytes[offset + 12..offset + 16].try_into().unwrap()),
        ];
    }
}

fn validate(cpu: &[Agent], gpu: &[Agent]) -> Result<Validation, Box<dyn Error>> {
    if cpu.len() != gpu.len() {
        return Err("quantidade de agentes CPU e GPU difere".into());
    }
    let mut max_error = 0.0_f32;
    const TOLERANCE: f32 = 1.0e-5;
    for (expected, actual) in cpu.iter().zip(gpu) {
        max_error = max_error
            .max((expected.position[0] - actual.position[0]).abs())
            .max((expected.position[1] - actual.position[1]).abs())
            .max((expected.velocity[0] - actual.velocity[0]).abs())
            .max((expected.velocity[1] - actual.velocity[1]).abs());
    }
    Ok(Validation {
        passed: max_error <= TOLERANCE,
        compared_agents: cpu.len(),
        max_absolute_error: max_error,
        tolerance: TOLERANCE,
    })
}

fn uniform_bytes(dt: f32) -> [u8; 16] {
    let mut bytes = [0_u8; 16];
    bytes[..4].copy_from_slice(&dt.to_le_bytes());
    bytes
}

fn wait_for_submission(
    device: &wgpu::Device,
    submission: wgpu::SubmissionIndex,
) -> Result<(), Box<dyn Error>> {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: submission,
            timeout: Some(Duration::from_secs(60)),
        })
        .map_err(|error| format!("timeout/erro aguardando GPU: {error}"))?;
    Ok(())
}

fn map_readback<'a>(
    device: &wgpu::Device,
    buffer: &'a wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
) -> Result<wgpu::BufferView<'a>, Box<dyn Error>> {
    let slice = buffer.slice(..);
    let (sender, receiver) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    wait_for_submission(device, submission)?;
    receiver
        .recv_timeout(Duration::from_secs(60))
        .map_err(|error| format!("timeout aguardando readback: {error}"))?
        .map_err(|error| format!("falha ao mapear readback: {error}"))?;
    Ok(slice.get_mapped_range()?)
}

fn median(values: &[u128]) -> u128 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

fn nanos_to_ms(value: u128) -> f64 {
    value as f64 / 1_000_000.0
}

fn rustc_version() -> String {
    Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .unwrap_or_else(|| "unknown".to_owned())
}
