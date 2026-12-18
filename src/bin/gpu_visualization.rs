use std::{
    error::Error,
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{ElementState, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

const DEFAULT_POPULATION: usize = 100_000;
const WORKGROUP_SIZE: u32 = 256;
const CELL_SIZE: f32 = 0.009;
const GRID_WIDTH: u32 = 224;
const GRID_OFFSET: i32 = 112;
const GRID_CELL_COUNT: u32 = GRID_WIDTH * GRID_WIDTH;
const BUCKET_CAPACITY: u32 = 32;
const MAX_CANDIDATES: u32 = 72;
const RELAXATION: f32 = 0.8;
const DT: f32 = 1.0 / 60.0;
const MAX_SIMULATION_STEPS_PER_FRAME: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct Agent {
    position: [f32; 2],
    velocity: [f32; 2],
}

struct App {
    population: usize,
    window: Option<Arc<Window>>,
    gpu: Option<GpuState>,
    paused: bool,
    last_fps_update: Instant,
    last_frame_time: Instant,
    simulation_accumulator: f64,
    frames_since_update: u32,
    initialization_error: Option<String>,
    run_started_at: Option<Instant>,
    total_rendered_frames: u64,
    total_simulation_steps: u64,
    render_call_time_total: Duration,
    render_call_time_max: Duration,
    render_attempts: u64,
    surface_acquisition_misses: u64,
    total_paused: Duration,
    pause_started_at: Option<Instant>,
}

struct GpuState {
    surface: wgpu::Surface<'static>,
    adapter_name: String,
    backend: wgpu::Backend,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    _agent_buffer: wgpu::Buffer,
    _params_buffer: wgpu::Buffer,
    render_bind_group: wgpu::BindGroup,
    render_pipeline: wgpu::RenderPipeline,
    movement_pipeline: wgpu::ComputePipeline,
    insert_pipeline: wgpu::ComputePipeline,
    candidates_pipeline: wgpu::ComputePipeline,
    correction_pipeline: wgpu::ComputePipeline,
    apply_pipeline: wgpu::ComputePipeline,
    movement_bind_group: wgpu::BindGroup,
    grid_bind_group: wgpu::BindGroup,
    correction_bind_group: wgpu::BindGroup,
    bucket_counts_buffer: wgpu::Buffer,
    bucket_entries_buffer: wgpu::Buffer,
    candidate_counts_buffer: wgpu::Buffer,
    candidates_buffer: wgpu::Buffer,
    overflow_buffer: wgpu::Buffer,
    corrections_buffer: wgpu::Buffer,
    population: u32,
    timestamp_query_set: Option<wgpu::QuerySet>,
    timestamp_resolve_buffer: Option<wgpu::Buffer>,
    timestamp_readback_buffer: Option<wgpu::Buffer>,
    timestamp_period: f32,
    profiled_steps: u32,
}

const PROFILE_STEPS: u32 = 120;
const PROFILE_PASSES: [&str; 5] = [
    "movement",
    "grid_insert",
    "candidate_search",
    "correction",
    "apply_correction",
];

impl App {
    fn new(population: usize) -> Self {
        Self {
            population,
            window: None,
            gpu: None,
            paused: false,
            last_fps_update: Instant::now(),
            last_frame_time: Instant::now(),
            simulation_accumulator: 0.0,
            frames_since_update: 0,
            initialization_error: None,
            run_started_at: None,
            total_rendered_frames: 0,
            total_simulation_steps: 0,
            render_call_time_total: Duration::ZERO,
            render_call_time_max: Duration::ZERO,
            render_attempts: 0,
            surface_acquisition_misses: 0,
            total_paused: Duration::ZERO,
            pause_started_at: None,
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attributes = Window::default_attributes()
            .with_title("Collision Lab | GPU-2 | 100k entities")
            .with_inner_size(PhysicalSize::new(1280, 720));
        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                eprintln!("Falha ao criar janela: {error}");
                self.initialization_error = Some(format!("falha ao criar janela: {error}"));
                event_loop.exit();
                return;
            }
        };

        match pollster::block_on(GpuState::new(window.clone(), self.population)) {
            Ok(gpu) => {
                println!(
                    "GPU-2 iniciado: {} entidades | adaptador: {} | backend: {:?}",
                    self.population, gpu.adapter_name, gpu.backend
                );
                println!("Espaco: pausar/retomar | Esc: fechar");
                self.gpu = Some(gpu);
                self.last_frame_time = Instant::now();
                self.run_started_at = Some(self.last_frame_time);
                self.window = Some(window);
            }
            Err(error) => {
                eprintln!("Falha ao inicializar GPU-2: {error}");
                self.initialization_error = Some(format!("falha ao inicializar GPU-2: {error}"));
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = self.window.as_ref() else {
            return;
        };
        if window.id() != window_id {
            return;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.resize(size);
                }
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::Escape) => event_loop.exit(),
                    PhysicalKey::Code(KeyCode::Space) => {
                        self.paused = !self.paused;
                        if self.paused {
                            self.pause_started_at = Some(Instant::now());
                        } else if let Some(paused_at) = self.pause_started_at.take() {
                            self.total_paused += paused_at.elapsed();
                        }
                        if let Some(window) = self.window.as_ref() {
                            window.set_title(if self.paused {
                                "Collision Lab | GPU-2 | PAUSED"
                            } else {
                                "Collision Lab | GPU-2 | Running"
                            });
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(gpu) = self.gpu.as_mut() {
                    let now = Instant::now();
                    let frame_delta = now
                        .duration_since(self.last_frame_time)
                        .as_secs_f64()
                        .min(0.25);
                    self.last_frame_time = now;

                    let simulation_steps = if self.paused {
                        0
                    } else {
                        self.simulation_accumulator += frame_delta;
                        let max_backlog = f64::from(DT) * f64::from(MAX_SIMULATION_STEPS_PER_FRAME);
                        self.simulation_accumulator = self.simulation_accumulator.min(max_backlog);
                        (self.simulation_accumulator / f64::from(DT)).floor() as u32
                    };

                    let render_call_started = Instant::now();
                    let render_result = gpu.render(simulation_steps);
                    let render_call_elapsed = render_call_started.elapsed();
                    self.render_call_time_total += render_call_elapsed;
                    self.render_call_time_max = self.render_call_time_max.max(render_call_elapsed);
                    self.render_attempts += 1;
                    match render_result {
                        Ok(rendered) => {
                            if !rendered {
                                self.surface_acquisition_misses += 1;
                            }
                            if rendered {
                                self.total_rendered_frames += 1;
                                self.total_simulation_steps += u64::from(simulation_steps);
                                self.simulation_accumulator -=
                                    f64::from(simulation_steps) * f64::from(DT);
                            }
                            self.frames_since_update += u32::from(rendered);
                            let elapsed = self.last_fps_update.elapsed();
                            if elapsed >= Duration::from_secs(1) {
                                let fps = self.frames_since_update as f64 / elapsed.as_secs_f64();
                                window.set_title(&format!(
                                    "Collision Lab | GPU-2 | {} entities | {:.1} FPS{}",
                                    self.population,
                                    fps,
                                    if self.paused { " | PAUSED" } else { "" }
                                ));
                                self.frames_since_update = 0;
                                self.last_fps_update = Instant::now();
                            }
                        }
                        Err(error) => {
                            eprintln!("Erro ao renderizar frame: {error}");
                            event_loop.exit();
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

impl GpuState {
    async fn new(window: Arc<Window>, population: usize) -> Result<Self, Box<dyn Error>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(window.clone())?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                apply_limit_buckets: false,
            })
            .await
            .map_err(|error| format!("nenhum adaptador compativel com a janela: {error}"))?;

        let info = adapter.get_info();
        let timestamp_supported = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let required_features = if timestamp_supported {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("collision-lab-gpu-2-device"),
                required_features,
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
                default_queue: wgpu::QueueDescriptor::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            })
            .await
            .map_err(|error| format!("falha ao criar device: {error}"))?;

        let timestamp_query_set = timestamp_supported.then(|| {
            device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("gpu-2-compute-pass-timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: PROFILE_STEPS * PROFILE_PASSES.len() as u32 * 2,
            })
        });
        let timestamp_resolve_buffer = timestamp_supported.then(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu-2-timestamp-resolve"),
                size: u64::from(PROFILE_STEPS * PROFILE_PASSES.len() as u32 * 2) * 8,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        let timestamp_readback_buffer = timestamp_supported.then(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu-2-timestamp-readback"),
                size: u64::from(PROFILE_STEPS * PROFILE_PASSES.len() as u32 * 2) * 8,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let timestamp_period = queue.get_timestamp_period();

        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or("a superficie nao oferece configuracao compativel")?;
        config.width = size.width.max(1);
        config.height = size.height.max(1);
        surface.configure(&device, &config);

        let initial_agents = make_agents(population);
        let initial_bytes = encode_agents(&initial_agents);
        let agent_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-2-resident-agent-storage"),
            size: initial_bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&agent_buffer, 0, &initial_bytes);

        // dt, world half-extent, visual radius, reserved.
        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-2-simulation-params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&params_buffer, 0, &params_bytes());

        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu-collision-simulation-shader"),
            source: wgpu::ShaderSource::Wgsl(
                r#"
                    struct Agent { position: vec2<f32>, velocity: vec2<f32> };
                    @group(0) @binding(0) var<storage, read_write> agents: array<Agent>;
                    @group(0) @binding(1) var<uniform> params: vec4<f32>;

                    @group(1) @binding(0) var<storage, read_write> bucket_counts: array<atomic<u32>>;
                    @group(1) @binding(1) var<storage, read_write> bucket_entries: array<u32>;
                    @group(1) @binding(2) var<storage, read_write> candidate_counts: array<u32>;
                    @group(1) @binding(3) var<storage, read_write> candidates: array<u32>;
                    @group(1) @binding(4) var<storage, read_write> overflow: array<atomic<u32>>;
                    @group(2) @binding(0) var<storage, read_write> corrections: array<vec2<f32>>;

                    const CELL_SIZE: f32 = 0.009;
                    const GRID_WIDTH: u32 = 224u;
                    const GRID_OFFSET: i32 = 112;
                    const BUCKET_CAPACITY: u32 = 32u;
                    const MAX_CANDIDATES: u32 = 72u;
                    const DIAMETER: f32 = 0.009;
                    const DIAMETER_SQUARED: f32 = DIAMETER * DIAMETER;
                    const RELAXATION: f32 = 0.8;

                    fn cell_of(position: vec2<f32>) -> vec2<i32> {
                        return vec2<i32>(floor(position / CELL_SIZE));
                    }

                    @compute @workgroup_size(256)
                    fn update_agents(@builtin(global_invocation_id) id: vec3<u32>) {
                        let index = id.x;
                        if (index >= arrayLength(&agents)) { return; }
                        var agent = agents[index];
                        agent.position = agent.position + agent.velocity * params.x;
                        let bound = params.y;
                        if (agent.position.x > bound) { agent.position.x = -bound; }
                        if (agent.position.x < -bound) { agent.position.x = bound; }
                        if (agent.position.y > bound) { agent.position.y = -bound; }
                        if (agent.position.y < -bound) { agent.position.y = bound; }
                        agents[index] = agent;
                    }

                    @compute @workgroup_size(256)
                    fn insert_agents(@builtin(global_invocation_id) id: vec3<u32>) {
                        let index = id.x;
                        if (index >= arrayLength(&agents)) { return; }
                        let cell = cell_of(agents[index].position);
                        let bucket = u32(cell.x + GRID_OFFSET) + u32(cell.y + GRID_OFFSET) * GRID_WIDTH;
                        let slot = atomicAdd(&bucket_counts[bucket], 1u);
                        if (slot >= BUCKET_CAPACITY) {
                            atomicAdd(&overflow[0], 1u);
                            return;
                        }
                        bucket_entries[bucket * BUCKET_CAPACITY + slot] = index;
                    }

                    @compute @workgroup_size(256)
                    fn find_candidates(@builtin(global_invocation_id) id: vec3<u32>) {
                        let index = id.x;
                        if (index >= arrayLength(&agents)) { return; }
                        let position = agents[index].position;
                        let base_cell = cell_of(position);
                        var found = 0u;
                        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
                            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                                let target_cell = base_cell + vec2<i32>(dx, dy);
                                if (any(target_cell < vec2<i32>(-GRID_OFFSET, -GRID_OFFSET)) ||
                                    any(target_cell >= vec2<i32>(GRID_OFFSET, GRID_OFFSET))) {
                                    continue;
                                }
                                let bucket = u32(target_cell.x + GRID_OFFSET) +
                                    u32(target_cell.y + GRID_OFFSET) * GRID_WIDTH;
                                let count = min(atomicLoad(&bucket_counts[bucket]), BUCKET_CAPACITY);
                                for (var slot = 0u; slot < count; slot = slot + 1u) {
                                    let other = bucket_entries[bucket * BUCKET_CAPACITY + slot];
                                    if (other != index) {
                                        let delta = position - agents[other].position;
                                        if (dot(delta, delta) < DIAMETER_SQUARED) {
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

                    @compute @workgroup_size(256)
                    fn calculate_corrections(@builtin(global_invocation_id) id: vec3<u32>) {
                        let index = id.x;
                        if (index >= arrayLength(&agents)) { return; }
                        var total = vec2<f32>(0.0, 0.0);
                        let count = candidate_counts[index];
                        for (var slot = 0u; slot < count; slot = slot + 1u) {
                            let other = candidates[index * MAX_CANDIDATES + slot];
                            let delta = agents[index].position - agents[other].position;
                            let distance_squared = dot(delta, delta);
                            if (distance_squared >= DIAMETER_SQUARED) { continue; }
                            let distance = sqrt(distance_squared);
                            var normal: vec2<f32>;
                            if (distance_squared > 1.0e-12) {
                                normal = delta / distance;
                            } else {
                                let direction = select(-1.0, 1.0, index < other);
                                if (((index + other) & 1u) == 0u) {
                                    normal = vec2<f32>(direction, 0.0);
                                } else {
                                    normal = vec2<f32>(0.0, direction);
                                }
                            }
                            let penetration = DIAMETER - distance;
                            total = total + normal * penetration * 0.5 * RELAXATION;
                        }
                        corrections[index] = total;
                    }

                    @compute @workgroup_size(256)
                    fn apply_corrections(@builtin(global_invocation_id) id: vec3<u32>) {
                        let index = id.x;
                        if (index >= arrayLength(&agents)) { return; }
                        agents[index].position = agents[index].position + corrections[index];
                    }
                "#.into(),
            ),
        });

        let compute_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("gpu-collision-compute-layout"),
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
        let grid_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("gpu-collision-grid-layout"),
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
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let correction_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("gpu-collision-correction-layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("gpu-collision-pipeline-layout"),
                bind_group_layouts: &[
                    Some(&compute_bind_group_layout),
                    Some(&grid_bind_group_layout),
                    Some(&correction_bind_group_layout),
                ],
                immediate_size: 0,
            });

        let movement_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu-collision-movement-pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: Some("update_agents"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let insert_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu-spatial-hash-insert-pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: Some("insert_agents"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let candidates_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("gpu-spatial-hash-candidates-pipeline"),
                layout: Some(&compute_pipeline_layout),
                module: &compute_shader,
                entry_point: Some("find_candidates"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let correction_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("gpu-collision-correction-pipeline"),
                layout: Some(&compute_pipeline_layout),
                module: &compute_shader,
                entry_point: Some("calculate_corrections"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let apply_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu-collision-apply-pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: Some("apply_corrections"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let movement_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu-collision-movement-bind-group"),
            layout: &compute_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: agent_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        let bucket_counts_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-collision-bucket-counts"),
            size: u64::from(GRID_CELL_COUNT) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bucket_entries_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-collision-bucket-entries"),
            size: u64::from(GRID_CELL_COUNT) * u64::from(BUCKET_CAPACITY) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let candidate_counts_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-collision-candidate-counts"),
            size: u64::from(population as u32) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let candidates_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-collision-candidates"),
            size: u64::from(population as u32) * u64::from(MAX_CANDIDATES) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let overflow_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-collision-overflow"),
            size: 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let corrections_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-collision-corrections"),
            size: u64::from(population as u32) * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let grid_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu-collision-grid-bind-group"),
            layout: &grid_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bucket_counts_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bucket_entries_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: candidate_counts_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: candidates_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: overflow_buffer.as_entire_binding(),
                },
            ],
        });
        let correction_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu-collision-correction-bind-group"),
            layout: &correction_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: corrections_buffer.as_entire_binding(),
            }],
        });

        let render_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("gpu-2-render-bind-group-layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("gpu-2-render-pipeline-layout"),
                bind_group_layouts: &[Some(&render_bind_group_layout)],
                immediate_size: 0,
            });
        let render_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu-2-render-bind-group"),
            layout: &render_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: agent_buffer.as_entire_binding(),
            }],
        });

        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu-2-instanced-render-shader"),
            source: wgpu::ShaderSource::Wgsl(
                r#"
                    struct Agent {
                        position: vec2<f32>,
                        velocity: vec2<f32>,
                    };
                    @group(0) @binding(0)
                    var<storage, read> agents: array<Agent>;

                    struct VertexOutput {
                        @builtin(position) clip_position: vec4<f32>,
                        @location(0) local_position: vec2<f32>,
                        @location(1) color: vec3<f32>,
                    };

                    @vertex
                    fn vs_main(
                        @builtin(vertex_index) vertex_index: u32,
                        @builtin(instance_index) instance_index: u32
                    ) -> VertexOutput {
                        let corners = array<vec2<f32>, 6>(
                            vec2<f32>(-1.0, -1.0),
                            vec2<f32>( 1.0, -1.0),
                            vec2<f32>(-1.0,  1.0),
                            vec2<f32>(-1.0,  1.0),
                            vec2<f32>( 1.0, -1.0),
                            vec2<f32>( 1.0,  1.0)
                        );
                        let agent = agents[instance_index];
                        let corner = corners[vertex_index];
                        let radius = 0.0045;
                        var output: VertexOutput;
                        output.clip_position = vec4<f32>(
                            agent.position + corner * radius, 0.0, 1.0
                        );
                        output.local_position = corner;
                        let hue = f32(instance_index % 3u);
                        output.color = select(
                            vec3<f32>(0.25, 0.75, 1.0),
                            select(
                                vec3<f32>(1.0, 0.55, 0.2),
                                vec3<f32>(0.45, 1.0, 0.45),
                                hue > 1.5
                            ),
                            hue > 0.5
                        );
                        return output;
                    }

                    @fragment
                    fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
                        let distance_from_center = length(input.local_position);
                        if (distance_from_center > 1.0) {
                            discard;
                        }
                        let edge = 1.0 - smoothstep(0.82, 1.0, distance_from_center);
                        return vec4<f32>(input.color * (0.65 + 0.35 * edge), 1.0);
                    }
                "#
                .into(),
            ),
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gpu-2-instanced-render-pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &render_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // Keep the render bind group alive with the GPU state.
        Ok(Self {
            surface,
            adapter_name: info.name,
            backend: info.backend,
            device,
            queue,
            config,
            _agent_buffer: agent_buffer,
            _params_buffer: params_buffer,
            render_bind_group,
            render_pipeline,
            movement_pipeline,
            insert_pipeline,
            candidates_pipeline,
            correction_pipeline,
            apply_pipeline,
            movement_bind_group,
            grid_bind_group,
            correction_bind_group,
            bucket_counts_buffer,
            bucket_entries_buffer,
            candidate_counts_buffer,
            candidates_buffer,
            overflow_buffer,
            corrections_buffer,
            population: population as u32,
            timestamp_query_set,
            timestamp_resolve_buffer,
            timestamp_readback_buffer,
            timestamp_period,
            profiled_steps: 0,
        })
    }

    fn collect_timestamp_results(&mut self) -> Result<serde_json::Value, Box<dyn Error>> {
        let Some(query_set) = self.timestamp_query_set.as_ref() else {
            return Ok(serde_json::json!({
                "supported": false,
                "reason": "adapter_does_not_support_timestamp_query"
            }));
        };
        let query_count = self.profiled_steps * PROFILE_PASSES.len() as u32 * 2;
        if query_count == 0 {
            return Ok(serde_json::json!({
                "supported": true,
                "sampled_simulation_steps": 0,
                "passes": {}
            }));
        }

        let resolve_buffer = self.timestamp_resolve_buffer.as_ref().unwrap();
        let readback_buffer = self.timestamp_readback_buffer.as_ref().unwrap();
        let byte_count = u64::from(query_count) * 8;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu-2-timestamp-resolve-encoder"),
            });
        encoder.resolve_query_set(query_set, 0..query_count, resolve_buffer, 0);
        encoder.copy_buffer_to_buffer(resolve_buffer, 0, readback_buffer, 0, byte_count);
        self.queue.submit([encoder.finish()]);

        let slice = readback_buffer.slice(0..byte_count);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        receiver.recv()??;
        let mapped = slice.get_mapped_range()?;
        let timestamps: Vec<u64> = mapped
            .chunks_exact(8)
            .map(|chunk| u64::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        drop(mapped);
        readback_buffer.unmap();

        let mut totals_ns = [0.0_f64; 5];
        for step in 0..self.profiled_steps as usize {
            for pass in 0..5 {
                let index = step * 10 + pass * 2;
                let ticks = timestamps[index + 1].saturating_sub(timestamps[index]);
                totals_ns[pass] += ticks as f64 * f64::from(self.timestamp_period);
            }
        }
        let samples = f64::from(self.profiled_steps);
        let averages_us: Vec<f64> = totals_ns
            .iter()
            .map(|value| value / samples / 1000.0)
            .collect();
        let total_us: f64 = averages_us.iter().sum();
        let mut passes = serde_json::Map::new();
        for (index, name) in PROFILE_PASSES.iter().enumerate() {
            passes.insert((*name).to_string(), serde_json::json!({
                "average_microseconds_per_step": averages_us[index],
                "share_of_five_passes_percent": if total_us > 0.0 { averages_us[index] / total_us * 100.0 } else { 0.0 }
            }));
        }
        Ok(serde_json::json!({
            "supported": true,
            "sampled_simulation_steps": self.profiled_steps,
            "timestamp_period_nanoseconds": self.timestamp_period,
            "passes": passes,
            "average_total_compute_microseconds_per_step": total_us
        }))
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.device, &self.config);
    }

    fn reconfigure(&mut self) {
        self.surface.configure(&self.device, &self.config);
    }

    fn render(&mut self, simulation_steps: u32) -> Result<bool, &'static str> {
        let (frame, reconfigure_after_present) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(false);
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.reconfigure();
                return Ok(false);
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err("erro de validacao ao adquirir a superficie");
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu-2-frame-encoder"),
            });

        for _ in 0..simulation_steps {
            let profile_step = self.profiled_steps;
            let profile_base = profile_step * PROFILE_PASSES.len() as u32 * 2;
            {
                let timestamp_writes = self.timestamp_query_set.as_ref().and_then(|query_set| {
                    (profile_step < PROFILE_STEPS).then_some(wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(profile_base),
                        end_of_pass_write_index: Some(profile_base + 1),
                    })
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gpu-collision-movement-pass"),
                    timestamp_writes,
                });
                pass.set_pipeline(&self.movement_pipeline);
                pass.set_bind_group(0, &self.movement_bind_group, &[]);
                pass.set_bind_group(1, &self.grid_bind_group, &[]);
                pass.set_bind_group(2, &self.correction_bind_group, &[]);
                pass.dispatch_workgroups(self.population.div_ceil(WORKGROUP_SIZE), 1, 1);
            }
            encoder.clear_buffer(&self.bucket_counts_buffer, 0, None);
            encoder.clear_buffer(&self.overflow_buffer, 0, None);
            {
                let timestamp_writes = self.timestamp_query_set.as_ref().and_then(|query_set| {
                    (profile_step < PROFILE_STEPS).then_some(wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(profile_base + 2),
                        end_of_pass_write_index: Some(profile_base + 3),
                    })
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gpu-collision-grid-insert-pass"),
                    timestamp_writes,
                });
                pass.set_pipeline(&self.insert_pipeline);
                pass.set_bind_group(0, &self.movement_bind_group, &[]);
                pass.set_bind_group(1, &self.grid_bind_group, &[]);
                pass.set_bind_group(2, &self.correction_bind_group, &[]);
                pass.dispatch_workgroups(self.population.div_ceil(WORKGROUP_SIZE), 1, 1);
            }
            {
                let timestamp_writes = self.timestamp_query_set.as_ref().and_then(|query_set| {
                    (profile_step < PROFILE_STEPS).then_some(wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(profile_base + 4),
                        end_of_pass_write_index: Some(profile_base + 5),
                    })
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gpu-collision-candidate-pass"),
                    timestamp_writes,
                });
                pass.set_pipeline(&self.candidates_pipeline);
                pass.set_bind_group(0, &self.movement_bind_group, &[]);
                pass.set_bind_group(1, &self.grid_bind_group, &[]);
                pass.set_bind_group(2, &self.correction_bind_group, &[]);
                pass.dispatch_workgroups(self.population.div_ceil(WORKGROUP_SIZE), 1, 1);
            }
            {
                let timestamp_writes = self.timestamp_query_set.as_ref().and_then(|query_set| {
                    (profile_step < PROFILE_STEPS).then_some(wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(profile_base + 6),
                        end_of_pass_write_index: Some(profile_base + 7),
                    })
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gpu-collision-correction-pass"),
                    timestamp_writes,
                });
                pass.set_pipeline(&self.correction_pipeline);
                pass.set_bind_group(0, &self.movement_bind_group, &[]);
                pass.set_bind_group(1, &self.grid_bind_group, &[]);
                pass.set_bind_group(2, &self.correction_bind_group, &[]);
                pass.dispatch_workgroups(self.population.div_ceil(WORKGROUP_SIZE), 1, 1);
            }
            {
                let timestamp_writes = self.timestamp_query_set.as_ref().and_then(|query_set| {
                    (profile_step < PROFILE_STEPS).then_some(wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(profile_base + 8),
                        end_of_pass_write_index: Some(profile_base + 9),
                    })
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gpu-collision-apply-pass"),
                    timestamp_writes,
                });
                pass.set_pipeline(&self.apply_pipeline);
                pass.set_bind_group(0, &self.movement_bind_group, &[]);
                pass.set_bind_group(1, &self.grid_bind_group, &[]);
                pass.set_bind_group(2, &self.correction_bind_group, &[]);
                pass.dispatch_workgroups(self.population.div_ceil(WORKGROUP_SIZE), 1, 1);
            }
            if profile_step < PROFILE_STEPS && self.timestamp_query_set.is_some() {
                self.profiled_steps += 1;
            }
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gpu-2-render-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.025,
                            g: 0.035,
                            b: 0.055,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.render_pipeline);
            pass.set_bind_group(0, &self.render_bind_group, &[]);
            pass.draw(0..6, 0..self.population);
        }

        self.queue.submit([encoder.finish()]);
        self.queue.present(frame);
        if reconfigure_after_present {
            self.reconfigure();
        }
        Ok(true)
    }
}

fn write_test_results(app: &mut App) -> Result<(), Box<dyn Error>> {
    let Some(started_at) = app.run_started_at else {
        return Ok(());
    };
    let elapsed = started_at.elapsed();
    let paused = app.total_paused
        + app
            .pause_started_at
            .map(|time| time.elapsed())
            .unwrap_or(Duration::ZERO);
    let active_seconds = elapsed.saturating_sub(paused).as_secs_f64();
    let elapsed_seconds = elapsed.as_secs_f64();
    let average_fps = if elapsed_seconds > 0.0 {
        app.total_rendered_frames as f64 / elapsed_seconds
    } else {
        0.0
    };
    let average_ups = if active_seconds > 0.0 {
        app.total_simulation_steps as f64 / active_seconds
    } else {
        0.0
    };
    let average_render_call_us = if app.render_attempts > 0 {
        app.render_call_time_total.as_secs_f64() * 1_000_000.0 / app.render_attempts as f64
    } else {
        0.0
    };
    let (adapter_name, backend) = app
        .gpu
        .as_ref()
        .map(|gpu| (gpu.adapter_name.clone(), format!("{:?}", gpu.backend)))
        .unwrap_or_else(|| ("unknown".to_string(), "unknown".to_string()));
    let gpu_profiling = match app.gpu.as_mut() {
        Some(gpu) => gpu.collect_timestamp_results()?,
        None => serde_json::json!({"supported": false, "reason": "gpu_not_initialized"}),
    };

    let timestamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();

    let results = serde_json::json!({
        "schema_version": 1,
        "test": "gpu-2-fixed-timestep-visualization",
        "timestamp_unix_seconds": timestamp,
        "population": app.population,
        "hardware": {
            "adapter": adapter_name,
            "backend": backend
        },
        "simulation": {
            "fixed_timestep_seconds": DT,
            "target_updates_per_second": 1.0 / f64::from(DT),
            "total_steps": app.total_simulation_steps,
            "average_updates_per_second_while_unpaused": average_ups,
            "frame_delta_cap_seconds": 0.25
        },
        "rendering": {
            "total_presented_frames": app.total_rendered_frames,
            "average_fps_over_wall_time": average_fps
        },
        "cpu_frame_submission_profiling": {
            "render_attempts": app.render_attempts,
            "surface_acquisition_misses": app.surface_acquisition_misses,
            "average_render_call_microseconds": average_render_call_us,
            "max_render_call_microseconds": app.render_call_time_max.as_secs_f64() * 1_000_000.0,
            "note": "CPU wall time inside render(): surface acquisition, command encoding, queue submission and present; GPU execution after submission is asynchronous."
        },
        "gpu_compute_profiling": gpu_profiling,
        "duration": {
            "total_seconds": elapsed_seconds,
            "paused_seconds": paused.as_secs_f64(),
            "active_seconds": active_seconds
        },
        "controls": {
            "pause_key": "Space",
            "exit_key": "Escape"
        }
    });

    let path = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "gpu-visualization-results.json".to_string());
    std::fs::write(&path, serde_json::to_string_pretty(&results)?)?;
    println!("Resultados do teste salvos em: {path}");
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

fn encode_agents(agents: &[Agent]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(agents.len() * 16);
    for agent in agents {
        for value in agent.position.into_iter().chain(agent.velocity) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

fn params_bytes() -> [u8; 16] {
    let mut bytes = [0_u8; 16];
    bytes[0..4].copy_from_slice(&DT.to_le_bytes());
    bytes[4..8].copy_from_slice(&1.0_f32.to_le_bytes());
    bytes[8..12].copy_from_slice(&0.0045_f32.to_le_bytes());
    bytes
}

fn main() -> Result<(), Box<dyn Error>> {
    let population = std::env::args()
        .nth(1)
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(DEFAULT_POPULATION);
    if population == 0 || population > 1_000_000 {
        return Err("populacao deve estar entre 1 e 1.000.000".into());
    }

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(population);
    event_loop.run_app(&mut app)?;
    if let Some(error) = app.initialization_error.as_ref() {
        return Err(error.clone().into());
    }
    write_test_results(&mut app)?;
    Ok(())
}
