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
const DT: f32 = 1.0 / 60.0;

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
    bind_group: wgpu::BindGroup,
    render_bind_group: wgpu::BindGroup,
    compute_pipeline: wgpu::ComputePipeline,
    render_pipeline: wgpu::RenderPipeline,
    population: u32,
}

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
                        (self.simulation_accumulator / f64::from(DT)).floor() as u32
                    };

                    match gpu.render(simulation_steps) {
                        Ok(rendered) => {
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
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("collision-lab-gpu-2-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
                default_queue: wgpu::QueueDescriptor::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            })
            .await
            .map_err(|error| format!("falha ao criar device: {error}"))?;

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
            label: Some("gpu-2-movement-compute"),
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
                    fn update_agents(@builtin(global_invocation_id) id: vec3<u32>) {
                        let index = id.x;
                        if (index >= arrayLength(&agents)) {
                            return;
                        }
                        var agent = agents[index];
                        agent.position = agent.position + agent.velocity * params.x;
                        let bound = params.y;
                        if (agent.position.x > bound) { agent.position.x = -bound; }
                        if (agent.position.x < -bound) { agent.position.x = bound; }
                        if (agent.position.y > bound) { agent.position.y = -bound; }
                        if (agent.position.y < -bound) { agent.position.y = bound; }
                        agents[index] = agent;
                    }
                "#
                .into(),
            ),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu-2-agent-bind-group-layout"),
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
            label: Some("gpu-2-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu-2-compute-pipeline"),
            layout: Some(&pipeline_layout),
            module: &compute_shader,
            entry_point: Some("update_agents"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu-2-agent-bind-group"),
            layout: &bind_group_layout,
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
            bind_group,
            render_bind_group,
            compute_pipeline,
            render_pipeline,
            population: population as u32,
        })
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

        if simulation_steps > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu-2-fixed-timestep-movement-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.compute_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            for _ in 0..simulation_steps {
                pass.dispatch_workgroups(self.population.div_ceil(WORKGROUP_SIZE), 1, 1);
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

fn write_test_results(app: &App) -> Result<(), Box<dyn Error>> {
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
    let (adapter_name, backend) = app
        .gpu
        .as_ref()
        .map(|gpu| (gpu.adapter_name.as_str(), format!("{:?}", gpu.backend)))
        .unwrap_or(("unknown", "unknown".to_string()));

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
    write_test_results(&app)?;
    Ok(())
}
