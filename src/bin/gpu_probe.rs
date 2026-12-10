use std::error::Error;
use std::sync::mpsc;

const INPUT_VALUE: u32 = 41;
const EXPECTED_VALUE: u32 = 42;

fn main() {
    if let Err(error) = pollster::block_on(run_probe()) {
        eprintln!("GPU probe falhou: {error}");
        std::process::exit(1);
    }
}

async fn run_probe() -> Result<(), Box<dyn Error>> {
    println!("Collision Lab | GPU-0 probe");
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());

    let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
    if adapters.is_empty() {
        return Err("nenhum adaptador wgpu foi encontrado; verifique drivers e suporte a Vulkan/DirectX/Metal".into());
    }

    println!("Adaptadores encontrados: {}", adapters.len());
    for (index, adapter) in adapters.iter().enumerate() {
        let info = adapter.get_info();
        println!(
            "  [{index}] {} | vendor: {:#06x} | device: {:#06x} | tipo: {:?} | backend: {:?}",
            info.name, info.vendor, info.device, info.device_type, info.backend
        );
    }

    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|error| format!("nao foi possivel selecionar um adaptador: {error}"))?;

    let info = adapter.get_info();
    println!();
    println!("Adaptador selecionado: {}", info.name);
    println!("Tipo: {:?} | backend: {:?}", info.device_type, info.backend);
    println!("Limite maximo de workgroups por dimensao: {}", adapter.limits().max_compute_workgroups_per_dimension);
    println!("Limite maximo de invocacoes por workgroup: {}", adapter.limits().max_compute_invocations_per_workgroup);

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("collision-lab-gpu-probe-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })
        .await
        .map_err(|error| format!("nao foi possivel criar o device: {error}"))?;

    let storage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu-probe-storage"),
        size: std::mem::size_of::<u32>() as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&storage, 0, &INPUT_VALUE.to_le_bytes());

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu-probe-readback"),
        size: std::mem::size_of::<u32>() as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gpu-probe-compute-shader"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
                @group(0) @binding(0)
                var<storage, read_write> value: array<u32>;

                @compute @workgroup_size(1)
                fn main() {
                    value[0] = value[0] + 1u;
                }
            "#
            .into(),
        ),
    });

    let bind_group_layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu-probe-bind-group-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<u32>() as u64),
                },
                count: None,
            }],
        });

    let pipeline_layout =
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu-probe-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gpu-probe-compute-pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gpu-probe-bind-group"),
        layout: &bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: storage.as_entire_binding(),
        }],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gpu-probe-command-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu-probe-compute-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(
        &storage,
        0,
        &readback,
        0,
        std::mem::size_of::<u32>() as u64,
    );

    let submission = queue.submit(Some(encoder.finish()));
    let slice = readback.slice(..);
    let (sender, receiver) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });

    device
        .poll(wgpu::PollType::Wait {
            submission_index: submission,
            timeout: None,
        })
        .map_err(|error| format!("erro ao aguardar a execucao GPU: {error}"))?;

    receiver
        .recv()
        .map_err(|error| format!("nao foi possivel receber o resultado do readback: {error}"))?
        .map_err(|error| format!("falha ao mapear o buffer de readback: {error}"))?;

    let mapped = slice.get_mapped_range()?;
    let result = u32::from_le_bytes(mapped[0..4].try_into()?);
    drop(mapped);
    readback.unmap();

    println!();
    println!("Entrada enviada: {INPUT_VALUE}");
    println!("Resultado lido: {result}");
    if result != EXPECTED_VALUE {
        return Err(format!(
            "resultado inesperado: esperado {EXPECTED_VALUE}, recebido {result}"
        )
        .into());
    }

    println!("GPU-0 VALIDADO: compute shader executado e resultado recuperado.");
    Ok(())
}
