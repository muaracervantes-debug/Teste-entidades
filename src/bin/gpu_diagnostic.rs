use serde_json::{Value, json};
use std::{
    env, fs,
    path::PathBuf,
    sync::mpsc,
    collections::BTreeMap,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use wgpu::util::DeviceExt;

#[rustfmt::skip]
const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> values: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&values)) { values[i] = values[i] ^ 0xA5A5A5A5u; }
}
"#;

#[rustfmt::skip]
fn main() {
    let path = env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("gpu-diagnostic-complete.json"));
    let total = Instant::now();
    let mut r = json!({
        "schema_version": 1, "experiment": "GPU Diagnostic & Audit",
        "started_unix_ms": now_ms(),
        "program": {"package": env!("CARGO_PKG_NAME"), "version": env!("CARGO_PKG_VERSION"), "os": env::consts::OS, "arch": env::consts::ARCH},
        "adapters": [], "selected_adapter": null, "features": null, "limits": null,
        "downlevel_capabilities": null, "buffer_audit": [], "shader_audit": {},
        "dispatch_audit": {}, "timings": {}, "errors": [], "warnings": [],
        "final_status": "running",
        "scope_note": "Executa sondas GPU independentes; nao instrumenta automaticamente os recursos internos dos algoritmos de colisao."
    });
    save(&path, &r);
    let result = pollster::block_on(run(&mut r, &path));
    match result {
        Ok(()) => r["final_status"] = json!("completed"),
        Err(e) => { r["errors"].as_array_mut().unwrap().push(json!({"stage":"gpu_diagnostic","severity":"fatal","message":e})); r["final_status"] = json!("failed"); }
    }
    r["finished_unix_ms"] = json!(now_ms());
    save(&path, &r);
    println!("Relatorio: {}", path.display());
    println!("Status: {}", r["final_status"]);
    if r["final_status"] != "completed" { std::process::exit(1); }
}

#[rustfmt::skip]
async fn run(r: &mut Value, path: &PathBuf) -> Result<(), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
    if adapters.is_empty() { return Err("Nenhum adaptador wgpu encontrado.".into()); }

    let mut list = Vec::new();
    for (i, a) in adapters.iter().enumerate() {
        let info = a.get_info();
        let l = a.limits();
        list.push(json!({
            "index": i, "name": info.name, "vendor_id": info.vendor, "device_id": info.device,
            "device_type": format!("{:?}", info.device_type), "backend": format!("{:?}", info.backend),
            "driver": info.driver, "driver_info": info.driver_info,
            "features": format!("{:?}", a.features()), "limits": limits_json(&l),
            "downlevel": format!("{:?}", a.get_downlevel_capabilities())
        }));
    }
    r["adapters"] = json!(list);
    // Agrupa observacoes com a mesma identidade declarada pelo driver; nao presume
    // que entradas repetidas sejam dispositivos fisicos diferentes.
    let mut inventory: BTreeMap<String, Value> = BTreeMap::new();
    for item in r["adapters"].as_array().into_iter().flatten() {
        let key = format!("{}|{}|{}|{}",
            item["name"].as_str().unwrap_or(""),
            item["vendor_id"].as_u64().unwrap_or(0),
            item["device_id"].as_u64().unwrap_or(0),
            item["device_type"].as_str().unwrap_or(""));
        let entry = inventory.entry(key).or_insert_with(|| json!({
            "name":item["name"], "vendor_id":item["vendor_id"],
            "device_id":item["device_id"], "device_type":item["device_type"],
            "observation_count":0, "backends":[]
        }));
        entry["observation_count"] = json!(entry["observation_count"].as_u64().unwrap_or(0)+1);
        let backend = item["backend"].as_str().unwrap_or("");
        let backends = entry["backends"].as_array_mut().unwrap();
        if !backends.iter().any(|v| v.as_str()==Some(backend)) {
            backends.push(json!(backend));
        }
    }
    r["adapter_inventory"] = json!(inventory.into_values().collect::<Vec<_>>());
    r["adapter_inventory_note"] = json!("Agrupamento por nome/vendor/device/type reportados; observacoes por backend permanecem listadas em adapters e nao equivalem necessariamente a GPUs fisicas distintas.");
    save(path, r);

    let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false, compatible_surface: None, apply_limit_buckets: false,
    }).await.map_err(|e| format!("Selecao do adaptador falhou: {e}"))?;
    let info = adapter.get_info();
    let limits = adapter.limits();
    r["selected_adapter"] = json!({
        "name": info.name, "vendor_id": info.vendor, "device_id": info.device,
        "device_type": format!("{:?}", info.device_type), "backend": format!("{:?}", info.backend),
        "driver": info.driver, "driver_info": info.driver_info
    });
    r["features"] = json!(format!("{:?}", adapter.features()));
    r["limits"] = limits_json(&limits);
    r["downlevel_capabilities"] = json!(format!("{:?}", adapter.get_downlevel_capabilities()));
    save(path, r);

    let t = Instant::now();
    let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gpu-diagnostic-device"), required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(), memory_hints: wgpu::MemoryHints::MemoryUsage,
        trace: wgpu::Trace::Off, default_queue: wgpu::QueueDescriptor::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }).await.map_err(|e| format!("Criacao de device/queue falhou: {e}"))?;
    r["timings"]["request_device_ms"] = json!(t.elapsed().as_secs_f64()*1000.0);

    let t = Instant::now();
    let shader_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gpu-diagnostic-shader"), source: wgpu::ShaderSource::Wgsl(SHADER.into())
    });
    let info = shader.get_compilation_info().await;
    let shader_error = shader_scope.pop().await.map(|e| e.to_string());
    let messages: Vec<Value> = info.messages.iter().map(|m| json!({
        "type": format!("{:?}", m.message_type), "message": m.message,
        "line": m.location.as_ref().map(|loc| loc.line_number), "column": m.location.as_ref().map(|loc| loc.line_position),
        "offset": m.location.as_ref().map(|loc| loc.offset), "length": m.location.as_ref().map(|loc| loc.length)
    })).collect();
    let has_compile_error = info.messages.iter().any(|m| matches!(m.message_type, wgpu::CompilationMessageType::Error));
    r["shader_audit"] = json!({"messages":messages, "validation_error":shader_error,
        "status":if has_compile_error || shader_error.is_some() {"failed"} else {"passed"}});
    r["timings"]["shader_compile_ms"] = json!(t.elapsed().as_secs_f64()*1000.0);
    save(path, r);
    if has_compile_error || r["shader_audit"]["validation_error"].is_string() {
        return Err("Shader WGSL sintetico falhou; ver shader_audit.".into());
    }

    let t = Instant::now();
    let pipeline_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gpu-diagnostic-pipeline"), layout: None, module: &shader,
        entry_point: Some("main"), compilation_options: Default::default(), cache: None,
    });
    let pipeline_error = pipeline_scope.pop().await.map(|e| e.to_string());
    r["shader_audit"]["pipeline_validation_error"] = json!(pipeline_error);
    r["timings"]["pipeline_creation_ms"] = json!(t.elapsed().as_secs_f64()*1000.0);
    save(path, r);
    if r["shader_audit"]["pipeline_validation_error"].is_string() {
        return Err("Criacao do compute pipeline falhou; ver shader_audit.".into());
    }

    let max_binding = limits.max_storage_buffer_binding_size as u64;
    let max_buffer = limits.max_buffer_size.min(max_binding);
    let mut buffers = Vec::new();
    for size in [4_u64, 256, 4096, 1_048_576] {
        if size > max_buffer {
            buffers.push(json!({"size_bytes":size,"status":"skipped_limit","max_allowed_bytes":max_buffer}));
            continue;
        }
        let buffer_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-diagnostic-buffer-probe"), size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let err = buffer_scope.pop().await.map(|e| e.to_string());
        buffers.push(json!({"size_bytes":size,"status":if err.is_some() {"failed"} else {"created"},"validation_error":err}));
        drop(b);
        r["buffer_audit"] = json!(buffers);
        save(path, r);
    }
    r["buffer_audit"] = json!(buffers);
    save(path, r);

    // Deterministic compute + readback verifies shader execution, binding, dispatch and mapping.
    let t = Instant::now();
    const N: u32 = 1024;
    let input: Vec<u32> = (0..N).collect();
    let storage = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gpu-diagnostic-storage"), contents: bytemuck::cast_slice(&input),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu-diagnostic-readback"), size: N as u64*4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gpu-diagnostic-bind-group"), layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding:0, resource:storage.as_entire_binding() }],
    });
    let dispatch_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {label:Some("gpu-diagnostic-encoder")});
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("gpu-diagnostic-pass"),timestamp_writes:None});
        pass.set_pipeline(&pipeline); pass.set_bind_group(0,&bind,&[]); pass.dispatch_workgroups(N.div_ceil(64),1,1);
    }
    encoder.copy_buffer_to_buffer(&storage,0,&readback,0,N as u64*4);
    let submission = queue.submit([encoder.finish()]);
    let validation_error = dispatch_scope.pop().await.map(|e|e.to_string());
    let slice = readback.slice(..);
    let (tx,rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read,move |v|{let _=tx.send(v);});
    let poll_error = device.poll(wgpu::PollType::Wait {submission_index:submission,timeout:Some(Duration::from_secs(30))}).err().map(|e|e.to_string());
    let map_result = rx.recv_timeout(Duration::from_secs(30)).map_err(|e|e.to_string())
        .and_then(|v|v.map_err(|e|e.to_string()));
    let mut mismatches=0_u32; let mut first=None; let mut checksum=0_u64;
    let mut map_range_error: Option<String> = None;
    if poll_error.is_none() && map_result.is_ok() {
        match slice.get_mapped_range() {
            Ok(mapped) => {
                for (i,c) in mapped.chunks_exact(4).enumerate() {
                    let got=u32::from_le_bytes(c.try_into().unwrap());
                    let expected=input[i]^0xA5A5A5A5;
                    checksum=checksum.wrapping_add(got as u64);
                    if got!=expected {mismatches+=1;if first.is_none(){first=Some(json!({"index":i,"expected":expected,"actual":got}));}}
                }
                drop(mapped);
                readback.unmap();
            }
            Err(e) => {
                map_range_error = Some(e.to_string());
            }
        }
    }
    let map_error = map_result.err();
    let passed = validation_error.is_none() && poll_error.is_none() && map_error.is_none() && map_range_error.is_none() && mismatches==0;
    r["dispatch_audit"] = json!({
        "element_count":N,"workgroup_size":64,"workgroups":[N.div_ceil(64),1,1],
        "validation_error":validation_error,"poll_error":poll_error,"map_error":map_error,
        "map_range_error":map_range_error,
        "mismatch_count":mismatches,"first_mismatch":first,"output_checksum":checksum,
        "status":if passed {"passed"} else {"failed"}
    });
    r["timings"]["dispatch_and_readback_ms"] = json!(t.elapsed().as_secs_f64()*1000.0);
    r["timings"]["total_ms"] = json!(total.elapsed().as_secs_f64()*1000.0);
    r["warnings"] = json!([
        "wgpu nao fornece memoria fisica livre/uso global de VRAM de forma portavel.",
        "A sonda valida um shader sintetico; nao compila automaticamente todos os shaders dos experimentos.",
        "A sonda nao executa CSR nem overlap resolution: esses dados devem ser adicionados em uma etapa de instrumentacao especifica.",
        "O tempo medido inclui submissao, espera e readback; nao e uma medicao isolada do tempo de execucao na GPU.",
        "features lista recursos suportados pelo adaptador; o device foi criado sem recursos opcionais habilitados.",
        "limits lista limites reportados pelo adaptador; o device foi solicitado com wgpu::Limits::default().",
        "buffer_audit confirma ausencia de erro de validacao na criacao, nao reserva fisica nem consumo efetivo de VRAM."
    ]);
    save(path,r);
    if !passed {return Err("Dispatch, validacao ou readback falhou; ver dispatch_audit.".into());}
    Ok(())
}

#[rustfmt::skip]
fn limits_json(l: &wgpu::Limits) -> Value {
    json!({
        "max_bind_groups":l.max_bind_groups,"max_bindings_per_bind_group":l.max_bindings_per_bind_group,
        "max_storage_buffers_per_shader_stage":l.max_storage_buffers_per_shader_stage,
        "max_uniform_buffers_per_shader_stage":l.max_uniform_buffers_per_shader_stage,
        "max_uniform_buffer_binding_size":l.max_uniform_buffer_binding_size,
        "max_storage_buffer_binding_size":l.max_storage_buffer_binding_size,
        "max_buffer_size":l.max_buffer_size,
        "max_compute_workgroup_storage_size":l.max_compute_workgroup_storage_size,
        "max_compute_invocations_per_workgroup":l.max_compute_invocations_per_workgroup,
        "max_compute_workgroup_size_x":l.max_compute_workgroup_size_x,
        "max_compute_workgroup_size_y":l.max_compute_workgroup_size_y,
        "max_compute_workgroup_size_z":l.max_compute_workgroup_size_z,
        "max_compute_workgroups_per_dimension":l.max_compute_workgroups_per_dimension
    })
}
#[rustfmt::skip]
fn save(path:&PathBuf,r:&Value){if let Some(p)=path.parent(){if !p.as_os_str().is_empty(){let _=fs::create_dir_all(p);}}if let Ok(s)=serde_json::to_string_pretty(r){let _=fs::write(path,s);}}
#[rustfmt::skip]
fn now_ms()->u128{SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis()}
