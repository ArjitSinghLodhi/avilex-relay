use crate::config::{AppConfig, ModelRole, PinnedModelFiles, PinnedRole, RoleModelConfig};
use llama_cpp_2::llama_backend::LlamaBackend;
use nvml_wrapper::Nvml;
use sysinfo::System;

pub(crate) fn run_startup_preflight(
    backend: &LlamaBackend,
    config: &AppConfig,
    pinned: &PinnedModelFiles,
) {
    let total_vram_mb = query_total_vram_mb(config.gpu_index);
    let mut sys = System::new_all().expect("Failed to initialize sysinfo::System");
    sys.refresh_memory();
    let available_ram_mb = sys.available_memory() / (1024 * 1024);

    if let (Some(vision_cfg), Some(vision_pin)) = (&config.vision_parser, &pinned.vision_parser) {
        verify_role(
            ModelRole::VisionParser,
            backend,
            vision_cfg,
            vision_pin,
            total_vram_mb,
            available_ram_mb,
            config.vram_safety_margin_mb,
        );
    }
    verify_role(
        ModelRole::MainChat,
        backend,
        &config.main_chat,
        &pinned.main_chat,
        total_vram_mb,
        available_ram_mb,
        config.vram_safety_margin_mb,
    );
}

fn query_total_vram_mb(gpu_index: u32) -> u64 {
    let nvml = Nvml::init().unwrap_or_else(|err| panic!("NVML initialization failed: {err}"));
    let device = nvml
        .device_by_index(gpu_index)
        .unwrap_or_else(|err| panic!("No CUDA GPU found at index {gpu_index}: {err}"));
    let mem = device
        .memory_info()
        .unwrap_or_else(|err| panic!("Failed to query GPU {gpu_index} memory info: {err}"));
    mem.total / (1024 * 1024)
}

fn verify_role(
    role: ModelRole,
    backend: &LlamaBackend,
    cfg: &RoleModelConfig,
    pinned: &PinnedRole,
    total_vram_mb: u64,
    available_ram_mb: u64,
    safety_margin_mb: u64,
) {
    let geometry = crate::memory::inspect_model_geometry(backend, &pinned.model_fd_path)
        .unwrap_or_else(|err| panic!("[{role}] {err}"));
    let total_layers = geometry.total_layers;

    assert!(
        cfg.gpu_layers <= total_layers,
        "[{role}] gpu_layers ({}) exceeds model's total layer count ({total_layers})",
        cfg.gpu_layers
    );
    assert!(
        cfg.fallback_gpu_layers <= total_layers,
        "[{role}] fallback_gpu_layers ({}) exceeds model's total layer count ({total_layers})",
        cfg.fallback_gpu_layers
    );

    let model_mb = (pinned.model_bytes + pinned.mmproj_bytes) / (1024 * 1024);
    let total_kv_mb = geometry.kv_cache_mb(cfg.ctx_size);
    let cpu_ratio = if total_layers == 0 {
        1.0
    } else {
        (total_layers.saturating_sub(cfg.gpu_layers)) as f64 / total_layers as f64
    };
    let cpu_kv_mb = if cfg.kv_offload && cfg.gpu_layers > 0 {
        (total_kv_mb as f64 * cpu_ratio).ceil() as u64
    } else {
        total_kv_mb
    };
    let estimated_cpu_ram_mb = (model_mb as f64 * cpu_ratio).ceil() as u64 + cpu_kv_mb + 256;

    assert!(
        estimated_cpu_ram_mb <= cfg.max_ram_mb,
        "[{role}] estimated CPU RAM ({estimated_cpu_ram_mb} MB) exceeds configured max_ram_mb ({} MB)",
        cfg.max_ram_mb
    );
    assert!(
        estimated_cpu_ram_mb <= available_ram_mb,
        "[{role}] estimated CPU RAM ({estimated_cpu_ram_mb} MB) exceeds available System RAM ({available_ram_mb} MB)"
    );

    if cfg.gpu_layers == total_layers && cfg.gpu_layers > 0 {
        let usable_vram_mb = total_vram_mb.saturating_sub(safety_margin_mb);
        let gpu_kv_mb = if cfg.kv_offload { total_kv_mb } else { 0 };
        let min_full_offload_mb = model_mb + gpu_kv_mb + 384;
        if min_full_offload_mb > usable_vram_mb && cfg.fallback_gpu_layers == cfg.gpu_layers {
            panic!(
                "[{role}] full offload requires ~{min_full_offload_mb} MB VRAM, exceeding usable VRAM ({usable_vram_mb} MB). Lower gpu_layers or fallback_gpu_layers."
            );
        }
    }
}
