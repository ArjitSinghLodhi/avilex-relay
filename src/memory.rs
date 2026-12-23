use crate::config::{ModelRole, PinnedRole, RoleModelConfig};
use nvml_wrapper::Nvml;
use sysinfo::{MemoryRefreshKind, RefreshKind, System};
use thiserror::Error;

const BYTES_PER_MB: u64 = 1024 * 1024;

#[derive(Error, Debug)]
pub(crate) enum WorkerError {
    #[error(
        "Insufficient memory for '{role}': needs {needed_vram_mb} MB VRAM / {needed_ram_mb} MB RAM (available: {free_vram_mb} MB usable VRAM after {margin_mb} MB margin, {avail_ram_mb} MB free RAM, {max_ram_mb} MB config limit)"
    )]
    InsufficientMemory {
        role: ModelRole,
        needed_vram_mb: u64,
        needed_ram_mb: u64,
        free_vram_mb: u64,
        margin_mb: u64,
        avail_ram_mb: u64,
        max_ram_mb: u64,
    },
    #[error("Inference backend error: {0}")]
    Backend(String),
}

use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;

#[derive(Debug, Clone)]
pub(crate) struct ModelGeometry {
    pub(crate) total_layers: u32,
    pub(crate) kv_bytes_per_token: u64,
}

impl ModelGeometry {
    pub(crate) fn kv_cache_mb(&self, ctx_size: u32) -> u64 {
        let total_bytes = (ctx_size as u64).saturating_mul(self.kv_bytes_per_token);
        total_bytes.div_ceil(1024 * 1024)
    }
}

pub(crate) fn inspect_model_geometry(
    backend: &LlamaBackend,
    fd_path: &str,
) -> Result<ModelGeometry, WorkerError> {
    let vocab_params = LlamaModelParams::default().with_vocab_only(true);
    let meta = LlamaModel::load_from_file(backend, fd_path, &vocab_params)
        .map_err(|e| WorkerError::Backend(format!("GGUF metadata load failed: {e}")))?;

    let arch = meta
        .meta_val_str("general.architecture")
        .map_err(|e| WorkerError::Backend(format!("Missing general.architecture: {e}")))?;

    let total_layers = read_meta_u32(&meta, &format!("{arch}.block_count"))?;

    let embd_len = read_meta_u64(&meta, &format!("{arch}.embedding_length")).unwrap_or(2048);
    let head_count = read_meta_u64(&meta, &format!("{arch}.attention.head_count")).unwrap_or(16);
    let default_head_dim = embd_len.checked_div(head_count).unwrap_or(128);

    let key_len =
        read_meta_u64(&meta, &format!("{arch}.attention.key_length")).unwrap_or(default_head_dim);
    let val_len =
        read_meta_u64(&meta, &format!("{arch}.attention.value_length")).unwrap_or(default_head_dim);

    let total_kv_heads_across_layers = read_meta_kv_heads_sum(
        &meta,
        &format!("{arch}.attention.head_count_kv"),
        total_layers,
    );

    let kv_bytes_per_token = total_kv_heads_across_layers
        .saturating_mul(key_len + val_len)
        .saturating_mul(2);

    Ok(ModelGeometry {
        total_layers,
        kv_bytes_per_token: kv_bytes_per_token.max(4096),
    })
}

fn read_meta_u32(meta: &LlamaModel, key: &str) -> Result<u32, WorkerError> {
    let raw = meta
        .meta_val_str(key)
        .map_err(|e| WorkerError::Backend(format!("Missing GGUF key '{key}': {e}")))?;
    raw.trim().parse::<u32>().map_err(|e| {
        WorkerError::Backend(format!("Invalid u32 for GGUF key '{key}' ('{raw}'): {e}"))
    })
}

fn read_meta_u64(meta: &LlamaModel, key: &str) -> Option<u64> {
    meta.meta_val_str(key).ok()?.trim().parse::<u64>().ok()
}

fn lookup_meta_val_str(meta: &LlamaModel, key: &str) -> Option<String> {
    if let Ok(val) = meta.meta_val_str(key) {
        return Some(val);
    }
    let count = meta.meta_count();
    for idx in 0..count {
        if let Ok(k) = meta.meta_key_by_index(idx)
            && k == key
        {
            return meta.meta_val_str_by_index(idx).ok();
        }
    }
    None
}

fn read_meta_kv_heads_sum(meta: &LlamaModel, key: &str, total_layers: u32) -> u64 {
    let Some(raw) = lookup_meta_val_str(meta, key) else {
        return (total_layers as u64).saturating_mul(2);
    };
    let trimmed = raw.trim();
    if let Ok(single) = trimmed.parse::<u64>() {
        return single.saturating_mul(total_layers as u64);
    }
    let inner = trimmed.trim_start_matches('[').trim_end_matches(']');
    let parsed: Vec<u64> = inner
        .split(',')
        .filter_map(|part| part.trim().parse::<u64>().ok())
        .collect();
    if !parsed.is_empty() {
        parsed.iter().sum()
    } else {
        (total_layers as u64).saturating_mul(2)
    }
}

pub(crate) fn resolve_gpu_layers(
    role: ModelRole,
    role_cfg: &RoleModelConfig,
    pinned: &PinnedRole,
    geometry: &ModelGeometry,
    safety_margin_mb: u64,
    gpu_index: u32,
) -> Result<u32, WorkerError> {
    let free_vram_mb = query_free_vram_mb(gpu_index)?;
    let avail_ram_mb = query_available_ram_mb()?;
    let usable_vram_mb = free_vram_mb.saturating_sub(safety_margin_mb);

    let total_layers = geometry.total_layers;
    let model_mb = (pinned.model_bytes + pinned.mmproj_bytes) / BYTES_PER_MB;
    let total_kv_mb = geometry.kv_cache_mb(role_cfg.ctx_size);
    let compute_scratch_mb = 384_u64;

    let mut candidates = vec![role_cfg.gpu_layers, role_cfg.fallback_gpu_layers];
    if role_cfg.allow_full_cpu_fallback && !candidates.contains(&0) {
        candidates.push(0);
    }

    let mut last_needed_vram = 0_u64;
    let mut last_needed_ram = 0_u64;

    for layers in candidates {
        let clamped_layers = layers.min(total_layers);
        let gpu_ratio = if total_layers == 0 {
            0.0
        } else {
            clamped_layers as f64 / total_layers as f64
        };
        let cpu_ratio = 1.0 - gpu_ratio;

        let gpu_weights_mb = (model_mb as f64 * gpu_ratio).ceil() as u64;
        let cpu_weights_mb = (model_mb as f64 * cpu_ratio).ceil() as u64;

        let (gpu_kv_mb, cpu_kv_mb) = if role_cfg.kv_offload && clamped_layers > 0 {
            let on_gpu = (total_kv_mb as f64 * gpu_ratio).ceil() as u64;
            (on_gpu, total_kv_mb.saturating_sub(on_gpu))
        } else {
            (0, total_kv_mb)
        };

        let needed_vram = if clamped_layers > 0 {
            gpu_weights_mb + gpu_kv_mb + compute_scratch_mb
        } else {
            0
        };
        let needed_ram = cpu_weights_mb + cpu_kv_mb + 256;

        last_needed_vram = needed_vram;
        last_needed_ram = needed_ram;

        if needed_vram <= usable_vram_mb
            && needed_ram <= role_cfg.max_ram_mb
            && needed_ram <= avail_ram_mb
        {
            return Ok(clamped_layers);
        }
    }

    Err(WorkerError::InsufficientMemory {
        role,
        needed_vram_mb: last_needed_vram,
        needed_ram_mb: last_needed_ram,
        free_vram_mb: usable_vram_mb,
        margin_mb: safety_margin_mb,
        avail_ram_mb,
        max_ram_mb: role_cfg.max_ram_mb,
    })
}

fn query_free_vram_mb(gpu_index: u32) -> Result<u64, WorkerError> {
    let nvml = Nvml::init().map_err(|e| WorkerError::Backend(e.to_string()))?;
    let device = nvml
        .device_by_index(gpu_index)
        .map_err(|e| WorkerError::Backend(e.to_string()))?;
    let mem = device
        .memory_info()
        .map_err(|e| WorkerError::Backend(e.to_string()))?;
    Ok(mem.free / BYTES_PER_MB)
}

fn query_available_ram_mb() -> Result<u64, WorkerError> {
    let mut sys = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
    )
    .map_err(|e| WorkerError::Backend(e.to_string()))?;
    sys.refresh_memory();
    Ok(sys.available_memory() / BYTES_PER_MB)
}
