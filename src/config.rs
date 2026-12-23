use std::fmt;
use std::fs::{self, File};
use std::os::fd::AsRawFd;
use std::path::Path;

use avilex::prelude::*;
use serde::{Deserialize, Serialize};

const CONFIG_PATH: &str = "config.toml";

const DEFAULT_CONFIG_TEMPLATE: &str = r#"# VRAM (in MB) kept free as headroom for the desktop compositor and CUDA driver overhead.
vram_safety_margin_mb = 512

# NVIDIA CUDA GPU index to pin all model weights and VRAM telemetry onto (0 = primary GPU).
gpu_index = 0

# Maximum autonomous search/fetch steps allowed per user turn before synthesizing a summary.
max_research_steps = 8

# Maximum characters extracted per fetched web page or search result page.
max_excerpt_chars = 8000

# Maximum characters extracted from the search engine's own snippet list.
max_search_snippets_chars = 2000

# Maximum characters read per attached text or source code file.
max_attachment_chars = 16000

# Optional on-demand vision model (uncomment to enable image attachments; text/code files always work).
# [vision_parser]
# model_path = "models/vision-model.gguf"   # Path to the vision-language base GGUF weights
# mmproj_path = "models/mmproj.gguf"        # Path to the matching multimodal vision projector GGUF
# gpu_layers = 24                           # Primary number of layers offloaded to GPU VRAM (must not exceed model layer count)
# fallback_gpu_layers = 16                  # Reduced GPU layer split attempted automatically when free VRAM is tight
# ctx_size = 4096                           # Maximum context window in tokens (prompt + image tokens + generated text)
# kv_offload = false                        # true = store KV cache in GPU VRAM, false = pin KV cache to System RAM
# max_ram_mb = 8192                         # Hard System RAM cap (in MB) for CPU layers, non-offloaded KV cache, and buffers
# allow_full_cpu_fallback = false           # true = allow 0-GPU-layer CPU execution if VRAM is full, false = abort turn cleanly
# system_prompt_addon = ""                  # Optional extra instructions appended to the vision model's system prompt

# Persistent primary chat & autonomous research model (stays loaded in VRAM across turns).
[main_chat]
model_path = "models/chat-model.gguf"
gpu_layers = 24
fallback_gpu_layers = 16
ctx_size = 16384
kv_offload = true                           # true = store KV cache in GPU VRAM, false = pin KV cache to System RAM
max_ram_mb = 8192
allow_full_cpu_fallback = false
# system_prompt_addon = ""                # Optional extra instructions appended to main_chat's system prompt
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModelRole {
    VisionParser,
    MainChat,
}

impl ModelRole {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::VisionParser => "vision_parser",
            Self::MainChat => "main_chat",
        }
    }
}

impl fmt::Display for ModelRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Resource, Serialize, Deserialize, Debug, Clone)]
pub(crate) struct AppConfig {
    pub(crate) vram_safety_margin_mb: u64,
    #[serde(default = "default_max_research_steps")]
    pub(crate) max_research_steps: usize,
    #[serde(default = "default_max_excerpt_chars")]
    pub(crate) max_excerpt_chars: usize,
    #[serde(default = "default_max_search_snippets_chars")]
    pub(crate) max_search_snippets_chars: usize,
    pub(crate) vision_parser: Option<RoleModelConfig>,
    pub(crate) main_chat: RoleModelConfig,
    #[serde(default)]
    pub(crate) gpu_index: u32,
    #[serde(default = "default_max_attachment_chars")]
    pub(crate) max_attachment_chars: usize,
}

fn default_max_attachment_chars() -> usize {
    16000
}

fn default_max_research_steps() -> usize {
    8
}

fn default_max_excerpt_chars() -> usize {
    8000
}

fn default_max_search_snippets_chars() -> usize {
    2000
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub(crate) struct RoleModelConfig {
    pub(crate) model_path: String,
    pub(crate) mmproj_path: Option<String>,
    pub(crate) gpu_layers: u32,
    pub(crate) fallback_gpu_layers: u32,
    pub(crate) ctx_size: u32,
    pub(crate) kv_offload: bool,
    pub(crate) max_ram_mb: u64,
    pub(crate) allow_full_cpu_fallback: bool,
    #[serde(default)]
    pub(crate) system_prompt_addon: Option<String>,
}

#[derive(Clone)]
pub(crate) struct PinnedRole {
    _model_file: std::sync::Arc<File>,
    _mmproj_file: Option<std::sync::Arc<File>>,
    pub(crate) model_fd_path: String,
    pub(crate) mmproj_fd_path: Option<String>,
    pub(crate) model_bytes: u64,
    pub(crate) mmproj_bytes: u64,
}

#[derive(Resource, Clone)]
pub(crate) struct PinnedModelFiles {
    pub(crate) vision_parser: Option<PinnedRole>,
    pub(crate) main_chat: PinnedRole,
}

pub(crate) fn load_and_pin() -> (AppConfig, PinnedModelFiles) {
    ensure_config_exists();
    let raw = fs::read_to_string(CONFIG_PATH)
        .unwrap_or_else(|err| panic!("Failed to read {CONFIG_PATH}: {err}"));
    let config: AppConfig =
        toml::from_str(&raw).unwrap_or_else(|err| panic!("Invalid syntax in {CONFIG_PATH}: {err}"));

    assert!(
        config.max_research_steps > 0,
        "max_research_steps must be greater than 0"
    );
    assert!(
        config.max_excerpt_chars > 0,
        "max_excerpt_chars must be greater than 0"
    );
    assert!(
        config.max_search_snippets_chars > 0,
        "max_search_snippets_chars must be greater than 0"
    );

    validate_role_config(ModelRole::MainChat, &config.main_chat, false);
    if let Some(vision_cfg) = &config.vision_parser {
        validate_role_config(ModelRole::VisionParser, vision_cfg, true);
    }

    let pinned = PinnedModelFiles {
        vision_parser: config
            .vision_parser
            .as_ref()
            .map(|cfg| pin_role_files(ModelRole::VisionParser, cfg)),
        main_chat: pin_role_files(ModelRole::MainChat, &config.main_chat),
    };

    (config, pinned)
}

fn ensure_config_exists() {
    if !Path::new(CONFIG_PATH).exists() {
        fs::write(CONFIG_PATH, DEFAULT_CONFIG_TEMPLATE)
            .unwrap_or_else(|err| panic!("Failed to generate {CONFIG_PATH}: {err}"));
        println!("Generated default {CONFIG_PATH}. Configure your GGUF paths and re-run.");
        std::process::exit(0);
    }
}

fn validate_role_config(role: ModelRole, cfg: &RoleModelConfig, requires_mmproj: bool) {
    assert!(
        cfg.fallback_gpu_layers <= cfg.gpu_layers,
        "[{role}] fallback_gpu_layers ({}) exceeds gpu_layers ({})",
        cfg.fallback_gpu_layers,
        cfg.gpu_layers
    );
    assert!(cfg.ctx_size > 0, "[{role}] ctx_size must be greater than 0");
    assert!(
        cfg.max_ram_mb > 0,
        "[{role}] max_ram_mb must be greater than 0"
    );
    if requires_mmproj {
        assert!(
            cfg.mmproj_path
                .as_deref()
                .is_some_and(|p| !p.trim().is_empty()),
            "[{role}] requires a non-empty mmproj_path"
        );
    }
}

fn pin_role_files(role: ModelRole, cfg: &RoleModelConfig) -> PinnedRole {
    let model_file = open_and_measure(role, "model_path", &cfg.model_path);
    let model_bytes = model_file
        .metadata()
        .unwrap_or_else(|err| panic!("[{role}] failed to stat '{}': {err}", cfg.model_path))
        .len();
    let model_fd_path = format!("/proc/self/fd/{}", model_file.as_raw_fd());

    let (mmproj_file, mmproj_fd_path, mmproj_bytes) = match &cfg.mmproj_path {
        Some(path) => {
            let file = open_and_measure(role, "mmproj_path", path);
            let bytes = file
                .metadata()
                .unwrap_or_else(|err| panic!("[{role}] failed to stat '{path}': {err}"))
                .len();
            let fd_path = format!("/proc/self/fd/{}", file.as_raw_fd());
            (Some(std::sync::Arc::new(file)), Some(fd_path), bytes)
        }
        None => (None, None, 0),
    };

    PinnedRole {
        _model_file: std::sync::Arc::new(model_file),
        _mmproj_file: mmproj_file,
        model_fd_path,
        mmproj_fd_path,
        model_bytes,
        mmproj_bytes,
    }
}

fn open_and_measure(role: ModelRole, field: &str, path: &str) -> File {
    let file = File::open(path)
        .unwrap_or_else(|err| panic!("[{role}] cannot open {field} '{path}': {err}"));
    let size = file
        .metadata()
        .unwrap_or_else(|err| panic!("[{role}] cannot read metadata for '{path}': {err}"))
        .len();
    assert!(
        size > 0,
        "[{role}] {field} '{path}' is an empty (0-byte) file"
    );
    file
}
