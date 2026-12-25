# avilex-relay

A local, privacy-first AI research assistant and multimodal desktop client built in Rust as a systems showcase for the [**`avilex`**](https://github.com/ArjitSinghLodhi/avilex) concurrent Entity Component System (ECS) framework.

Built for Linux (X11 & Wayland) with NVIDIA CUDA GPUs, `avilex-relay` combines multi-turn local GGUF inference, live collapsible reasoning (`<think>`), autonomous web research without context bloat, arbitrary UTF-8 text/code file attachments, and two-stage multimodal image perception—with zero cloud telemetry and no manual `Arc<Mutex<...>>` locking boilerplate in application code.

---

## Features

- **Zero-Context-Bloat Autonomous Research:** When live facts or verification are needed, the assistant iteratively executes `<search>` (returning up to 10 DuckDuckGo result titles, URLs, and snippets) and single-page `<fetch>` steps over a persistent connection-pooled `ureq::Agent` inside a **temporary research scratchpad**. Raw search results and scraped web pages (`ureq` + `html2text`) never enter permanent chat memory—once the model synthesizes `<summary>...</summary>` with verified source URLs, the scratchpad is discarded and the KV cache rolls back, injecting only the compact summary into history so multi-turn chats stay lean.
- **Two-Stage Lossless Vision Handoff:** Configuring `[vision_parser]` enables `PNG`, `JPG`, `JPEG`, and `WebP` image perception via `+`, `Ctrl+V` clipboard capture, or pasted image paths/`file://` URIs. Prior turns generate a concise visual brief so the vision parser knows what to inspect, producing a structured **`Complete Visual & Text Inventory`** (verbatim OCR, code, logs, UI state) and **`Prompt-Specific Analysis`** saved permanently as `[Attached Image Analysis]`. The vision projector then unloads/resets while `main_chat` retains full visual context for follow-up questions and web searches.
- **UTF-8 Text & Code File Attachments:** Attach up to 4 files per turn via the `+` picker. Any valid UTF-8, NUL-free text or source code file works automatically without extension allowlists (while raw text paths pasted into the input box remain normal text).
- **Live Collapsible Reasoning:** Streams `<think>...</think>` blocks into collapsible Thought cards that auto-expand while active and auto-collapse upon completion.
- **Dynamic Model Loader & Memory Scheduler:** Pins model file descriptors (`/proc/self/fd`) against TOCTOU swaps, inspects GGUF headers (`vocab_only`) at startup to compute exact per-token KV cache costs against live NVIDIA VRAM (`nvml-wrapper`) and System RAM (`sysinfo`), pins execution to a single GPU, steps down offload layers safely (`gpu_layers` -> `fallback_gpu_layers` -> optional CPU fallback) under memory pressure, reuses resident weights when `[vision_parser]` and `[main_chat]` share a model, and dynamically unloads/reloads `main_chat` when an isolated vision model needs the VRAM.
- **Background-Safe Sessions:** Create, switch, delete, and inline-rename chats (`✎` or double-click). Switching chats mid-generation routes incoming tokens and steps directly to `chats/<uuid>.json` while queuing new turns in FIFO order.
- **Native CommonMark UI:** Custom high-contrast `eframe`/`egui` renderer supporting headings, lists, pipe tables, blockquotes, hyperlinks, and fenced code blocks with one-click `Copy` buttons.

---

## How It Showcases `avilex`

- **Decoupled Three-Thread Architecture Without Manual Locks:** Bridges the `!Send` main ECS orchestration thread, an off-main-thread `eframe`/`egui` UI thread (`with_any_thread`), and a thread-affine CUDA/`llama-cpp-2` worker strictly through `ParallelResourceAccessor`, `ParallelEventReader`, and `ParallelEventWriter`—letting `avilex` handle cross-thread synchronization internally without manual `Arc<Mutex<...>>` boilerplate.
- **Deterministic 3-Frame Event Buffers:** Keeps turn submissions, token streaming, and background disk persistence running smoothly even when the window is unfocused.
- **Synchronous `on_remove` Lifecycle Hooks:** Models saved sessions as ECS entities (`ChatSessionId`, `ChatTitle`, `LastModified`), deleting `chats/<uuid>.json` automatically on despawn.
- **Integrated State Machine (`RelayState`):** Coordinates UI status and worker transitions across `Idle`, `VisionParsing`, `Researching`, and `Generating`.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full threading diagram and ECS domain mapping.

---

## Prerequisites

- **OS:** Linux (X11 or Wayland)
- **GPU:** NVIDIA GPU with CUDA drivers installed. By default, `.cargo/config.toml` targets `CMAKE_CUDA_ARCHITECTURES = "75;86;89;120"` (Turing / GTX 16 & RTX 20 series or newer). High VRAM is not required—tune `gpu_layers`, `fallback_gpu_layers`, and `kv_offload` in `config.toml` to fit your GPU, or edit `.cargo/config.toml` for older CUDA compute capabilities.
- **Build Tools:** Rust (edition 2024), C/C++ compiler, `cmake`, and `pkg-config`
- **Models:** Local GGUF model weights anywhere on disk (plus a matching `mmproj` GGUF if enabling `[vision_parser]`)

---

## Quickstart

1. **Build and auto-generate `config.toml`:**
   ```bash
   git clone https://github.com/ArjitSinghLodhi/avilex-relay
   cd avilex-relay
   cargo run --release
   ```
   *(First launch generates `config.toml` in the working directory and exits.)*

2. **Configure `config.toml`:**
   Update `[main_chat]` (and optionally uncomment `[vision_parser]`) to point to your local GGUF files:

   ```toml
   # VRAM (in MB) kept free as headroom for the desktop compositor and CUDA driver overhead.
   vram_safety_margin_mb = 512

   # NVIDIA CUDA GPU index to pin all model weights and VRAM telemetry onto (0 = primary GPU).
   gpu_index = 0

   # Maximum autonomous search/fetch steps allowed per user turn before synthesizing a summary.
   max_research_steps = 8

   # Maximum characters extracted per fetched web page.
   max_excerpt_chars = 8000

   # Maximum characters extracted from the search engine's own snippet list.
   max_search_snippets_chars = 4000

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
   ```

   *(If `[vision_parser]` and `[main_chat]` point to the same `model_path`, `mmproj_path` attaches directly onto the resident model without duplicating weights in VRAM.)*

3. **Run:**
   ```bash
   cargo run --release
   ```

---

## Controls & Shortcuts

- **`Enter` / `Shift+Enter`:** Send message / newline
- **`Ctrl+V` / `Cmd+V`:** Paste raw clipboard image or local/`file://` image path (non-image paths paste as regular text)
- **`+`:** Open native file picker (up to 4 images or UTF-8 text/code files per message)
- **Double-click title or `✎`:** Inline-rename chat (`Enter` / `✓` to save, `Esc` / `×` to cancel)
- **`Stop`:** Interrupt active vision parsing, research, or generation

---

## Privacy & License

- All inference, web scraping, and file processing run locally; `/chats`, `/models`, and `/config.toml` are excluded via `.gitignore`, and saved sessions store only attachment filenames and extracted text context.
- Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT).
