# `avilex-relay` Architecture

`avilex-relay` is a local, privacy-first desktop AI assistant and research client written in Rust on top of the [`avilex`](https://github.com/ArjitSinghLodhi/avilex) concurrent Entity Component System (ECS) framework. Built for Linux (X11 & Wayland) with NVIDIA CUDA GPUs, it combines multi-turn local GGUF inference, live collapsible reasoning, zero-context-bloat web research, arbitrary UTF-8 text/code file attachments, and two-stage multimodal image perception without external cloud dependencies.

---

## 1. Concurrency & Threading Model

To satisfy `avilex`'s `!Send` main-thread ECS safety, Linux display server event-loop requirements, and CUDA context thread affinity, execution is partitioned across three decoupled threads bridged strictly by `avilex` parallel primitives (`ParallelResourceAccessor`, `ParallelEventReader`, `ParallelEventWriter`)—delegating cross-thread synchronization to `avilex` with **zero manual `Arc<Mutex<...>>` locking boilerplate in application code**:

```text
[Thread 2: Background UI Thread (eframe / egui)]
  ├─ Reads:  Active chat state, session list cache, turn control, FSM state, and app config
  └─ Writes: User turn submissions and session management actions
                                     │
                                     ▼ (Deterministic Frame Event Buffers)
[Thread 1: Main ECS & Orchestration Thread (!Send avilex::App)]
  ├─ Startup: Initializes session banner and loads saved chat entities from disk
  ├─ Update:  Processes session actions, queues turns, and applies worker stream events
  ├─ Post:    Wakes the parked GPU worker thread when pending turns exist
  └─ Owns:    World, configuration, pinned model FDs, active chat, and session entities
                                     ▲
                                     │ (Parallel Event Stream)
[Thread 3: Dedicated GPU & Research Worker Thread (llama-cpp-2 + ureq)]
  ├─ Reads:  Configuration, pinned model FDs, active chat history, and turn control
  └─ Owns:   CUDA backend, resident chat model/KV cache, and on-demand multimodal context
```

### Thread Responsibilities
1. **Main ECS & Orchestration Thread (`!Send` `avilex::App`):**
   - Runs directly on `main()`, opens and pins model file descriptors, executes startup hardware preflight assertions, initializes `LlamaBackend`, and ticks the ECS schedule at a fixed 16 ms (~60 Hz) cadence until the UI window closes.
   - Guarantees deterministic event buffer swaps and atomic session persistence (`chats/<uuid>.json`) continue uninterrupted even when the window is unfocused or minimized.
2. **Background UI Thread (`eframe` / `egui` + `winit`):**
   - Spawned off-main-thread via `winit`'s X11 and Wayland `with_any_thread` extensions.
   - Reads ECS resources through scoped parallel accessors and offloads blocking native file dialogs (`rfd`) onto short-lived helper threads so frame rendering never stalls.
3. **Dedicated GPU & Research Worker Thread (`llama-cpp-2` + `ureq`):**
   - Retains strict thread affinity for all CUDA contexts, model weights, and multimodal projectors, enabling zero-overhead KV prefix reuse across turns, while maintaining a persistent connection-pooled `ureq::Agent` for TCP/TLS socket reuse across web research calls.
   - Parks at 0% CPU and 0% GPU compute when idle (`std::thread::park`), unparks immediately upon queued turns, and polls cancellation flags during token generation for low-latency interruption.

---

## 2. Core Pipelines

### A. Session Management & Background-Safe Streaming
- **Sidebar Session Manager:** Resizable left panel supporting creation, switching, deletion, and inline renaming (`✎` or double-click) of conversations, sorted newest-first.
- **Session-Routed Event Stream:** Every worker output event is tagged with its target session UUID. Switching chats mid-generation routes incoming tokens, reasoning steps, and errors directly to that session's atomic `chats/<uuid>.json` file (written via `.json.tmp` + `fs::rename`) without corrupting the active view, while new prompts queue in FIFO order.
- **Zero-Asset Persistence:** Saved chats persist only attachment filenames (`attached_names`) and extracted context—never raw image bytes or local file paths.

### B. Two-Stage Vision & Text/Code Attachment Pipeline (`VisionParsing`)
- **Unified Multi-Source Attachments (`1–4` per turn):**
  - **Text & Source Code Files:** Selected via the native multi-file dialog (`rfd`), detected automatically as any valid UTF-8, NUL-free file (sniffing up to 64 KB without extension allowlists), bounded by `max_attachment_chars`, and injected as fenced code blocks directly into turn context—working even when `[vision_parser]` is unconfigured. Pasted non-image text paths remain untouched as normal input text.
  - **Images (`PNG`, `JPG`, `JPEG`, `WebP`):** Enabled whenever `[vision_parser]` is configured in `config.toml`, accepted via `rfd`, pasted image paths/`file://` URIs, or clipboard capture (`arboard`) encoded in memory with aspect-ratio-preserved previews that drop immediately upon submission.
- **Conversation Pre-Brief & Dynamic Model Loading:**
  - When prior turns exist, the warm `main_chat` model (reusing its active KV cache prefix) generates a concise 2–3 sentence visual brief summarizing relevant conversation context so follow-up visual queries remain grounded.
  - **Same Model (`vision_parser.model_path == main_chat.model_path`):** `MtmdContext` attaches directly onto the resident `LlamaModel` weights without reloading duplicate weights from disk, clearing the KV cache around multimodal evaluation so raw image tokens do not pollute future text turns.
  - **Separate Models (`vision_parser.model_path != main_chat.model_path`):** Probes live VRAM via `resolve_gpu_layers` while `main_chat` is still loaded. If both models fit simultaneously, `main_chat` and its KV cache stay warm in VRAM; if free VRAM is insufficient, `main_chat` is temporarily evicted, `vision_parser` runs in an isolated context and drops immediately upon completion, and `main_chat` automatically reloads for response generation.
- **Lossless Two-Part Memory Handoff:**
  - Because `MtmdContext` is one-shot and unloaded/reset after parsing so `main_chat` retains full context across future turns, `vision_parser` outputs a structured **`Complete Visual & Text Inventory`** (verbatim OCR, code, logs, UI elements, layout) plus a **`Prompt-Specific Analysis`** per image. This report is saved permanently into conversation history as `[Attached Image Analysis]`, enabling `main_chat` to answer follow-up questions or launch web searches from visual clues without re-running vision inference.

### C. Zero-Context-Bloat Research Scratchpad & Reasoning (`Researching` & `Generating`)
- **Live Collapsible Reasoning:** Tokens inside `<think>...</think>` stream live into collapsible Thought cards that auto-expand while active and auto-collapse upon completion.
- **Search-Then-Fetch Scratchpad & KV Rollback:** When external verification or live facts are needed, `main_chat` emits sequential `<search>` or `<fetch>` directives (up to `max_research_steps`) over a persistent connection-pooled `ureq::Agent`. `<search>` queries DuckDuckGo (`POST` form submission with `/l/?uddg=` redirect unwrapping and retry fallback) to return up to 10 structured titles, URLs, and snippets (bounded by `max_search_snippets_chars`) without auto-downloading pages; `<fetch>` scrapes a single chosen URL (`ureq` + `html2text`, bounded by `max_excerpt_chars`) when full page text is needed. Observations are fed into an isolated temporary scratchpad that is discarded—along with a KV-cache rollback—once `<summary>...</summary>` is emitted, injecting *only* the compact synthesized summary into permanent history.
- **Deterministic Source Attribution:** Any explicitly `<fetch>`ed URLs omitted from the model's summary are appended deterministically under `Verified Source URLs:` before the final grounded response streams to the UI.

---

## 3. Hardware Preflight & Dynamic Memory Scheduling

1. **Auto-Generated `config.toml`:** Created on first launch with explanatory comments if missing, configuring `gpu_index`, `vram_safety_margin_mb`, research/attachment character caps (`max_research_steps`, `max_excerpt_chars`, `max_search_snippets_chars`, `max_attachment_chars`), optional `[vision_parser]`, and resident `[main_chat]`.
2. **Startup Preflight Assertions:**
   - Opens and pins model and projector file descriptors (`/proc/self/fd/<fd>`) to prevent TOCTOU file swaps.
   - Parses GGUF header metadata (`vocab_only`) without allocating weights to validate layer counts (`gpu_layers`, `fallback_gpu_layers`) and compute exact per-token KV cache requirements from scalar or per-layer attention head/dimension metadata.
   - Queries live GPU VRAM (`nvml-wrapper`) and System RAM (`sysinfo`), failing fast at startup if configured limits (`max_ram_mb`, `kv_offload`, full-offload VRAM) exceed physical hardware capacity.
3. **Single-GPU Pinning & Runtime Step-Down:**
   - Pins inference execution to the configured `gpu_index` (`LlamaSplitMode::None` + `with_main_gpu`) so `llama.cpp` never silently spills onto secondary GPUs.
   - Evaluates candidate offload tiers (`gpu_layers` -> `fallback_gpu_layers` -> optional `0`-layer CPU fallback when `allow_full_cpu_fallback = true`) against live free VRAM and RAM limits prior to loading, surfacing clean UI error banners on mid-session memory exhaustion without panicking.

---

## 4. ECS Domain Mapping

- **States (`RelayState`):** `Idle`, `VisionParsing`, `Researching`, and `Generating`—coordinating UI status indicators and stage-specific worker transitions.
- **Resources:**
  - Configuration & pinned model file descriptors (`AppConfig`, `PinnedModelFiles`).
  - Active conversation state and sorted sidebar session cache (`ActiveChat`, `SessionListCache`).
  - Cross-thread turn queue, active generation tracker, and cancellation control (`ActiveTurnControl`).
  - Worker thread wake handle (`WorkerWakeHandle`) for zero-CPU idle parking.
- **Entities & Lifecycle Hooks:**
  - One ECS entity per saved session (`ChatSessionId`, `ChatTitle`, `LastModified`), with a synchronous `on_remove` hook on `ChatSessionId` that removes `chats/<uuid>.json` upon entity despawn.
- **Events:**
  - *UI -> Main ECS:* Turn submissions (`StartTurnEvent` with prompt + `AttachmentInput` items) and session commands (`SessionActionEvent`: new, load, rename, delete, stop).
  - *GPU Worker -> Main ECS:* `WorkerOutputEvent` variants for stage transitions, streamed thought chunks, research step progress, injected vision/file/research context, output token chunks, turn completion, and memory errors.
- **Systems:**
  - *Startup:* Emits initial preflight readiness status (`startup_banner_system`) and hydrates saved session entities from `chats/*.json` (`load_saved_sessions_system`).
  - *Update:* Applies session actions (`manage_sessions_system`), persists new user turns and enqueues them for the worker (`handle_turn_system`), and routes worker output events to the active chat or background disk storage (`sync_worker_output_system`).
  - *PostUpdate:* Unparks the GPU worker thread whenever pending turns exist (`notify_worker_system`).

---

## 5. Tech Stack

- **ECS & Concurrency:** `avilex` (archetype ECS, state machine, component `on_remove` lifecycle hooks, scoped parallel resource accessors, frame-buffered parallel events).
- **Inference & Multimodal Backend:** `llama-cpp-2` with `cuda` and `mtmd` features.
- **Hardware Telemetry:** `nvml-wrapper` (NVIDIA VRAM) and `sysinfo` (Linux System RAM).
- **Web Grounding:** `ureq` and `html2text`.
- **Desktop UI & Media Input:** `eframe` / `egui` / `winit` (custom high-contrast theme and native CommonMark subset renderer supporting headings, lists, pipe tables, fenced code blocks with copy buttons, blockquotes, and hyperlinks), `rfd`, `arboard` (`wayland-data-control`), and `image` (`png`, `jpeg`, `webp`).
- **Serialization & Error Handling:** `serde`, `serde_json`, `toml`, `uuid`, `anyhow`, and `thiserror`.