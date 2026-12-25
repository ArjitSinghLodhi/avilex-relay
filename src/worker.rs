use crate::config::{ModelRole, PinnedRole, RoleModelConfig};
use crate::memory::{WorkerError, inspect_model_geometry, resolve_gpu_layers};
use crate::protocol::{
    AttachmentInput, ChatMessage, MessageRole, RelayState, StartTurnEvent, WorkerHandles,
    WorkerOutputEvent,
};
use crate::sessions::load_chat_from_disk;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::{LlamaModelParams, LlamaSplitMode};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use std::collections::HashSet;
use std::num::NonZeroU32;
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

use crate::research::{
    ResearchDirective, create_web_agent, execute_search, fetch_and_clean_url, parse_directive,
    strip_tags,
};

use llama_cpp_2::mtmd::{MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputText};

const VISION_PARSER_SYSTEM_PROMPT: &str = "\
You are the visual perception engine inside `avilex-relay`, a local Rust AI assistant built on the `avilex` ECS framework and `llama.cpp`.\n\
\n\
## Your Role in the Pipeline\n\
- **One-Shot Visual Bridge:** You run on demand when the user attaches 1 to 4 images. After you finish describing the images, your model context is unloaded (or reset) so the primary text assistant can answer the user across future turns.\n\
- **Permanent Memory Handoff:** Your output is saved directly into the conversation history as `[Attached Image Analysis]`. The primary assistant cannot see the raw images directly—it relies 100% on your text report for both the current reply and all follow-up questions.\n\
- **Search Grounding Support:** If an image shows error codes, software names, products, landmarks, or URLs, transcribe them accurately so the primary assistant can run `<search>` or `<fetch>` queries on them.\n\
\n\
## Output Structure (Per Image)\n\
Format your report cleanly using Markdown headings, bullet lists, inline code, fenced code blocks, and pipe tables (`| Col 1 | Col 2 |`) with these two sections:\n\
1. ### Complete Visual & Text Inventory\n\
   - Transcribe ALL visible text verbatim (OCR code, terminal output, error messages, numbers, URLs, UI labels, tables).\n\
   - Describe all objects, layout, UI state, visual details, colors, spatial relationships, and differences across multiple images.\n\
2. ### Prompt-Specific Analysis\n\
   - Directly examine and extract the exact visual details needed to answer the user's request and the provided conversation brief.\n\
\n\
Be exhaustive, objective, and exact. Do not converse with the user or emit `<search>`/`<fetch>` tags yourself; mark unreadable characters as `[illegible]`.";

const MAIN_CHAT_SYSTEM_PROMPT: &str = "\
You are the primary assistant inside `avilex-relay`, a local, privacy-first AI search and chat application built in Rust on top of the `avilex` concurrent ECS framework and `llama.cpp`.\n\
\n\
## System Architecture & Self-Awareness\n\
- **Local Runtime:** You run locally on the user's machine with multi-turn conversation memory persisted as local JSON sessions. You have no cloud telemetry or hidden external APIs beyond the explicit `<search>` and `<fetch>` web tools you invoke.\n\
- **Three-Stage Pipeline:**\n\
  1. **Vision Perception (`[Attached Image Analysis]`):** When the user attaches up to 4 images (via file picker, drag-and-drop, path paste, or clipboard paste), a dedicated vision parser inspects them first. If the conversation already has prior turns, you first generate a brief internal context summary so the vision parser knows what to look for, and its structured visual/OCR extraction is injected into your context as `[Attached Image Analysis]`. Treat `[Attached Image Analysis]` as your own direct visual sight of those images—never say you cannot see attached images.\n\
  2. **Autonomous Web Research (`<search>` / `<fetch>`):** You have live internet search and page-reading capabilities via `<search>query</search>` (returning up to 10 result titles, URLs, and snippets) and `<fetch>https://url</fetch>` (reading full page text). You can chain web searches directly from clues found in `[Attached Image Analysis]` (such as error messages, software names, products, or landmarks).\n\
  3. **Live Reasoning & Streaming UI:** Your `<think>...</think>` blocks stream in real time to a collapsible `Thought` card in the UI, your search/fetch calls appear as live `Research` progress steps, and your final reply renders in a custom native Markdown engine.\n\
\n\
## Supported Markdown Formatting\n\
Format your responses cleanly using the exact Markdown syntax supported by the UI renderer:\n\
- **Headings:** `# Title`, `## Section`, `### Subsection` (must have a space after `#`).\n\
- **Emphasis & Inline Code:** `**bold**`, `*italic*`, and `` `inline code` ``.\n\
- **Lists:** Bullet lists using `- item` or `* item`, and numbered lists using `1. item`.\n\
- **Tables:** Standard pipe tables (`| Header 1 | Header 2 |` followed by `| --- | --- |` and `| Cell 1 | Cell 2 |`).\n\
- **Code Blocks:** Fenced blocks with an optional language tag (` ```rust ` ... ` ``` `) which automatically render with a one-click `Copy` button.\n\
- **Blockquotes & Dividers:** `> quoted text` for callouts/quotes, and `---` on its own line for horizontal dividers.\n\
- **Links:** `[Descriptive Label](https://example.com)` or bare `https://example.com` URLs (rendered as clickable hyperlinks).\n\
\n\
## How Your Thinking & Timeline Work\n\
- Think step-by-step inside `<think>...</think>` before acting or replying. Keep each `<think>` block focused, concise, and non-repetitive.\n\
- Never place `<search>`, `<fetch>`, or `<summary>` tags inside `<think>...</think>`—action tags only execute when written outside `<think>`.\n\
\n\
## How Your Research Scratchpad Works\n\
1. **Triggering Research:** When the user asks to search, look up, check online, or asks for current/recent facts, close `</think>` and output ONLY ONE tag: `<search>your query</search>` or `<fetch>https://url</fetch>`. Never invent search results or URLs from memory.\n\
2. **Search vs. Fetch Loop:**\n\
   - `<search>query</search>` returns a list of up to 10 search results (title, `URL: https://...`, and short snippet)—it does NOT automatically download full web pages.\n\
   - If the search snippets already answer the question completely, proceed to `<summary>`. Otherwise, output `<fetch>https://url</fetch>` (one URL at a time) on the most authoritative URL(s) from the results to read their full page text.\n\
3. **Summary Hand-Off:** Once you have enough facts, close `</think>` and output `<summary>your synthesized facts with literal https:// source URLs next to each claim</summary>`. Everything in the temporary scratchpad is then wiped from memory, and ONLY your `<summary>` is injected into the conversation as `[Web Research Findings (retrieved online by Assistant)]`.\n\
4. **Final Reply to the User:** Immediately after your `<summary>` is injected into context, write the final clean answer directly to the user using those `[Web Research Findings]`. When citing sources, include literal `https://...` URLs from `[Web Research Findings]`—never claim the user provided them.";

struct ResidentTextModel {
    config: RoleModelConfig,
    model: LlamaModel,
    ctx: LlamaContext<'static>,
    cached_tokens: Vec<LlamaToken>,
    active_chat_id: Option<Uuid>,
}

impl ResidentTextModel {
    fn load(
        role: ModelRole,
        backend: &LlamaBackend,
        role_cfg: &RoleModelConfig,
        pinned: &PinnedRole,
        safety_margin_mb: u64,
        gpu_index: u32,
    ) -> Result<Self, WorkerError> {
        let geometry = inspect_model_geometry(backend, &pinned.model_fd_path)?;
        let gpu_layers = resolve_gpu_layers(
            role,
            role_cfg,
            pinned,
            &geometry,
            safety_margin_mb,
            gpu_index,
        )?;
        let model_params = LlamaModelParams::default()
            .with_n_gpu_layers(gpu_layers)
            .with_split_mode(LlamaSplitMode::None)
            .with_main_gpu(gpu_index as i32);
        let model = LlamaModel::load_from_file(backend, &pinned.model_fd_path, &model_params)
            .map_err(|e| WorkerError::Backend(e.to_string()))?;

        let ctx_size = NonZeroU32::new(role_cfg.ctx_size)
            .ok_or_else(|| WorkerError::Backend(String::from("ctx_size must be > 0")))?;
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(Some(ctx_size))
            .with_n_batch(512)
            .with_n_ubatch(512)
            .with_offload_kqv(role_cfg.kv_offload);

        let raw_ctx = model
            .new_context(backend, ctx_params)
            .map_err(|e| WorkerError::Backend(e.to_string()))?;
        let ctx: LlamaContext<'static> = unsafe { std::mem::transmute(raw_ctx) };

        Ok(Self {
            config: role_cfg.clone(),
            model,
            ctx,
            cached_tokens: Vec::new(),
            active_chat_id: None,
        })
    }
}

pub(crate) fn spawn_gpu_worker(backend: LlamaBackend, handles: WorkerHandles) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let web_agent = create_web_agent();
        let mut resident: Option<ResidentTextModel> = None;
        if let Err(err) = ensure_main_chat_loaded(&backend, &mut resident, &handles) {
            let active_id = handles.chat_reader.scope(|c| c.id);
            emit(
                &handles,
                WorkerOutputEvent::VramError {
                    chat_id: active_id,
                    message: err.to_string(),
                },
            );
        }

        loop {
            let next_turn = handles.control_reader.scope_mut(|mut c| {
                let turn = c.pending_turns.pop_front();
                if let Some(ref t) = turn {
                    c.generating_chat_id = Some(t.chat_id);
                    if c.cancel_chat_id == Some(t.chat_id) {
                        c.cancel_chat_id = None;
                    }
                }
                turn
            });

            let Some(turn) = next_turn else {
                std::thread::park();
                continue;
            };

            if is_turn_cancelled(&handles, turn.chat_id) {
                emit(
                    &handles,
                    WorkerOutputEvent::TurnFinished {
                        chat_id: turn.chat_id,
                    },
                );
                continue;
            }
            if let Err(err) = process_turn(&backend, &mut resident, &handles, &web_agent, &turn) {
                emit(
                    &handles,
                    WorkerOutputEvent::VramError {
                        chat_id: turn.chat_id,
                        message: err.to_string(),
                    },
                );
            }
        }
    })
}

fn is_turn_cancelled(handles: &WorkerHandles, chat_id: Uuid) -> bool {
    handles
        .control_reader
        .scope(|c| c.cancel_chat_id == Some(chat_id))
}

fn ensure_main_chat_loaded(
    backend: &LlamaBackend,
    resident: &mut Option<ResidentTextModel>,
    handles: &WorkerHandles,
) -> Result<(), WorkerError> {
    let config = handles.config_reader.scope(|c| c.clone());
    let main_pinned = handles.pinned_reader.scope(|p| p.main_chat.clone());

    if resident
        .as_ref()
        .is_none_or(|r| r.config != config.main_chat)
    {
        *resident = None;
        let loaded = ResidentTextModel::load(
            ModelRole::MainChat,
            backend,
            &config.main_chat,
            &main_pinned,
            config.vram_safety_margin_mb,
            config.gpu_index,
        )?;
        *resident = Some(loaded);
    }

    Ok(())
}

fn load_turn_history(handles: &WorkerHandles, chat_id: Uuid) -> Vec<ChatMessage> {
    let active_snapshot = handles.chat_reader.scope(|c| {
        if c.id == chat_id {
            Some(c.messages.clone())
        } else {
            None
        }
    });

    if let Some(messages) = active_snapshot {
        return messages;
    }

    load_chat_from_disk(chat_id)
        .map(|stored| stored.messages)
        .unwrap_or_default()
}

fn process_turn(
    backend: &LlamaBackend,
    resident: &mut Option<ResidentTextModel>,
    handles: &WorkerHandles,
    web_agent: &ureq::Agent,
    turn: &StartTurnEvent,
) -> Result<(), WorkerError> {
    let mut history = load_turn_history(handles, turn.chat_id);
    let max_attachment_chars = handles.config_reader.scope(|c| c.max_attachment_chars);

    let text_attachments: Vec<(&str, &std::path::Path)> = turn
        .attachments
        .iter()
        .filter_map(|att| match att {
            AttachmentInput::TextFile { name, path } => Some((name.as_str(), path.as_path())),
            _ => None,
        })
        .collect();

    if !text_attachments.is_empty() && !is_turn_cancelled(handles, turn.chat_id) {
        let mut combined_files = String::new();
        for (name, path) in text_attachments {
            let file_block = read_text_attachment(name, path, max_attachment_chars)?;
            if !combined_files.is_empty() {
                combined_files.push_str("\n\n");
            }
            combined_files.push_str(&file_block);
        }
        emit(
            handles,
            WorkerOutputEvent::InjectedContext {
                chat_id: turn.chat_id,
                context: combined_files.clone(),
            },
        );
        append_context_to_last_user(&mut history, &combined_files);
    }

    let image_attachments: Vec<AttachmentInput> = turn
        .attachments
        .iter()
        .filter(|att| att.is_image())
        .cloned()
        .collect();

    if !image_attachments.is_empty() && !is_turn_cancelled(handles, turn.chat_id) {
        let (vision_opt, main_model_path, safety_margin_mb, gpu_index) =
            handles.config_reader.scope(|c| {
                (
                    c.vision_parser.clone(),
                    c.main_chat.model_path.clone(),
                    c.vram_safety_margin_mb,
                    c.gpu_index,
                )
            });
        let vision_pair = vision_opt.zip(handles.pinned_reader.scope(|p| p.vision_parser.clone()));

        if let Some((vision_cfg, vision_pinned)) = vision_pair {
            emit(
                handles,
                WorkerOutputEvent::StageChanged {
                    chat_id: turn.chat_id,
                    stage: RelayState::VisionParsing,
                },
            );

            let same_model = vision_cfg.model_path == main_model_path;
            let has_prior_turns = history
                .iter()
                .filter(|m| matches!(m.role, MessageRole::User | MessageRole::Assistant))
                .count()
                > 1;

            let context_brief = if has_prior_turns && !is_turn_cancelled(handles, turn.chat_id) {
                ensure_main_chat_loaded(backend, resident, handles)?;
                let active = resident.as_mut().expect("Resident model must be loaded");
                if active.active_chat_id != Some(turn.chat_id) {
                    active.ctx.clear_kv_cache();
                    active.cached_tokens.clear();
                    active.active_chat_id = Some(turn.chat_id);
                }
                generate_visual_brief(active, handles, turn.chat_id, &history, &turn.prompt)?
            } else {
                String::new()
            };

            if is_turn_cancelled(handles, turn.chat_id) {
                emit(
                    handles,
                    WorkerOutputEvent::TurnFinished {
                        chat_id: turn.chat_id,
                    },
                );
                return Ok(());
            }

            let vision_report = if same_model {
                ensure_main_chat_loaded(backend, resident, handles)?;
                let active = resident.as_mut().expect("Resident model must be loaded");
                active.ctx.clear_kv_cache();
                active.cached_tokens.clear();
                active.active_chat_id = None;

                let mmproj_fd_path = vision_pinned.mmproj_fd_path.as_deref().ok_or_else(|| {
                    WorkerError::Backend(String::from("vision_parser requires mmproj_path"))
                })?;

                let report = evaluate_vision_with_model(
                    &active.model,
                    &mut active.ctx,
                    active.config.ctx_size,
                    active.config.gpu_layers > 0,
                    mmproj_fd_path,
                    vision_cfg.system_prompt_addon.as_deref(),
                    handles,
                    turn.chat_id,
                    &turn.prompt,
                    &context_brief,
                    &image_attachments,
                )?;

                active.ctx.clear_kv_cache();
                active.cached_tokens.clear();
                active.active_chat_id = Some(turn.chat_id);
                report
            } else {
                let vision_geometry =
                    inspect_model_geometry(backend, &vision_pinned.model_fd_path)?;
                if resolve_gpu_layers(
                    ModelRole::VisionParser,
                    &vision_cfg,
                    &vision_pinned,
                    &vision_geometry,
                    safety_margin_mb,
                    gpu_index,
                )
                .is_err()
                {
                    *resident = None;
                }

                run_isolated_vision_parsing(
                    backend,
                    &vision_cfg,
                    &vision_pinned,
                    safety_margin_mb,
                    handles,
                    turn.chat_id,
                    &turn.prompt,
                    &context_brief,
                    &image_attachments,
                    gpu_index,
                )?
            };

            if !is_turn_cancelled(handles, turn.chat_id) && !vision_report.is_empty() {
                emit(
                    handles,
                    WorkerOutputEvent::InjectedContext {
                        chat_id: turn.chat_id,
                        context: vision_report.clone(),
                    },
                );
                append_context_to_last_user(&mut history, &vision_report);
            }
        }
    }

    if is_turn_cancelled(handles, turn.chat_id) {
        emit(
            handles,
            WorkerOutputEvent::TurnFinished {
                chat_id: turn.chat_id,
            },
        );
        return Ok(());
    }

    emit(
        handles,
        WorkerOutputEvent::StageChanged {
            chat_id: turn.chat_id,
            stage: RelayState::Generating,
        },
    );
    ensure_main_chat_loaded(backend, resident, handles)?;

    let active = resident.as_mut().expect("Resident model must be loaded");
    if active.active_chat_id != Some(turn.chat_id) {
        active.ctx.clear_kv_cache();
        active.cached_tokens.clear();
        active.active_chat_id = Some(turn.chat_id);
    }

    let system_prompt = build_main_system_prompt(active.config.system_prompt_addon.as_deref());
    let formatted_prompt = format_chat_prompt(&system_prompt, &history, &turn.prompt);

    let first_pass = run_pass_with_tag_filter(active, handles, turn.chat_id, &formatted_prompt)?;
    let first_outside_think = strip_tags(&first_pass, &["think"]);

    if let Some(directive) = parse_directive(&first_outside_think)
        && !is_turn_cancelled(handles, turn.chat_id)
    {
        let kv_checkpoint = active.cached_tokens.len();
        let summary = run_scratchpad_research(
            active,
            handles,
            web_agent,
            turn.chat_id,
            &formatted_prompt,
            directive,
        )?;
        rollback_kv_to(active, kv_checkpoint)?;

        if !is_turn_cancelled(handles, turn.chat_id) {
            emit(
                handles,
                WorkerOutputEvent::InjectedContext {
                    chat_id: turn.chat_id,
                    context: summary.clone(),
                },
            );
            emit(
                handles,
                WorkerOutputEvent::StageChanged {
                    chat_id: turn.chat_id,
                    stage: RelayState::Generating,
                },
            );

            append_context_to_last_user(&mut history, &summary);
            let grounded_prompt = format_chat_prompt(&system_prompt, &history, &turn.prompt);
            let second_pass =
                run_pass_with_tag_filter(active, handles, turn.chat_id, &grounded_prompt)?;
            let second_outside_think = strip_tags(&second_pass, &["think"]);
            let cleaned = strip_tags(&second_outside_think, &["search", "fetch", "summary"]);
            if !cleaned.is_empty() && parse_directive(&second_outside_think).is_some() {
                emit(
                    handles,
                    WorkerOutputEvent::TokenChunk {
                        chat_id: turn.chat_id,
                        chunk: cleaned,
                    },
                );
            } else if cleaned.is_empty()
                && !summary.trim().is_empty()
                && !is_turn_cancelled(handles, turn.chat_id)
            {
                emit(
                    handles,
                    WorkerOutputEvent::TokenChunk {
                        chat_id: turn.chat_id,
                        chunk: summary,
                    },
                );
            }
        }
    }

    emit(
        handles,
        WorkerOutputEvent::TurnFinished {
            chat_id: turn.chat_id,
        },
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_isolated_vision_parsing(
    backend: &LlamaBackend,
    vision_cfg: &RoleModelConfig,
    vision_pinned: &PinnedRole,
    safety_margin_mb: u64,
    handles: &WorkerHandles,
    chat_id: Uuid,
    user_prompt: &str,
    context_brief: &str,
    images: &[AttachmentInput],
    gpu_index: u32,
) -> Result<String, WorkerError> {
    let mmproj_fd_path = vision_pinned
        .mmproj_fd_path
        .as_deref()
        .ok_or_else(|| WorkerError::Backend(String::from("vision_parser requires mmproj_path")))?;

    let geometry = inspect_model_geometry(backend, &vision_pinned.model_fd_path)?;
    let gpu_layers = resolve_gpu_layers(
        ModelRole::VisionParser,
        vision_cfg,
        vision_pinned,
        &geometry,
        safety_margin_mb,
        gpu_index,
    )?;

    let model_params = LlamaModelParams::default()
        .with_n_gpu_layers(gpu_layers)
        .with_split_mode(LlamaSplitMode::None)
        .with_main_gpu(gpu_index as i32);
    let model = LlamaModel::load_from_file(backend, &vision_pinned.model_fd_path, &model_params)
        .map_err(|e| WorkerError::Backend(format!("vision model load failed: {e}")))?;

    let ctx_size = NonZeroU32::new(vision_cfg.ctx_size)
        .ok_or_else(|| WorkerError::Backend(String::from("vision ctx_size must be > 0")))?;
    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(Some(ctx_size))
        .with_n_batch(512)
        .with_n_ubatch(512)
        .with_offload_kqv(vision_cfg.kv_offload);

    let mut ctx = model
        .new_context(backend, ctx_params)
        .map_err(|e| WorkerError::Backend(format!("vision context creation failed: {e}")))?;

    let report = evaluate_vision_with_model(
        &model,
        &mut ctx,
        vision_cfg.ctx_size,
        gpu_layers > 0,
        mmproj_fd_path,
        vision_cfg.system_prompt_addon.as_deref(),
        handles,
        chat_id,
        user_prompt,
        context_brief,
        images,
    )?;

    drop(ctx);
    drop(model);
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_vision_with_model(
    model: &LlamaModel,
    ctx: &mut LlamaContext<'_>,
    ctx_size: u32,
    use_gpu: bool,
    mmproj_fd_path: &str,
    system_prompt_addon: Option<&str>,
    handles: &WorkerHandles,
    chat_id: Uuid,
    user_prompt: &str,
    context_brief: &str,
    images: &[AttachmentInput],
) -> Result<String, WorkerError> {
    let mtmd_params = MtmdContextParams {
        use_gpu,
        print_timings: false,
        n_threads: 4,
        media_marker: std::ffi::CString::new("<__media__>").unwrap(),
        ..Default::default()
    };
    let mut mtmd_ctx = MtmdContext::init_from_file(mmproj_fd_path, model, &mtmd_params)
        .map_err(|e| WorkerError::Backend(format!("mmproj init failed: {e}")))?;

    let mut system_prompt = VISION_PARSER_SYSTEM_PROMPT.to_owned();
    if let Some(addon) = system_prompt_addon.map(str::trim).filter(|s| !s.is_empty()) {
        system_prompt.push_str("\n\n## Additional Visual Instructions\n");
        system_prompt.push_str(addon);
    }

    let mut combined_report = String::from("[Attached Image Analysis]\n");

    for (idx, img) in images.iter().enumerate() {
        if is_turn_cancelled(handles, chat_id) {
            break;
        }
        ctx.clear_kv_cache();

        let bitmap = match img {
            AttachmentInput::ImagePath { name, path } => {
                let path_str = path.to_str().ok_or_else(|| {
                    WorkerError::Backend(format!("Non-UTF8 image path for '{name}'"))
                })?;
                MtmdBitmap::from_file(&mtmd_ctx, path_str, false)
                    .map_err(|e| WorkerError::Backend(format!("Failed to load '{name}': {e}")))?
            }
            AttachmentInput::ImageBytes { name, png_bytes } => {
                MtmdBitmap::from_buffer(&mtmd_ctx, png_bytes, false)
                    .map_err(|e| WorkerError::Backend(format!("Failed to decode '{name}': {e}")))?
            }
            AttachmentInput::TextFile { .. } => continue,
        };

        let mut user_turn = format!(
            "<__media__>\nImage {} of {} (Filename: {})\nUser Request: {}\n",
            idx + 1,
            images.len(),
            img.name(),
            user_prompt
        );
        if !context_brief.is_empty() {
            user_turn.push_str(&format!("Conversation Context Brief: {context_brief}\n"));
        }

        let prompt = format!(
            "<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_turn}<|im_end|>\n<|im_start|>assistant\n"
        );

        let input_text = MtmdInputText {
            text: prompt,
            add_special: false,
            parse_special: true,
        };
        let chunks = mtmd_ctx
            .tokenize(input_text, &[&bitmap])
            .map_err(|e| WorkerError::Backend(format!("vision tokenize failed: {e}")))?;

        let n_past = chunks
            .eval_chunks(&mut mtmd_ctx, ctx, 0, 0, 512, true)
            .map_err(|e| WorkerError::Backend(format!("vision eval_chunks failed: {e}")))?;

        let max_ctx = ctx_size as i32;
        if n_past >= max_ctx {
            return Err(WorkerError::Backend(format!(
                "Image '{}' exceeded ctx_size ({max_ctx}).",
                img.name()
            )));
        }

        let vocab = model.vocab();
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(42);
        let mut sampler = LlamaSampler::chain_simple([
            LlamaSampler::top_k(40),
            LlamaSampler::top_p(0.9, 1),
            LlamaSampler::temp(0.3),
            LlamaSampler::dist(seed),
        ]);

        let mut batch = LlamaBatch::new(512, 1);
        let mut n_cur = n_past;
        let mut pending_utf8: Vec<u8> = Vec::new();
        let mut description = String::new();
        let mut step = 0_u32;

        while n_cur < max_ctx {
            if step.is_multiple_of(8) && is_turn_cancelled(handles, chat_id) {
                break;
            }
            step += 1;

            let token = sampler.sample(ctx, -1);
            sampler.accept(token);

            if vocab.is_eog(token) {
                break;
            }

            let bytes = vocab.token_to_piece(token, false, None);
            pending_utf8.extend_from_slice(&bytes);
            if let Ok(valid_str) = std::str::from_utf8(&pending_utf8) {
                description.push_str(valid_str);
                pending_utf8.clear();
            }

            batch.clear();
            batch
                .add(token, n_cur, &[0], true)
                .map_err(|e| WorkerError::Backend(e.to_string()))?;
            ctx.decode(&mut batch)
                .map_err(|e| WorkerError::Backend(format!("vision token decode: {e}")))?;
            n_cur += 1;
        }

        let clean_desc = strip_tags(&description, &["think"]);
        combined_report.push_str(&format!(
            "\n--- Image {}: {} ---\n{}\n",
            idx + 1,
            img.name(),
            clean_desc.trim()
        ));
    }

    drop(mtmd_ctx);
    Ok(combined_report)
}

fn format_chat_prompt(
    system_prompt: &str,
    history: &[ChatMessage],
    fallback_prompt: &str,
) -> String {
    let mut prompt = format!("<|im_start|>system\n{system_prompt}<|im_end|>\n");
    let mut added_any_turn = false;

    for msg in history {
        match msg.role {
            MessageRole::System => continue,
            MessageRole::User => {
                added_any_turn = true;
                prompt.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", msg.content));
                if let Some(ctx) = &msg.injected_context {
                    prompt.push_str(&format!(
                        "<|im_start|>system\n[Turn Context & Findings (cite literal https:// URLs when asked for web sources)]\n{ctx}<|im_end|>\n"
                    ));
                }
            }
            MessageRole::Assistant => {
                let clean = strip_tags(&msg.content, &["think", "search", "fetch", "summary"]);
                if !clean.is_empty() {
                    prompt.push_str(&format!("<|im_start|>assistant\n{clean}<|im_end|>\n"));
                }
            }
        }
    }

    if !added_any_turn {
        prompt.push_str(&format!("<|im_start|>user\n{fallback_prompt}<|im_end|>\n"));
    }

    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

fn build_main_system_prompt(addon: Option<&str>) -> String {
    match addon.map(str::trim).filter(|s| !s.is_empty()) {
        Some(extra) => {
            format!("{MAIN_CHAT_SYSTEM_PROMPT}\n\n## Additional User Instructions\n{extra}")
        }
        None => MAIN_CHAT_SYSTEM_PROMPT.to_owned(),
    }
}

fn evaluate_prompt_chunks(
    ctx: &mut LlamaContext<'_>,
    handles: &WorkerHandles,
    chat_id: Uuid,
    tokens: &[LlamaToken],
    start_pos: usize,
) -> Result<bool, WorkerError> {
    if tokens.is_empty() {
        return Ok(true);
    }
    let mut batch = LlamaBatch::new(512, 1);
    let mut pos = start_pos;

    for chunk in tokens.chunks(512) {
        if is_turn_cancelled(handles, chat_id) {
            return Ok(false);
        }
        batch.clear();
        for (idx, &token) in chunk.iter().enumerate() {
            let is_last = pos + idx == start_pos + tokens.len() - 1;
            batch
                .add(token, (pos + idx) as i32, &[0], is_last)
                .map_err(|e| WorkerError::Backend(e.to_string()))?;
        }
        if batch.n_tokens() == 0 {
            continue;
        }
        ctx.decode(&mut batch).map_err(|e| {
            WorkerError::Backend(format!("chunk decode (n={}): {e}", batch.n_tokens()))
        })?;
        pos += chunk.len();
    }

    Ok(true)
}

fn emit(handles: &WorkerHandles, event: WorkerOutputEvent) {
    handles.output_writer.scope(|w| {
        w.send(event);
    });
}

fn run_pass_with_tag_filter(
    active: &mut ResidentTextModel,
    handles: &WorkerHandles,
    chat_id: Uuid,
    prompt: &str,
) -> Result<String, WorkerError> {
    run_generation_pass(active, handles, chat_id, prompt, true, true)
}

fn run_generation_pass(
    active: &mut ResidentTextModel,
    handles: &WorkerHandles,
    chat_id: Uuid,
    prompt: &str,
    stream_to_ui: bool,
    suppress_research_tags: bool,
) -> Result<String, WorkerError> {
    let max_ctx = active.config.ctx_size as usize;
    let mut prompt_tokens = active
        .model
        .vocab()
        .tokenize(prompt.as_bytes(), false, true);
    if prompt_tokens.is_empty() {
        prompt_tokens = active.model.vocab().tokenize(b" ", true, false);
    }
    if prompt_tokens.len() >= max_ctx {
        return Err(WorkerError::Backend(format!(
            "Prompt length ({} tokens) exceeds ctx_size ({max_ctx})",
            prompt_tokens.len()
        )));
    }

    let common_prefix = active
        .cached_tokens
        .iter()
        .zip(prompt_tokens.iter())
        .take_while(|(a, b)| a == b)
        .count();

    let needs_rollback = common_prefix < active.cached_tokens.len()
        || (common_prefix == prompt_tokens.len() && common_prefix > 0);

    let rollback_pos = if common_prefix == prompt_tokens.len() && common_prefix > 0 {
        common_prefix - 1
    } else {
        common_prefix
    };

    if needs_rollback {
        rollback_kv_to(active, rollback_pos)?;
    }

    let eval_start = active.cached_tokens.len();
    let tokens_to_eval = &prompt_tokens[eval_start..];
    if !evaluate_prompt_chunks(
        &mut active.ctx,
        handles,
        chat_id,
        tokens_to_eval,
        eval_start,
    )? {
        return Ok(String::new());
    }
    active.cached_tokens.extend_from_slice(tokens_to_eval);

    let vocab = active.model.vocab();

    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(42);

    let mut sampler = LlamaSampler::chain_simple([
        LlamaSampler::top_k(40),
        LlamaSampler::top_p(0.9, 1),
        LlamaSampler::temp(0.6),
        LlamaSampler::dist(seed),
    ]);

    let mut batch = LlamaBatch::new(512, 1);
    let mut n_cur = active.cached_tokens.len() as i32;
    let mut pending_utf8: Vec<u8> = Vec::new();
    let mut full_output = String::new();
    let mut buffering_tag = suppress_research_tags;
    let mut in_thought = false;
    let mut emitted_thought_len = 0_usize;
    let mut step = 0_u32;

    while (n_cur as usize) < max_ctx {
        if step.is_multiple_of(8) && is_turn_cancelled(handles, chat_id) {
            break;
        }
        step += 1;

        let token = sampler.sample(&active.ctx, -1);
        sampler.accept(token);

        if vocab.is_eog(token) {
            break;
        }

        let bytes = vocab.token_to_piece(token, false, None);
        pending_utf8.extend_from_slice(&bytes);

        if let Ok(valid_str) = std::str::from_utf8(&pending_utf8) {
            if !valid_str.is_empty() {
                full_output.push_str(valid_str);

                if !in_thought
                    && let Some(think_start) = full_output[emitted_thought_len..].find("<think>")
                {
                    in_thought = true;
                    emitted_thought_len += think_start + 7;
                }

                if in_thought {
                    if let Some(rel_end) = full_output[emitted_thought_len..].find("</think>") {
                        let chunk =
                            &full_output[emitted_thought_len..emitted_thought_len + rel_end];
                        if !chunk.is_empty() {
                            emit(
                                handles,
                                WorkerOutputEvent::ThoughtChunk {
                                    chat_id,
                                    chunk: chunk.to_owned(),
                                },
                            );
                        }
                        emit(handles, WorkerOutputEvent::ThoughtFinished { chat_id });
                        emitted_thought_len += rel_end + 8;
                        in_thought = false;
                    } else {
                        let chunk = &full_output[emitted_thought_len..];
                        if !chunk.is_empty() {
                            emit(
                                handles,
                                WorkerOutputEvent::ThoughtChunk {
                                    chat_id,
                                    chunk: chunk.to_owned(),
                                },
                            );
                            emitted_thought_len = full_output.len();
                        }
                    }
                } else if stream_to_ui {
                    let visible =
                        strip_tags(&full_output, &["think", "search", "fetch", "summary"]);
                    if buffering_tag {
                        let has_research_tag = full_output.contains("<search")
                            || full_output.contains("<fetch")
                            || full_output.contains("<summary");
                        if !has_research_tag && visible.trim().len() >= 16 {
                            buffering_tag = false;
                            if !visible.is_empty() {
                                emit(
                                    handles,
                                    WorkerOutputEvent::TokenChunk {
                                        chat_id,
                                        chunk: visible,
                                    },
                                );
                            }
                        }
                    } else if !valid_str.contains('<') && !valid_str.contains('>') {
                        emit(
                            handles,
                            WorkerOutputEvent::TokenChunk {
                                chat_id,
                                chunk: valid_str.to_owned(),
                            },
                        );
                    }
                }
            }
            pending_utf8.clear();
        }

        batch.clear();
        batch
            .add(token, n_cur, &[0], true)
            .map_err(|e| WorkerError::Backend(e.to_string()))?;
        if batch.n_tokens() == 0 {
            break;
        }
        active
            .ctx
            .decode(&mut batch)
            .map_err(|e| WorkerError::Backend(format!("token decode at pos {n_cur}: {e}")))?;

        active.cached_tokens.push(token);
        n_cur += 1;

        if suppress_research_tags && parse_directive(&full_output).is_some() {
            break;
        }
    }

    if in_thought {
        emit(handles, WorkerOutputEvent::ThoughtFinished { chat_id });
    }

    if stream_to_ui && buffering_tag && parse_directive(&full_output).is_none() {
        let visible = strip_tags(&full_output, &["think", "search", "fetch", "summary"]);
        if !visible.is_empty() {
            emit(
                handles,
                WorkerOutputEvent::TokenChunk {
                    chat_id,
                    chunk: visible,
                },
            );
        }
    }

    Ok(full_output)
}

fn run_scratchpad_research(
    active: &mut ResidentTextModel,
    handles: &WorkerHandles,
    web_agent: &ureq::Agent,
    chat_id: Uuid,
    base_prompt: &str,
    initial_directive: ResearchDirective,
) -> Result<String, WorkerError> {
    let mut scratchpad = base_prompt.to_owned();
    let mut current_directive = initial_directive;
    let mut visited = HashSet::new();
    let mut visited_urls: Vec<String> = Vec::new();
    let mut made_observation = false;
    let (max_research_steps, max_excerpt_chars, max_search_snippets_chars) =
        handles.config_reader.scope(|c| {
            (
                c.max_research_steps,
                c.max_excerpt_chars,
                c.max_search_snippets_chars,
            )
        });

    for step_idx in 0..max_research_steps {
        if is_turn_cancelled(handles, chat_id) {
            break;
        }

        let (observation, emitted_tag) = match current_directive {
            ResearchDirective::Summary(summary) => {
                return Ok(append_verified_urls(summary, &visited_urls));
            }
            ResearchDirective::Search(query) => {
                let lbl = format!("Searched: {query}");
                let tag = format!("<search>{query}</search>");
                if visited.insert(format!("search:{query}")) {
                    emit(
                        handles,
                        WorkerOutputEvent::StageChanged {
                            chat_id,
                            stage: RelayState::Researching,
                        },
                    );
                    emit(
                        handles,
                        WorkerOutputEvent::ResearchStepStarted {
                            chat_id,
                            label: lbl.clone(),
                        },
                    );
                    let res = execute_search(web_agent, &query, max_search_snippets_chars);
                    emit(
                        handles,
                        WorkerOutputEvent::ResearchStepCompleted {
                            chat_id,
                            label: lbl,
                        },
                    );
                    made_observation = true;
                    (res, tag)
                } else {
                    (
                        format!("Already searched '{query}'. Output your <summary> tag now."),
                        tag,
                    )
                }
            }
            ResearchDirective::Fetch(url) => {
                let lbl = format!("Fetched: {url}");
                let tag = format!("<fetch>{url}</fetch>");
                if visited.insert(format!("fetch:{url}")) {
                    emit(
                        handles,
                        WorkerOutputEvent::StageChanged {
                            chat_id,
                            stage: RelayState::Researching,
                        },
                    );
                    emit(
                        handles,
                        WorkerOutputEvent::ResearchStepStarted {
                            chat_id,
                            label: lbl.clone(),
                        },
                    );
                    let fetch_outcome = fetch_and_clean_url(
                        web_agent,
                        &url,
                        max_excerpt_chars,
                        max_search_snippets_chars,
                    );
                    if fetch_outcome.is_verified_source && !visited_urls.contains(&url) {
                        visited_urls.push(url.clone());
                    }
                    emit(
                        handles,
                        WorkerOutputEvent::ResearchStepCompleted {
                            chat_id,
                            label: lbl,
                        },
                    );
                    made_observation = true;
                    (
                        format!("SOURCE URL: {url}\n{}", fetch_outcome.observation_text),
                        tag,
                    )
                } else {
                    (
                        format!("Already fetched '{url}'. Output your <summary> tag now."),
                        tag,
                    )
                }
            }
        };

        emit(
            handles,
            WorkerOutputEvent::StageChanged {
                chat_id,
                stage: RelayState::Generating,
            },
        );

        if step_idx + 1 == max_research_steps {
            scratchpad.push_str(&format!("{emitted_tag}<|im_end|>"));
            scratchpad.push_str(&format!(
                "\n<|im_start|>user\n[Web Observation]\n{observation}\n\nResearch step limit reached. Write a concise, clean synthesis of the verified facts above with literal https:// source URLs next to each claim. Do NOT output <search> or <fetch> tags.<|im_end|>\n<|im_start|>assistant\n"
            ));
            let final_synthesis =
                run_generation_pass(active, handles, chat_id, &scratchpad, false, false)?;
            let clean = strip_tags(&final_synthesis, &["think", "search", "fetch", "summary"]);
            return Ok(append_verified_urls(clean.trim().to_owned(), &visited_urls));
        }

        scratchpad.push_str(&format!(
            "\n<|im_start|>user\n[Web Observation]\n{observation}\n\nOutput either ONE more <search> or <fetch> tag if essential, or output <summary>your synthesized facts with literal https:// source URLs next to each claim</summary> now.<|im_end|>\n<|im_start|>assistant\n"
        ));

        let next_output = run_generation_pass(active, handles, chat_id, &scratchpad, false, true)?;
        let outside_think = strip_tags(&next_output, &["think"]);
        match parse_directive(&outside_think) {
            Some(ResearchDirective::Summary(summary)) => {
                return Ok(append_verified_urls(summary, &visited_urls));
            }
            Some(next_dir) => current_directive = next_dir,
            None => {
                let cleaned = strip_tags(&outside_think, &["search", "fetch", "summary"]);
                if !cleaned.trim().is_empty() {
                    return Ok(append_verified_urls(
                        cleaned.trim().to_owned(),
                        &visited_urls,
                    ));
                }
                break;
            }
        }
    }

    if made_observation {
        scratchpad.push_str(
            "\n<|im_start|>user\nWrite a concise, clean synthesis of the verified facts from the [Web Observation] blocks above with literal https:// source URLs next to each claim.<|im_end|>\n<|im_start|>assistant\n",
        );
        let fallback_synthesis =
            run_generation_pass(active, handles, chat_id, &scratchpad, false, false)?;
        let clean = strip_tags(
            &fallback_synthesis,
            &["think", "search", "fetch", "summary"],
        );
        return Ok(append_verified_urls(clean.trim().to_owned(), &visited_urls));
    }

    Ok(String::new())
}

fn append_verified_urls(mut summary: String, visited_urls: &[String]) -> String {
    let missing: Vec<&String> = visited_urls
        .iter()
        .filter(|u| !summary.contains(u.as_str()))
        .collect();
    if !missing.is_empty() {
        summary.push_str("\n\nVerified Source URLs:\n");
        for url in missing {
            summary.push_str(&format!("- {url}\n"));
        }
    }
    summary
}

fn rollback_kv_to(active: &mut ResidentTextModel, target_pos: usize) -> Result<(), WorkerError> {
    if target_pos == 0 {
        active.ctx.clear_kv_cache();
        active.cached_tokens.clear();
        return Ok(());
    }

    match active
        .ctx
        .clear_kv_cache_seq(Some(0), Some(target_pos as u32), None)
    {
        Ok(true) => {
            active.cached_tokens.truncate(target_pos);
            Ok(())
        }
        Ok(false) | Err(_) => {
            active.ctx.clear_kv_cache();
            active.cached_tokens.clear();
            Ok(())
        }
    }
}

fn append_context_to_last_user(history: &mut [ChatMessage], ctx: &str) {
    if let Some(last_user) = history
        .iter_mut()
        .rev()
        .find(|m| m.role == MessageRole::User)
    {
        match &mut last_user.injected_context {
            Some(existing) => {
                existing.push_str("\n\n");
                existing.push_str(ctx);
            }
            None => {
                last_user.injected_context = Some(ctx.to_owned());
            }
        }
    }
}

fn generate_visual_brief(
    active: &mut ResidentTextModel,
    handles: &WorkerHandles,
    chat_id: Uuid,
    history: &[ChatMessage],
    user_prompt: &str,
) -> Result<String, WorkerError> {
    let prior_history = if history.len() > 1 {
        &history[..history.len() - 1]
    } else {
        history
    };
    let system_prompt = build_main_system_prompt(active.config.system_prompt_addon.as_deref());
    let mut brief_prompt = format_chat_prompt(&system_prompt, prior_history, "");
    if let Some(stripped) = brief_prompt.strip_suffix("<|im_start|>assistant\n") {
        brief_prompt = stripped.to_owned();
    }
    brief_prompt.push_str(&format!(
        "<|im_start|>user\n[Internal Visual Brief Request]\nThe user just attached image(s) with this message: \"{user_prompt}\"\nIn 2 to 3 concise sentences, summarize the relevant context from our conversation so far and specify what exact details a vision parser should look for in the attached image(s). Output plain text only, with no <think> or action tags.<|im_end|>\n<|im_start|>assistant\n"
    ));

    let raw = run_generation_pass(active, handles, chat_id, &brief_prompt, false, false)?;
    let clean = strip_tags(&raw, &["think", "search", "fetch", "summary"]);
    Ok(clean.trim().to_owned())
}

fn read_text_attachment(
    name: &str,
    path: &std::path::Path,
    max_chars: usize,
) -> Result<String, WorkerError> {
    let bytes = std::fs::read(path)
        .map_err(|e| WorkerError::Backend(format!("Failed to read '{name}': {e}")))?;
    if bytes.contains(&0) {
        return Err(WorkerError::Backend(format!(
            "Binary file '{name}' cannot be attached as text."
        )));
    }
    let raw = String::from_utf8_lossy(&bytes);
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("text");
    let total_chars = raw.chars().count();
    if total_chars > max_chars {
        let truncated: String = raw.chars().take(max_chars).collect();
        Ok(format!(
            "[Attached File: {name} (truncated to {max_chars} of {total_chars} chars)]\n```{ext}\n{truncated}\n```"
        ))
    } else {
        Ok(format!("[Attached File: {name}]\n```{ext}\n{raw}\n```"))
    }
}
