use crate::protocol::{
    AttachmentInput, ChatMessage, MessageRole, RelayState, SessionActionEvent, SessionSummary,
    StartTurnEvent, UiHandles,
};
use eframe::egui;
use std::{
    io::Read,
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver},
    thread::JoinHandle,
};
use uuid::Uuid;
use winit::platform::wayland::EventLoopBuilderExtWayland;
use winit::platform::x11::EventLoopBuilderExtX11;

const MAX_ATTACHMENTS: usize = 4;

struct PendingAttachment {
    input: AttachmentInput,
    texture: Option<egui::TextureHandle>,
}

struct RelayUiApp {
    input_text: String,
    renaming_id: Option<Uuid>,
    rename_buffer: String,
    pending_attachments: Vec<PendingAttachment>,
    attachment_error: Option<String>,
    file_dialog_rx: Option<Receiver<Vec<PathBuf>>>,
    paste_counter: usize,
    handles: UiHandles,
    just_started_renaming: bool,
}

impl RelayUiApp {
    fn send_prompt(&mut self, chat_id: Uuid) {
        let prompt = std::mem::take(&mut self.input_text);
        let attachments: Vec<AttachmentInput> = self
            .pending_attachments
            .drain(..)
            .map(|att| att.input)
            .collect();
        self.attachment_error = None;

        self.handles.turn_writer.scope(|w| {
            w.send(StartTurnEvent {
                chat_id,
                prompt,
                attachments,
            });
        });
    }

    fn vision_enabled(&self) -> bool {
        self.handles
            .config_reader
            .scope(|c| c.vision_parser.is_some())
    }

    fn poll_file_dialog(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.file_dialog_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(paths) => {
                self.file_dialog_rx = None;
                let vision_enabled = self.vision_enabled();
                for path in paths {
                    self.attach_path(ctx, &path, vision_enabled);
                }
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.file_dialog_rx = None;
            }
            Err(mpsc::TryRecvError::Empty) => {}
        }
    }

    fn open_file_dialog(&mut self) {
        if self.file_dialog_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.file_dialog_rx = Some(rx);
        std::thread::spawn(move || {
            if let Some(files) = rfd::FileDialog::new().pick_files() {
                let _ = tx.send(files);
            }
        });
    }

    fn handle_clipboard_paste(&mut self, ui: &mut egui::Ui, vision_enabled: bool) {
        let mut pasted_texts = Vec::new();
        let mut cmd_v_pressed = false;
        ui.ctx().input_mut(|i| {
            cmd_v_pressed = i.modifiers.command && i.key_pressed(egui::Key::V);
            i.events.retain(|ev| {
                if let egui::Event::Paste(text) = ev
                    && let Some(path) = parse_pasted_image_path(text)
                {
                    pasted_texts.push(path);
                    return false;
                }
                true
            });
        });

        if !pasted_texts.is_empty() {
            if !vision_enabled {
                self.attachment_error = Some(String::from(
                    "Enable [vision_parser] in config.toml to attach images.",
                ));
            } else {
                for path in pasted_texts {
                    self.attach_path(ui.ctx(), &path, vision_enabled);
                }
            }
            return;
        }

        if cmd_v_pressed
            && let Ok(mut cb) = arboard::Clipboard::new()
            && let Ok(img) = cb.get_image()
        {
            if !vision_enabled {
                self.attachment_error = Some(String::from(
                    "Enable [vision_parser] in config.toml to attach images.",
                ));
            } else {
                self.attach_rgba_clipboard(ui.ctx(), img.width, img.height, img.bytes.into_owned());
            }
        }
    }

    fn attach_path(&mut self, ctx: &egui::Context, path: &Path, vision_enabled: bool) {
        if self.pending_attachments.len() >= MAX_ATTACHMENTS {
            self.attachment_error = Some(format!(
                "Maximum of {MAX_ATTACHMENTS} attachments allowed per message."
            ));
            return;
        }
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| String::from("attachment"));

        if is_supported_image_ext(path) {
            if !vision_enabled {
                self.attachment_error = Some(String::from(
                    "Enable [vision_parser] in config.toml to attach images (text/code files are supported).",
                ));
                return;
            }
            let Ok(dyn_img) = image::open(path) else {
                self.attachment_error =
                    Some(format!("Failed to decode image '{}'.", path.display()));
                return;
            };
            let rgba = dyn_img.to_rgba8();
            let size = [rgba.width() as usize, rgba.height() as usize];
            let color_image = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
            let tex_id = format!("preview-{}-{}", name, Uuid::new_v4());
            let texture = ctx.load_texture(tex_id, color_image, egui::TextureOptions::LINEAR);

            self.attachment_error = None;
            self.pending_attachments.push(PendingAttachment {
                input: AttachmentInput::ImagePath {
                    name,
                    path: path.to_path_buf(),
                },
                texture: Some(texture),
            });
            return;
        }

        if is_readable_text_file(path) {
            let Ok(bytes) = std::fs::read(path) else {
                self.attachment_error = Some(format!("Failed to read file '{}'.", path.display()));
                return;
            };
            if bytes.contains(&0) {
                self.attachment_error = Some(format!(
                    "Binary file '{}' is not supported.",
                    path.display()
                ));
                return;
            }
            self.attachment_error = None;
            self.pending_attachments.push(PendingAttachment {
                input: AttachmentInput::TextFile {
                    name,
                    path: path.to_path_buf(),
                },
                texture: None,
            });
            return;
        }

        self.attachment_error = Some(format!("Unsupported file type '{}'.", path.display()));
    }

    fn attach_rgba_clipboard(
        &mut self,
        ctx: &egui::Context,
        width: usize,
        height: usize,
        rgba_bytes: Vec<u8>,
    ) {
        if self.pending_attachments.len() >= MAX_ATTACHMENTS {
            self.attachment_error = Some(format!(
                "Maximum of {MAX_ATTACHMENTS} attachments allowed per message."
            ));
            return;
        }
        let Some(rgba) = image::RgbaImage::from_raw(width as u32, height as u32, rgba_bytes) else {
            self.attachment_error = Some(String::from("Invalid clipboard image dimensions."));
            return;
        };

        let mut png_bytes = Vec::new();
        let dyn_img = image::DynamicImage::ImageRgba8(rgba.clone());
        if dyn_img
            .write_to(
                &mut std::io::Cursor::new(&mut png_bytes),
                image::ImageFormat::Png,
            )
            .is_err()
        {
            self.attachment_error = Some(String::from("Failed to encode clipboard image."));
            return;
        }

        self.paste_counter += 1;
        let name = format!("pasted-image-{}.png", self.paste_counter);
        let color_image = egui::ColorImage::from_rgba_unmultiplied([width, height], rgba.as_raw());
        let texture = ctx.load_texture(
            format!("clip-{}-{}", name, Uuid::new_v4()),
            color_image,
            egui::TextureOptions::LINEAR,
        );

        self.attachment_error = None;
        self.pending_attachments.push(PendingAttachment {
            input: AttachmentInput::ImageBytes { name, png_bytes },
            texture: Some(texture),
        });
    }

    fn render_input_bar(&mut self, ui: &mut egui::Ui, active_id: Uuid, is_active_generating: bool) {
        let vision_enabled = self.vision_enabled();
        let cyan = egui::Color32::from_rgb(0, 229, 255);
        let crimson = egui::Color32::from_rgb(255, 23, 68);

        egui::Panel::bottom("chat_input_bar")
            .resizable(false)
            .show(ui, |ui| {
                ui.add_space(6.0);
                let enter_pressed = ui.ctx().input_mut(|i| {
                    !i.modifiers.shift && i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)
                });
                let has_text = !self.input_text.trim().is_empty();
                let can_send = !is_active_generating && has_text;

                if let Some(err) = self.attachment_error.clone() {
                    ui.horizontal(|ui| {
                        ui.colored_label(crimson, &err);
                        if ui.small_button("×").clicked() {
                            self.attachment_error = None;
                        }
                    });
                    ui.add_space(4.0);
                }

                egui::Frame::new()
                    .fill(egui::Color32::BLACK)
                    .stroke(egui::Stroke::new(1.0, cyan))
                    .corner_radius(egui::CornerRadius::same(2))
                    .inner_margin(egui::Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());

                        if !self.pending_attachments.is_empty() {
                            let mut remove_idx = None;
                            egui::ScrollArea::horizontal()
                                .id_salt("attachment_preview_strip")
                                .max_height(175.0)
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        for (idx, item) in
                                            self.pending_attachments.iter().enumerate()
                                        {
                                            egui::Frame::new()
                                                .fill(egui::Color32::BLACK)
                                                .stroke(egui::Stroke::new(1.0, cyan))
                                                .corner_radius(egui::CornerRadius::same(2))
                                                .inner_margin(egui::Margin::same(6))
                                                .show(ui, |ui| {
                                                    ui.vertical(|ui| {
                                                        ui.horizontal(|ui| {
                                                            ui.label(
                                                                egui::RichText::new(
                                                                    item.input.name(),
                                                                )
                                                                .size(12.0)
                                                                .color(cyan),
                                                            );
                                                            let rm = egui::Button::new(
                                                                egui::RichText::new("×")
                                                                    .size(13.0)
                                                                    .strong()
                                                                    .color(crimson),
                                                            )
                                                            .min_size(egui::vec2(18.0, 18.0));
                                                            if ui
                                                                .add(rm)
                                                                .on_hover_text("Remove attachment")
                                                                .clicked()
                                                            {
                                                                remove_idx = Some(idx);
                                                            }
                                                        });
                                                        if let Some(tex) = &item.texture {
                                                            let tex_size = tex.resolution_vec2();
                                                            let max_h = 156.0_f32;
                                                            let scale = if tex_size.y > max_h {
                                                                max_h / tex_size.y
                                                            } else {
                                                                1.0
                                                            };
                                                            ui.add(
                                                                egui::Image::new(tex)
                                                                    .fit_to_exact_size(
                                                                        tex_size * scale,
                                                                    ),
                                                            );
                                                        } else {
                                                            ui.small(
                                                                egui::RichText::new("Text / Code")
                                                                    .color(egui::Color32::WHITE),
                                                            );
                                                        }
                                                    });
                                                });
                                        }
                                    });
                                });
                            if let Some(idx) = remove_idx {
                                self.pending_attachments.remove(idx);
                                self.attachment_error = None;
                            }
                            ui.add_space(6.0);
                        }

                        let response = egui::ScrollArea::vertical()
                            .id_salt("input_scroll")
                            .max_height(130.0)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.add(
                                    egui::TextEdit::multiline(&mut self.input_text)
                                        .frame(egui::Frame::NONE)
                                        .font(egui::TextStyle::Body)
                                        .desired_rows(2)
                                        .desired_width(ui.available_width())
                                        .hint_text("Ask anything... (Shift+Enter for newline)"),
                                )
                            })
                            .inner;

                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            let can_attach = !is_active_generating
                                && self.pending_attachments.len() < MAX_ATTACHMENTS;
                            let attach_btn = egui::Button::new(
                                egui::RichText::new("+")
                                    .size(17.0)
                                    .strong()
                                    .color(if can_attach {
                                        cyan
                                    } else {
                                        egui::Color32::GRAY
                                    }),
                            )
                            .corner_radius(egui::CornerRadius::same(2))
                            .min_size(egui::vec2(32.0, 32.0));

                            let hover_msg = if vision_enabled {
                                "Attach up to 4 images or text/code files"
                            } else {
                                "Attach up to 4 text/code files (enable [vision_parser] in config.toml for images)"
                            };
                            let btn_resp = ui
                                .add_enabled(can_attach, attach_btn)
                                .on_hover_text(hover_msg)
                                .on_disabled_hover_text(
                                    if self.pending_attachments.len() >= MAX_ATTACHMENTS {
                                        "Maximum of 4 attachments reached"
                                    } else {
                                        "Wait for current generation to finish"
                                    },
                                );
                            if btn_resp.clicked() {
                                self.open_file_dialog();
                            }

                            ui.add_space((ui.available_width() - 114.0).max(0.0));
                            if is_active_generating {
                                if render_stop_button(ui) {
                                    self.dispatch_session(SessionActionEvent::StopGeneration);
                                }
                            } else {
                                let send_clicked = render_send_button(ui, can_send);
                                if (send_clicked || enter_pressed) && can_send {
                                    self.send_prompt(active_id);
                                    response.request_focus();
                                }
                            }
                        });
                    });
                ui.add_space(6.0);
            });
    }

    fn dispatch_session(&self, action: SessionActionEvent) {
        self.handles.session_writer.scope(|w| {
            w.send(action);
        });
    }

    fn render_sidebar(&mut self, ui: &mut egui::Ui, active_id: Uuid, generating_id: Option<Uuid>) {
        egui::Panel::left("chat_sessions_sidebar")
            .resizable(true)
            .default_size(220.0)
            .min_size(160.0)
            .max_size(320.0)
            .show(ui, |ui| {
                ui.add_space(6.0);
                if ui
                    .add(egui::Button::new("+ New Chat").min_size(egui::vec2(140.0, 32.0)))
                    .clicked()
                {
                    self.renaming_id = None;
                    self.dispatch_session(SessionActionEvent::NewChat);
                }
                ui.add_space(6.0);
                ui.separator();

                let sessions: Vec<SessionSummary> =
                    self.handles.sessions_reader.scope(|s| s.0.clone());

                egui::ScrollArea::vertical()
                    .auto_shrink([true, false])
                    .show(ui, |ui| {
                        for session in &sessions {
                            self.render_session_row(
                                ui,
                                session,
                                session.id == active_id,
                                generating_id == Some(session.id),
                            );
                            ui.add_space(2.0);
                        }
                    });
            });
    }

    fn render_session_row(
        &mut self,
        ui: &mut egui::Ui,
        session: &SessionSummary,
        is_active: bool,
        is_generating: bool,
    ) {
        let crimson = egui::Color32::from_rgb(255, 23, 68);
        let emerald = egui::Color32::from_rgb(0, 230, 118);

        if self.renaming_id == Some(session.id) {
            let row_width = ui.available_width();
            ui.allocate_ui_with_layout(
                egui::vec2(row_width, 28.0),
                egui::Layout::right_to_left(egui::Align::Center),
                |ui| {
                    let is_valid = !self.rename_buffer.trim().is_empty();

                    let cancel_btn = egui::Button::new(
                        egui::RichText::new("×").size(15.0).strong().color(crimson),
                    )
                    .min_size(egui::vec2(24.0, 28.0));
                    let cancel_clicked = ui.add(cancel_btn).on_hover_text("Cancel").clicked();

                    let approve_color = if is_valid {
                        emerald
                    } else {
                        egui::Color32::DARK_GRAY
                    };
                    let approve_btn = egui::Button::new(
                        egui::RichText::new("✓")
                            .size(14.0)
                            .strong()
                            .color(approve_color),
                    )
                    .min_size(egui::vec2(24.0, 28.0));
                    let approve_clicked = ui
                        .add_enabled(is_valid, approve_btn)
                        .on_hover_text("Save")
                        .clicked();

                    let edit_width = ui.available_width().max(24.0);
                    let response = ui.add_sized(
                        [edit_width, 28.0],
                        egui::TextEdit::singleline(&mut self.rename_buffer),
                    );

                    if self.just_started_renaming {
                        response.request_focus();
                        self.just_started_renaming = false;
                    }

                    let enter_pressed =
                        response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let escape_pressed = ui.input(|i| i.key_pressed(egui::Key::Escape));

                    if approve_clicked || enter_pressed {
                        let new_title = self.rename_buffer.trim().to_owned();
                        if !new_title.is_empty() {
                            self.dispatch_session(SessionActionEvent::RenameChat(
                                session.id, new_title,
                            ));
                            self.renaming_id = None;
                        } else {
                            response.request_focus();
                        }
                    } else if cancel_clicked || escape_pressed || response.lost_focus() {
                        self.renaming_id = None;
                    }
                },
            );
            return;
        }

        let row_width = ui.available_width();
        ui.allocate_ui_with_layout(
            egui::vec2(row_width, 28.0),
            egui::Layout::right_to_left(egui::Align::Center),
            |ui| {
                let del_btn =
                    egui::Button::new(egui::RichText::new("×").size(15.0).strong().color(crimson))
                        .min_size(egui::vec2(24.0, 28.0));
                if ui.add(del_btn).on_hover_text("Delete chat").clicked() {
                    self.dispatch_session(SessionActionEvent::DeleteChat(session.id));
                }

                let rename_btn = egui::Button::new(
                    egui::RichText::new("✎")
                        .size(14.0)
                        .color(egui::Color32::WHITE),
                )
                .min_size(egui::vec2(24.0, 28.0));
                if ui.add(rename_btn).on_hover_text("Rename chat").clicked() {
                    self.renaming_id = Some(session.id);
                    self.rename_buffer = session.title.clone();
                    self.just_started_renaming = true;
                }

                let label_text = if is_generating {
                    format!("● {}", session.title)
                } else {
                    session.title.clone()
                };
                let title_color = if is_active {
                    egui::Color32::BLACK
                } else {
                    egui::Color32::WHITE
                };
                let title_width = ui.available_width().max(24.0);
                let btn = egui::Button::new(
                    egui::RichText::new(label_text)
                        .size(14.0)
                        .color(title_color),
                )
                .selected(is_active)
                .truncate()
                .min_size(egui::vec2(title_width, 28.0));

                let response = ui.add_sized([title_width, 28.0], btn);
                if response.double_clicked() {
                    self.renaming_id = Some(session.id);
                    self.rename_buffer = session.title.clone();
                    self.just_started_renaming = true;
                } else if response.clicked() && !is_active {
                    self.dispatch_session(SessionActionEvent::LoadChat(session.id));
                }
            },
        );
    }

    fn render_chat_log(
        &self,
        ui: &mut egui::Ui,
        current_state: &RelayState,
        is_active_generating: bool,
    ) {
        egui::CentralPanel::default().show(ui, |ui| {
            let title = self.handles.chat_reader.scope(|c| c.title.clone());
            ui.horizontal(|ui| {
                ui.heading(&title);
                if is_active_generating {
                    ui.add_space(12.0);
                    ui.add(egui::Spinner::new().color(egui::Color32::from_rgb(0, 229, 255)));
                    ui.label(status_label(current_state));
                }
            });
            ui.separator();

            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    self.handles.chat_reader.scope(|chat| {
                        if let Some(err) = &chat.last_error {
                            ui.colored_label(egui::Color32::LIGHT_RED, err);
                            ui.add_space(8.0);
                        }
                        for (idx, msg) in chat.messages.iter().enumerate() {
                            render_message(ui, idx, msg);
                            ui.add_space(10.0);
                        }
                        let awaiting_first_token = is_active_generating
                            && chat.messages.last().is_none_or(|m| {
                                m.role != MessageRole::Assistant || m.content.is_empty()
                            });
                        if awaiting_first_token {
                            render_thinking_bubble(ui, current_state);
                        }
                    });
                });
        });
    }
}

fn render_markdown(ui: &mut egui::Ui, text: &str) {
    let cyan = egui::Color32::from_rgb(0, 229, 255);
    let black = egui::Color32::BLACK;

    let mut in_code_block = false;
    let mut code_lang = String::new();
    let mut code_lines: Vec<&str> = Vec::new();
    let mut table_rows: Vec<Vec<String>> = Vec::new();

    for raw_line in text.split('\n') {
        let trimmed = raw_line.trim_end();

        if let Some(after_fence) = trimmed.trim_start().strip_prefix("```") {
            if !table_rows.is_empty() {
                render_markdown_table(ui, &table_rows);
                table_rows.clear();
            }
            if in_code_block {
                render_fenced_block(ui, &code_lang, &code_lines);
                in_code_block = false;
                code_lang.clear();
                code_lines.clear();
            } else {
                in_code_block = true;
                code_lang = after_fence.trim().to_owned();
                code_lines.clear();
            }
            continue;
        }

        if in_code_block {
            code_lines.push(trimmed);
            continue;
        }

        let t = trimmed.trim();

        if t.starts_with('|') && t.ends_with('|') && t.len() >= 2 {
            if is_table_separator(t) {
                continue;
            }
            table_rows.push(parse_table_row(t));
            continue;
        } else if !table_rows.is_empty() {
            render_markdown_table(ui, &table_rows);
            table_rows.clear();
        }

        if t.is_empty() {
            ui.add_space(6.0);
            continue;
        }

        if t == "---" || t == "***" || t == "___" {
            let (rect, _) =
                ui.allocate_exact_size(egui::vec2(ui.available_width(), 6.0), egui::Sense::hover());
            let y = rect.center().y;
            ui.painter().line_segment(
                [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
                egui::Stroke::new(1.0, cyan),
            );
            continue;
        }

        if let Some(h) = t.strip_prefix("### ") {
            ui.add_space(4.0);
            ui.label(egui::RichText::new(h).size(17.5).strong().color(cyan));
            continue;
        }
        if let Some(h) = t.strip_prefix("## ") {
            ui.add_space(5.0);
            ui.label(egui::RichText::new(h).size(19.0).strong().color(cyan));
            continue;
        }
        if let Some(h) = t.strip_prefix("# ") {
            ui.add_space(6.0);
            ui.label(egui::RichText::new(h).size(21.0).strong().color(cyan));
            continue;
        }

        if let Some(item) = t.strip_prefix("- ").or_else(|| t.strip_prefix("* ")) {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.label(egui::RichText::new("  • ").strong().color(cyan));
                render_inline_markdown(ui, item);
            });
            continue;
        }

        if let Some((num_prefix, rest)) = split_numbered_list(t) {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.label(
                    egui::RichText::new(format!("  {num_prefix} "))
                        .strong()
                        .color(cyan),
                );
                render_inline_markdown(ui, rest);
            });
            continue;
        }

        if let Some(quote) = t.strip_prefix("> ") {
            egui::Frame::new()
                .fill(black)
                .stroke(egui::Stroke::new(1.0, cyan))
                .corner_radius(egui::CornerRadius::same(2))
                .inner_margin(egui::Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        render_inline_markdown(ui, quote);
                    });
                });
            continue;
        }

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            render_inline_markdown(ui, trimmed);
        });
    }

    if !table_rows.is_empty() {
        render_markdown_table(ui, &table_rows);
    }

    if in_code_block && !code_lines.is_empty() {
        render_fenced_block(ui, &code_lang, &code_lines);
    }
}

fn is_table_separator(line: &str) -> bool {
    let inner = line.trim_matches('|').trim();
    if inner.is_empty() {
        return false;
    }
    inner.split('|').all(|cell| {
        let c = cell.trim();
        !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' ')) && c.contains('-')
    })
}

fn parse_table_row(line: &str) -> Vec<String> {
    let inner = line
        .strip_prefix('|')
        .unwrap_or(line)
        .strip_suffix('|')
        .unwrap_or(line);
    inner
        .split('|')
        .map(|cell| cell.trim().to_owned())
        .collect()
}

fn render_markdown_table(ui: &mut egui::Ui, rows: &[Vec<String>]) {
    let cyan = egui::Color32::from_rgb(0, 229, 255);
    let col_count = rows.iter().map(Vec::len).max().unwrap_or(0);
    if col_count == 0 {
        return;
    }

    let table_id = ui.make_persistent_id(("md_table", rows.len(), &rows));
    ui.add_space(4.0);
    egui::Frame::new()
        .fill(egui::Color32::BLACK)
        .stroke(egui::Stroke::new(1.0, cyan))
        .corner_radius(egui::CornerRadius::same(2))
        .inner_margin(egui::Margin::symmetric(10, 8))
        .show(ui, |ui| {
            let spacing_x = 16.0_f32;
            let total_spacing = spacing_x * (col_count.saturating_sub(1) as f32);
            let col_width = ((ui.available_width() - total_spacing) / (col_count as f32)).max(60.0);

            let grid_resp = egui::Grid::new(table_id)
                .num_columns(col_count)
                .spacing([spacing_x, 10.0])
                .min_col_width(col_width)
                .max_col_width(col_width)
                .striped(false)
                .show(ui, |ui| {
                    for (row_idx, row) in rows.iter().enumerate() {
                        for col_idx in 0..col_count {
                            let cell = row.get(col_idx).map(String::as_str).unwrap_or("");
                            ui.vertical(|ui| {
                                ui.set_width(col_width);
                                if row_idx == 0 {
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(cell).strong().color(cyan),
                                        )
                                        .wrap(),
                                    );
                                } else {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing.x = 0.0;
                                        render_inline_markdown(ui, cell);
                                    });
                                }
                            });
                        }
                        ui.end_row();
                    }
                });

            let rect = grid_resp.response.rect;
            let painter = ui.painter();
            for col_idx in 1..col_count {
                let x = rect.left()
                    + (col_idx as f32) * col_width
                    + ((col_idx as f32) - 0.5) * spacing_x;
                painter.line_segment(
                    [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
                    egui::Stroke::new(1.0, cyan),
                );
            }
        });
    ui.add_space(4.0);
}

fn render_fenced_block(ui: &mut egui::Ui, lang: &str, lines: &[&str]) {
    let cyan = egui::Color32::from_rgb(0, 229, 255);
    let joined = lines.join("\n");
    let block_id = ui.make_persistent_id(("fenced_block", lang, &joined));
    let copied_at = ui.ctx().data_mut(|d| d.get_temp::<f64>(block_id));
    let now = ui.input(|i| i.time);
    let just_copied = copied_at.is_some_and(|t| now - t < 1.5);

    ui.add_space(4.0);
    egui::Frame::new()
        .fill(egui::Color32::BLACK)
        .stroke(egui::Stroke::new(1.0, cyan))
        .corner_radius(egui::CornerRadius::same(2))
        .inner_margin(egui::Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let header_label = if lang.is_empty() { "block" } else { lang };
                ui.label(
                    egui::RichText::new(header_label)
                        .size(13.0)
                        .monospace()
                        .strong()
                        .color(cyan),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let btn_label = if just_copied { "Copied!" } else { "Copy" };
                    let btn = egui::Button::new(egui::RichText::new(btn_label).size(12.5).color(
                        if just_copied {
                            egui::Color32::BLACK
                        } else {
                            cyan
                        },
                    ))
                    .fill(if just_copied {
                        cyan
                    } else {
                        egui::Color32::BLACK
                    })
                    .stroke(egui::Stroke::new(1.0, cyan))
                    .corner_radius(egui::CornerRadius::same(2))
                    .min_size(egui::vec2(52.0, 20.0));

                    if ui.add(btn).clicked() {
                        ui.ctx().copy_text(joined.clone());
                        ui.ctx().data_mut(|d| d.insert_temp(block_id, now));
                    }
                });
            });
            ui.add_space(4.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(&joined)
                        .size(14.5)
                        .monospace()
                        .color(egui::Color32::WHITE),
                )
                .wrap(),
            );
        });
    ui.add_space(4.0);
}

fn split_numbered_list(line: &str) -> Option<(&str, &str)> {
    let dot_pos = line.find(". ")?;
    if dot_pos == 0 || dot_pos > 4 {
        return None;
    }
    let digits = &line[..dot_pos];
    if digits.chars().all(|c| c.is_ascii_digit()) {
        Some((&line[..=dot_pos], &line[dot_pos + 2..]))
    } else {
        None
    }
}

fn render_inline_markdown(ui: &mut egui::Ui, mut text: &str) {
    let cyan = egui::Color32::from_rgb(0, 229, 255);
    let white = egui::Color32::WHITE;

    while !text.is_empty() {
        if let Some(after_tick) = text.strip_prefix('`')
            && let Some(end) = after_tick.find('`')
        {
            let code = &after_tick[..end];
            ui.label(egui::RichText::new(code).monospace().color(cyan));
            text = &after_tick[end + 1..];
            continue;
        }

        if let Some(after_bold) = text.strip_prefix("**")
            && let Some(end) = after_bold.find("**")
        {
            let bold_txt = &after_bold[..end];
            ui.label(egui::RichText::new(bold_txt).strong().color(white));
            text = &after_bold[end + 2..];
            continue;
        }

        if let Some(after_ital) = text.strip_prefix('*')
            && !after_ital.starts_with('*')
            && let Some(end) = after_ital.find('*')
        {
            let ital_txt = &after_ital[..end];
            ui.label(egui::RichText::new(ital_txt).italics().color(white));
            text = &after_ital[end + 1..];
            continue;
        }

        if let Some(after_bracket) = text.strip_prefix('[')
            && let Some(mid) = after_bracket.find("](")
            && let Some(close_paren) = after_bracket[mid + 2..].find(')')
        {
            let label = &after_bracket[..mid];
            let url = &after_bracket[mid + 2..mid + 2 + close_paren];
            if url.starts_with("http://") || url.starts_with("https://") {
                ui.hyperlink_to(egui::RichText::new(label).color(cyan), url);
                text = &after_bracket[mid + 2 + close_paren + 1..];
                continue;
            }
        }

        if text.starts_with("https://") || text.starts_with("http://") {
            let end = text
                .find(|c: char| c.is_whitespace() || matches!(c, ')' | ']' | '>' | '"' | '\''))
                .unwrap_or(text.len());
            let raw_url = &text[..end];
            let clean_url = raw_url.trim_end_matches(['.', ',', ';', ':', '!', '?']);
            let trailing = &raw_url[clean_url.len()..];
            ui.hyperlink_to(egui::RichText::new(clean_url).color(cyan), clean_url);
            if !trailing.is_empty() {
                ui.label(egui::RichText::new(trailing).color(white));
            }
            text = &text[end..];
            continue;
        }

        let first_char_len = text.chars().next().map_or(0, char::len_utf8);
        let next_special = text[first_char_len..]
            .find(['`', '*', '[', 'h'])
            .map(|idx| idx + first_char_len)
            .unwrap_or(text.len());

        ui.label(egui::RichText::new(&text[..next_special]).color(white));
        text = &text[next_special..];
    }
}

impl eframe::App for RelayUiApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        ui.ctx().request_repaint();
        let vision_enabled = self.vision_enabled();
        self.poll_file_dialog(ui.ctx());
        self.handle_clipboard_paste(ui, vision_enabled);

        let active_id = self.handles.chat_reader.scope(|c| c.id);
        let generating_id = self.handles.control_reader.scope(|c| c.generating_chat_id);
        let current_state = self.handles.state_reader.scope(|s| s.current().clone());
        let is_active_generating = generating_id == Some(active_id);

        self.render_sidebar(ui, active_id, generating_id);
        self.render_input_bar(ui, active_id, is_active_generating);
        self.render_chat_log(ui, &current_state, is_active_generating);
    }
}

fn is_supported_image_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp"
            )
        })
        .unwrap_or(false)
}

fn parse_pasted_image_path(text: &str) -> Option<PathBuf> {
    let trimmed = text.trim().trim_matches('"').trim_matches('\'');
    let candidate = if let Some(uri_path) = trimmed.strip_prefix("file://") {
        PathBuf::from(uri_path)
    } else {
        PathBuf::from(trimmed)
    };
    if candidate.is_file() && is_supported_image_ext(&candidate) {
        Some(candidate)
    } else {
        None
    }
}

fn status_label(state: &RelayState) -> &'static str {
    match state {
        RelayState::Idle => "",
        RelayState::VisionParsing => "Parsing image...",
        RelayState::Researching => "Researching...",
        RelayState::Generating => "Generating...",
    }
}

fn render_thinking_bubble(ui: &mut egui::Ui, state: &RelayState) {
    let cyan = egui::Color32::from_rgb(0, 229, 255);
    ui.vertical(|ui| {
        ui.small(egui::RichText::new("AI").strong().color(cyan));
        egui::Frame::new()
            .fill(egui::Color32::BLACK)
            .stroke(egui::Stroke::new(1.0, egui::Color32::WHITE))
            .corner_radius(egui::CornerRadius::same(2))
            .inner_margin(egui::Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().color(cyan));
                    ui.label(status_label(state));
                });
            });
    });
}

fn render_send_button(ui: &mut egui::Ui, can_send: bool) -> bool {
    let cyan = egui::Color32::from_rgb(0, 229, 255);
    let label = if can_send {
        egui::RichText::new("Send")
            .size(15.0)
            .strong()
            .color(egui::Color32::BLACK)
    } else {
        egui::RichText::new("Send")
            .size(15.0)
            .color(egui::Color32::WHITE)
    };

    let mut button = egui::Button::new(label)
        .corner_radius(egui::CornerRadius::same(2))
        .min_size(egui::vec2(72.0, 32.0));

    if can_send {
        button = button.fill(cyan).stroke(egui::Stroke::new(1.0, cyan));
    } else {
        button = button
            .fill(egui::Color32::BLACK)
            .stroke(egui::Stroke::new(1.0, egui::Color32::WHITE));
    }

    ui.add_enabled(can_send, button).clicked()
}

fn render_stop_button(ui: &mut egui::Ui) -> bool {
    let crimson = egui::Color32::from_rgb(255, 23, 68);
    let label = egui::RichText::new("Stop")
        .size(15.0)
        .strong()
        .color(egui::Color32::WHITE);
    let button = egui::Button::new(label)
        .fill(crimson)
        .stroke(egui::Stroke::new(1.0, egui::Color32::WHITE))
        .corner_radius(egui::CornerRadius::same(2))
        .min_size(egui::vec2(72.0, 32.0));
    ui.add(button).clicked()
}

fn render_message(ui: &mut egui::Ui, idx: usize, msg: &ChatMessage) {
    let cyan = egui::Color32::from_rgb(0, 229, 255);
    match msg.role {
        MessageRole::User => {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::BLACK)
                    .stroke(egui::Stroke::new(1.0, cyan))
                    .corner_radius(egui::CornerRadius::same(2))
                    .inner_margin(egui::Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.set_max_width(ui.available_width() * 0.75);
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::TOP), |ui| {
                            ui.vertical(|ui| {
                                for img_name in &msg.attached_names {
                                    ui.small(
                                        egui::RichText::new(format!("[Attached: {img_name}]"))
                                            .color(cyan),
                                    );
                                }
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(&msg.content)
                                            .color(egui::Color32::WHITE),
                                    )
                                    .wrap(),
                                );
                            });
                        });
                    });
            });
        }
        MessageRole::Assistant => {
            if msg.content.is_empty() && msg.steps.is_empty() {
                return;
            }
            let clean_answer =
                crate::research::strip_tags(&msg.content, &["think", "search", "fetch", "summary"]);
            ui.vertical(|ui| {
                ui.small(egui::RichText::new("AI").strong().color(cyan));
                if !msg.steps.is_empty() {
                    render_turn_steps(ui, idx, &msg.steps);
                    ui.add_space(4.0);
                }
                if !clean_answer.is_empty() {
                    egui::Frame::new()
                        .fill(egui::Color32::BLACK)
                        .stroke(egui::Stroke::new(1.0, egui::Color32::WHITE))
                        .corner_radius(egui::CornerRadius::same(2))
                        .inner_margin(egui::Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.set_max_width(ui.available_width() * 0.85);
                            render_markdown(ui, &clean_answer);
                        });
                }
            });
        }
        MessageRole::System => {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.add_space(8.0);
                ui.label(egui::RichText::new(&msg.content).size(13.0).color(cyan));
            });
            ui.add_space(6.0);
        }
    }
}

fn render_turn_steps(ui: &mut egui::Ui, msg_idx: usize, steps: &[crate::protocol::TurnStep]) {
    let cyan = egui::Color32::from_rgb(0, 229, 255);
    for (step_idx, step) in steps.iter().enumerate() {
        match step {
            crate::protocol::TurnStep::Thought { text, completed } => {
                let is_active = !*completed;
                let header = if is_active { "Thinking..." } else { "Thought" };
                let id = ui.make_persistent_id(("turn_step", msg_idx, step_idx));
                let was_active_id = id.with("was_active");
                let was_active = ui
                    .ctx()
                    .data_mut(|d| d.get_temp::<bool>(was_active_id))
                    .unwrap_or(false);

                let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
                    ui.ctx(),
                    id,
                    is_active,
                );
                if is_active {
                    state.set_open(true);
                } else if was_active {
                    state.set_open(false);
                }
                ui.ctx()
                    .data_mut(|d| d.insert_temp(was_active_id, is_active));

                state
                    .show_header(ui, |ui| {
                        if is_active {
                            ui.add(egui::Spinner::new().color(cyan));
                        } else {
                            ui.label(egui::RichText::new("✓").color(cyan));
                        }
                        ui.label(egui::RichText::new(header).color(cyan));
                    })
                    .body(|ui| {
                        egui::Frame::new()
                            .fill(egui::Color32::BLACK)
                            .stroke(egui::Stroke::new(1.0, cyan))
                            .corner_radius(egui::CornerRadius::same(2))
                            .inner_margin(egui::Margin::symmetric(10, 6))
                            .show(ui, |ui| {
                                ui.set_max_width(ui.available_width() * 0.85);
                                render_markdown(ui, text);
                            });
                    });
            }
            crate::protocol::TurnStep::Research { label, completed } => {
                ui.horizontal_wrapped(|ui| {
                    if *completed {
                        ui.label(egui::RichText::new("✓").color(cyan));
                    } else {
                        ui.add(egui::Spinner::new().color(cyan));
                    }
                    ui.add(
                        egui::Label::new(egui::RichText::new(label).color(egui::Color32::WHITE))
                            .wrap(),
                    );
                });
            }
        }
        ui.add_space(2.0);
    }
}

fn configure_fonts(ctx: &egui::Context) {
    ctx.all_styles_mut(|style| {
        if let Some(body) = style.text_styles.get_mut(&egui::TextStyle::Body) {
            body.size = 16.0;
        }
        if let Some(button) = style.text_styles.get_mut(&egui::TextStyle::Button) {
            button.size = 15.0;
        }
        if let Some(heading) = style.text_styles.get_mut(&egui::TextStyle::Heading) {
            heading.size = 22.0;
        }
    });
}

pub(crate) fn spawn_ui_thread(handles: UiHandles) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default().with_inner_size([1020.0, 680.0]),
            event_loop_builder: Some(Box::new(|builder| {
                EventLoopBuilderExtX11::with_any_thread(builder, true);
                EventLoopBuilderExtWayland::with_any_thread(builder, true);
            })),
            ..Default::default()
        };

        eframe::run_native(
            "avilex-relay",
            options,
            Box::new(|cc| {
                configure_fonts(&cc.egui_ctx);
                configure_theme(&cc.egui_ctx);
                Ok(Box::new(RelayUiApp {
                    input_text: String::new(),
                    renaming_id: None,
                    rename_buffer: String::new(),
                    pending_attachments: Vec::new(),
                    attachment_error: None,
                    file_dialog_rx: None,
                    paste_counter: 0,
                    handles,
                    just_started_renaming: false,
                }))
            }),
        )
        .expect("Failed to launch background eframe window");
    })
}

fn configure_theme(ctx: &egui::Context) {
    let black = egui::Color32::BLACK;
    let white = egui::Color32::WHITE;
    let cyan = egui::Color32::from_rgb(0, 229, 255);

    let mut visuals = egui::Visuals::dark();
    visuals.override_text_color = Some(white);
    visuals.panel_fill = black;
    visuals.window_fill = black;
    visuals.faint_bg_color = black;
    visuals.extreme_bg_color = black;
    visuals.window_stroke = egui::Stroke::new(1.0, white);
    visuals.window_corner_radius = egui::CornerRadius::ZERO;
    visuals.menu_corner_radius = egui::CornerRadius::ZERO;
    visuals.window_shadow = egui::epaint::Shadow::NONE;
    visuals.popup_shadow = egui::epaint::Shadow::NONE;

    visuals.selection.bg_fill = cyan;
    visuals.selection.stroke = egui::Stroke::new(1.5, black);

    let sharp_radius = egui::CornerRadius::same(2);

    visuals.widgets.noninteractive.bg_fill = black;
    visuals.widgets.noninteractive.weak_bg_fill = black;
    visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, white);
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, white);
    visuals.widgets.noninteractive.corner_radius = sharp_radius;

    visuals.widgets.inactive.bg_fill = black;
    visuals.widgets.inactive.weak_bg_fill = black;
    visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, white);
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, white);
    visuals.widgets.inactive.corner_radius = sharp_radius;

    visuals.widgets.hovered.bg_fill = black;
    visuals.widgets.hovered.weak_bg_fill = black;
    visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.5, cyan);
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.5, cyan);
    visuals.widgets.hovered.corner_radius = sharp_radius;

    visuals.widgets.active.bg_fill = cyan;
    visuals.widgets.active.weak_bg_fill = cyan;
    visuals.widgets.active.bg_stroke = egui::Stroke::new(1.5, cyan);
    visuals.widgets.active.fg_stroke = egui::Stroke::new(1.5, black);
    visuals.widgets.active.corner_radius = sharp_radius;

    visuals.widgets.open.bg_fill = black;
    visuals.widgets.open.weak_bg_fill = black;
    visuals.widgets.open.bg_stroke = egui::Stroke::new(1.0, cyan);
    visuals.widgets.open.fg_stroke = egui::Stroke::new(1.0, cyan);
    visuals.widgets.open.corner_radius = sharp_radius;

    ctx.set_visuals(visuals);

    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        if let Some(body) = style.text_styles.get_mut(&egui::TextStyle::Body) {
            body.size = 16.0;
        }
        if let Some(button) = style.text_styles.get_mut(&egui::TextStyle::Button) {
            button.size = 15.0;
        }
        if let Some(heading) = style.text_styles.get_mut(&egui::TextStyle::Heading) {
            heading.size = 22.0;
        }
    });
}

fn is_readable_text_file(path: &Path) -> bool {
    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = Vec::new();
    if std::io::Read::take(file, 65536)
        .read_to_end(&mut buf)
        .is_err()
    {
        return false;
    }
    if buf.contains(&0) {
        return false;
    }
    match std::str::from_utf8(&buf) {
        Ok(_) => true,
        Err(err) => err.error_len().is_none(),
    }
}
