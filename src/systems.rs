use crate::protocol::{
    ActiveChat, ActiveTurnControl, ChatMessage, ChatSessionId, ChatTitle, LastModified,
    MessageRole, RelayState, SessionListCache, StartTurnEvent, TurnStep, WorkerOutputEvent,
    WorkerWakeHandle,
};
use crate::sessions::{load_chat_from_disk, persist_active_chat, save_chat_to_disk};
use avilex::prelude::*;

pub(crate) fn startup_banner_system(mut chat: ResMut<ActiveChat>) {
    chat.messages.push(ChatMessage {
        role: MessageRole::System,
        content: String::from("Startup preflight passed. Ready."),
        attached_names: Vec::new(),
        injected_context: None,
        steps: Vec::new(),
    });
}

pub(crate) fn handle_turn_system(
    commands: Commands,
    reader: EventReader<StartTurnEvent>,
    mut chat: ResMut<ActiveChat>,
    mut control: ResMut<ActiveTurnControl>,
    mut next_state: ResMut<NextState<RelayState>>,
    mut cache: ResMut<SessionListCache>,
    mut query: Query<(Entity, &ChatSessionId, &mut ChatTitle, &mut LastModified)>,
) {
    for event in reader.read() {
        if event.chat_id != chat.id {
            continue;
        }
        let attached_names: Vec<String> = event
            .attachments
            .iter()
            .map(|a| a.name().to_owned())
            .collect();

        chat.last_error = None;
        chat.messages.push(ChatMessage {
            role: MessageRole::User,
            content: event.prompt.clone(),
            attached_names,
            injected_context: None,
            steps: Vec::new(),
        });

        persist_active_chat(&commands, &mut chat, &mut cache, &mut query);

        let is_idle = control.generating_chat_id.is_none() && control.pending_turns.is_empty();
        control.pending_turns.push_back(event.clone());
        if is_idle {
            control.generating_chat_id = Some(chat.id);
            next_state.set(if !event.attachments.iter().any(|a| a.is_image()) {
                RelayState::Generating
            } else {
                RelayState::VisionParsing
            });
        }
    }
}

pub(crate) fn notify_worker_system(
    control: Res<ActiveTurnControl>,
    wake_handle: Res<WorkerWakeHandle>,
) {
    if !control.pending_turns.is_empty() {
        wake_handle.0.unpark();
    }
}

pub(crate) fn sync_worker_output_system(
    commands: Commands,
    reader: EventReader<WorkerOutputEvent>,
    mut chat: ResMut<ActiveChat>,
    mut control: ResMut<ActiveTurnControl>,
    mut next_state: ResMut<NextState<RelayState>>,
    mut cache: ResMut<SessionListCache>,
    mut query: Query<(Entity, &ChatSessionId, &mut ChatTitle, &mut LastModified)>,
) {
    for event in reader.read() {
        match event {
            WorkerOutputEvent::StageChanged { chat_id, stage } => {
                control.generating_chat_id = Some(*chat_id);
                if *chat_id == chat.id {
                    next_state.set(stage.clone());
                }
                if *chat_id == chat.id {
                    if *stage == RelayState::Generating {
                        ensure_assistant_slot(&mut chat.messages);
                    } else if *stage == RelayState::Researching
                        && let Some(last) = chat.messages.last_mut()
                        && last.role == MessageRole::Assistant
                    {
                        last.content.clear();
                    }
                } else if *stage == RelayState::Researching
                    && session_exists(&query, *chat_id)
                    && let Ok(mut stored) = load_chat_from_disk(*chat_id)
                    && let Some(last) = stored.messages.last_mut()
                    && last.role == MessageRole::Assistant
                {
                    last.content.clear();
                    save_chat_to_disk(&stored);
                }
            }
            WorkerOutputEvent::ThoughtChunk { chat_id, chunk } => {
                let apply = |msg: &mut ChatMessage| {
                    if let Some(TurnStep::Thought { text, completed }) = msg.steps.last_mut()
                        && !*completed
                    {
                        text.push_str(chunk);
                    } else {
                        msg.steps.push(TurnStep::Thought {
                            text: chunk.clone(),
                            completed: false,
                        });
                    }
                };
                if *chat_id == chat.id {
                    ensure_assistant_slot(&mut chat.messages);
                    if let Some(last) = chat.messages.last_mut() {
                        apply(last);
                    }
                } else if session_exists(&query, *chat_id)
                    && let Ok(mut stored) = load_chat_from_disk(*chat_id)
                {
                    ensure_assistant_slot(&mut stored.messages);
                    if let Some(last) = stored.messages.last_mut() {
                        apply(last);
                    }
                    save_chat_to_disk(&stored);
                }
            }
            WorkerOutputEvent::ThoughtFinished { chat_id } => {
                let finish = |msg: &mut ChatMessage| {
                    if let Some(TurnStep::Thought { text, completed }) = msg.steps.last_mut()
                        && !*completed
                    {
                        *text = text.trim().to_owned();
                        *completed = true;
                    }
                };
                if *chat_id == chat.id {
                    if let Some(last) = chat.messages.last_mut() {
                        finish(last);
                    }
                } else if session_exists(&query, *chat_id)
                    && let Ok(mut stored) = load_chat_from_disk(*chat_id)
                {
                    if let Some(last) = stored.messages.last_mut() {
                        finish(last);
                    }
                    save_chat_to_disk(&stored);
                }
            }
            WorkerOutputEvent::ResearchStepStarted { chat_id, label } => {
                if *chat_id == chat.id {
                    ensure_assistant_slot(&mut chat.messages);
                    if let Some(last) = chat.messages.last_mut() {
                        last.steps.push(TurnStep::Research {
                            label: label.clone(),
                            completed: false,
                        });
                    }
                } else if session_exists(&query, *chat_id)
                    && let Ok(mut stored) = load_chat_from_disk(*chat_id)
                {
                    ensure_assistant_slot(&mut stored.messages);
                    if let Some(last) = stored.messages.last_mut() {
                        last.steps.push(TurnStep::Research {
                            label: label.clone(),
                            completed: false,
                        });
                    }
                    save_chat_to_disk(&stored);
                }
            }
            WorkerOutputEvent::ResearchStepCompleted { chat_id, label } => {
                let complete = |msg: &mut ChatMessage| {
                    if let Some(TurnStep::Research { completed, .. }) = msg
                        .steps
                        .iter_mut()
                        .rev()
                        .find(|s| matches!(s, TurnStep::Research { label: l, completed: false } if l == label))
                    {
                        *completed = true;
                    }
                };
                if *chat_id == chat.id {
                    if let Some(last) = chat.messages.last_mut() {
                        complete(last);
                    }
                } else if session_exists(&query, *chat_id)
                    && let Ok(mut stored) = load_chat_from_disk(*chat_id)
                {
                    if let Some(last) = stored.messages.last_mut() {
                        complete(last);
                    }
                    save_chat_to_disk(&stored);
                }
            }
            WorkerOutputEvent::InjectedContext { chat_id, context } => {
                if *chat_id == chat.id {
                    attach_injected_context(&mut chat.messages, context);
                } else if session_exists(&query, *chat_id)
                    && let Ok(mut stored) = load_chat_from_disk(*chat_id)
                {
                    attach_injected_context(&mut stored.messages, context);
                    save_chat_to_disk(&stored);
                }
            }
            WorkerOutputEvent::TokenChunk { chat_id, chunk } => {
                if *chat_id == chat.id {
                    ensure_assistant_slot(&mut chat.messages);
                    if let Some(last) = chat.messages.last_mut() {
                        last.content.push_str(chunk);
                    }
                } else if session_exists(&query, *chat_id)
                    && let Ok(mut stored) = load_chat_from_disk(*chat_id)
                {
                    ensure_assistant_slot(&mut stored.messages);
                    if let Some(last) = stored.messages.last_mut() {
                        last.content.push_str(chunk);
                    }
                    save_chat_to_disk(&stored);
                }
            }
            WorkerOutputEvent::TurnFinished { chat_id } => {
                if control.generating_chat_id == Some(*chat_id) {
                    control.generating_chat_id = None;
                }
                if control.cancel_chat_id == Some(*chat_id) {
                    control.cancel_chat_id = None;
                }
                if control.pending_turns.is_empty() && control.generating_chat_id.is_none() {
                    next_state.set(RelayState::Idle);
                }
                let finish_steps = |msg: &mut ChatMessage| {
                    for step in &mut msg.steps {
                        match step {
                            TurnStep::Thought { completed, .. }
                            | TurnStep::Research { completed, .. } => *completed = true,
                        }
                    }
                };
                if *chat_id == chat.id {
                    if let Some(last) = chat.messages.last_mut()
                        && last.role == MessageRole::Assistant
                    {
                        finish_steps(last);
                    }
                    persist_active_chat(&commands, &mut chat, &mut cache, &mut query);
                } else if session_exists(&query, *chat_id)
                    && let Ok(mut stored) = load_chat_from_disk(*chat_id)
                {
                    if let Some(last) = stored.messages.last_mut()
                        && last.role == MessageRole::Assistant
                    {
                        finish_steps(last);
                    }
                    save_chat_to_disk(&stored);
                }
            }
            WorkerOutputEvent::VramError { chat_id, message } => {
                if control.generating_chat_id == Some(*chat_id) {
                    control.generating_chat_id = None;
                }
                if control.cancel_chat_id == Some(*chat_id) {
                    control.cancel_chat_id = None;
                }
                if control.pending_turns.is_empty() && control.generating_chat_id.is_none() {
                    next_state.set(RelayState::Idle);
                }
                if *chat_id == chat.id {
                    chat.last_error = Some(message.clone());
                } else if session_exists(&query, *chat_id)
                    && let Ok(mut stored) = load_chat_from_disk(*chat_id)
                {
                    stored.last_error = Some(message.clone());
                    save_chat_to_disk(&stored);
                }
            }
        }
    }
}

fn session_exists(
    query: &Query<(Entity, &ChatSessionId, &mut ChatTitle, &mut LastModified)>,
    target_id: uuid::Uuid,
) -> bool {
    query.iter().any(|(_, sid, _, _)| sid.0 == target_id)
}

fn ensure_assistant_slot(messages: &mut Vec<ChatMessage>) {
    let needs_slot = messages
        .last()
        .is_none_or(|msg| msg.role != MessageRole::Assistant);
    if needs_slot {
        messages.push(ChatMessage {
            role: MessageRole::Assistant,
            content: String::new(),
            attached_names: Vec::new(),
            injected_context: None,
            steps: Vec::new(),
        });
    }
}

fn attach_injected_context(messages: &mut [ChatMessage], ctx: &str) {
    if let Some(last_user) = messages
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
