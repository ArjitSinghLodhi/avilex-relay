use crate::protocol::{
    ActiveChat, ActiveTurnControl, ChatSessionId, ChatTitle, LastModified, MessageRole, RelayState,
    SessionActionEvent, SessionListCache, SessionSummary,
};
use avilex::prelude::*;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

const CHATS_DIR: &str = "chats";

pub(crate) fn on_remove_chat_session(world: &mut ExclusiveWorld, entity: &Entity) {
    if let Some(session) = world.entity(entity).get::<ChatSessionId>() {
        delete_chat_from_disk(session.0);
    }
}

pub(crate) fn load_saved_sessions_system(commands: Commands, mut cache: ResMut<SessionListCache>) {
    let _ = fs::create_dir_all(CHATS_DIR);
    let mut summaries = Vec::new();

    if let Ok(entries) = fs::read_dir(CHATS_DIR) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Some(chat) = read_chat_file(&path) {
                let modified = file_modified_secs(&path);
                commands.spawn((
                    ChatSessionId(chat.id),
                    ChatTitle(chat.title.clone()),
                    LastModified(modified),
                ));
                summaries.push(SessionSummary {
                    id: chat.id,
                    title: chat.title,
                    last_modified: modified,
                });
            }
        }
    }

    summaries.sort_by_key(|a| std::cmp::Reverse(a.last_modified));
    cache.0 = summaries;
}

pub(crate) fn manage_sessions_system(
    commands: Commands,
    reader: EventReader<SessionActionEvent>,
    mut chat: ResMut<ActiveChat>,
    mut control: ResMut<ActiveTurnControl>,
    mut next_state: ResMut<NextState<RelayState>>,
    mut cache: ResMut<SessionListCache>,
    mut query: Query<(Entity, &ChatSessionId, &mut ChatTitle, &mut LastModified)>,
) {
    let mut dirty_cache = false;

    for action in reader.read() {
        match action {
            SessionActionEvent::NewChat => {
                *chat = ActiveChat::default();
            }
            SessionActionEvent::LoadChat(target_id) => {
                if chat.id == *target_id {
                    continue;
                }
                match load_chat_from_disk(*target_id) {
                    Ok(loaded) => {
                        *chat = loaded;
                    }
                    Err(err) => {
                        if err.kind() == ErrorKind::NotFound {
                            despawn_session_entity(&commands, &mut query, *target_id);
                            dirty_cache = true;
                        }
                        chat.last_error = Some(String::from(
                            "Saved chat file was missing or unreadable and has been removed.",
                        ));
                    }
                }
            }
            SessionActionEvent::RenameChat(target_id, new_title) => {
                let trimmed = new_title.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let updated = trimmed.to_owned();
                if chat.id == *target_id {
                    chat.title = updated.clone();
                    save_chat_to_disk(&chat);
                } else if let Ok(mut stored) = load_chat_from_disk(*target_id) {
                    stored.title = updated.clone();
                    save_chat_to_disk(&stored);
                }
                for (_, sid, mut title, mut modified) in query.iter_mut() {
                    if sid.0 == *target_id {
                        title.0 = updated.clone();
                        modified.0 = unix_timestamp_secs();
                        dirty_cache = true;
                    }
                }
            }
            SessionActionEvent::DeleteChat(target_id) => {
                control.pending_turns.retain(|t| t.chat_id != *target_id);
                if control.generating_chat_id == Some(*target_id) {
                    control.cancel_chat_id = Some(*target_id);
                    control.generating_chat_id = None;
                    if control.pending_turns.is_empty() {
                        next_state.set(RelayState::Idle);
                    }
                }
                despawn_session_entity(&commands, &mut query, *target_id);
                cache.0.retain(|s| s.id != *target_id);
                if chat.id == *target_id {
                    *chat = ActiveChat::default();
                }
            }
            SessionActionEvent::StopGeneration => {
                control.pending_turns.retain(|t| t.chat_id != chat.id);
                if control.generating_chat_id == Some(chat.id) {
                    control.cancel_chat_id = Some(chat.id);
                    control.generating_chat_id = None;
                    if control.pending_turns.is_empty() {
                        next_state.set(RelayState::Idle);
                    }
                } else if let Some(active_id) = control.generating_chat_id {
                    control.cancel_chat_id = Some(active_id);
                    control.generating_chat_id = None;
                    if control.pending_turns.is_empty() {
                        next_state.set(RelayState::Idle);
                    }
                }
            }
        }
    }

    if dirty_cache {
        rebuild_cache_from_query(&mut cache, &query);
    }
}

pub(crate) fn persist_active_chat(
    commands: &Commands,
    chat: &mut ActiveChat,
    cache: &mut SessionListCache,
    query: &mut Query<(Entity, &ChatSessionId, &mut ChatTitle, &mut LastModified)>,
) {
    if chat.title == "New Chat"
        && let Some(first_user) = chat
            .messages
            .iter()
            .find(|m| m.role == MessageRole::User && !m.content.trim().is_empty())
    {
        chat.title = derive_title(&first_user.content);
    }

    save_chat_to_disk(chat);
    let now = unix_timestamp_secs();

    let mut found = false;
    for (_, sid, mut title, mut modified) in query.iter_mut() {
        if sid.0 == chat.id {
            title.0 = chat.title.clone();
            modified.0 = now;
            found = true;
        }
    }

    if !found {
        commands.spawn((
            ChatSessionId(chat.id),
            ChatTitle(chat.title.clone()),
            LastModified(now),
        ));
        let mut updated = cache.0.clone();
        updated.push(SessionSummary {
            id: chat.id,
            title: chat.title.clone(),
            last_modified: now,
        });
        updated.sort_by_key(|a| std::cmp::Reverse(a.last_modified));
        cache.0 = updated;
    } else {
        rebuild_cache_from_query(cache, query);
    }
}

pub(crate) fn save_chat_to_disk(chat: &ActiveChat) {
    let _ = fs::create_dir_all(CHATS_DIR);
    let final_path = chat_file_path(chat.id);
    let tmp_path = PathBuf::from(format!("{CHATS_DIR}/{}.json.tmp", chat.id));
    if let Ok(json) = serde_json::to_string_pretty(chat)
        && fs::write(&tmp_path, json).is_ok()
    {
        let _ = fs::rename(&tmp_path, &final_path);
    }
}

pub(crate) fn load_chat_from_disk(id: Uuid) -> std::io::Result<ActiveChat> {
    let raw = fs::read_to_string(chat_file_path(id))?;
    serde_json::from_str(&raw).map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e))
}

fn delete_chat_from_disk(id: Uuid) {
    let _ = fs::remove_file(chat_file_path(id));
}

fn chat_file_path(id: Uuid) -> PathBuf {
    PathBuf::from(format!("{CHATS_DIR}/{id}.json"))
}

fn read_chat_file(path: &Path) -> Option<ActiveChat> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn file_modified_secs(path: &Path) -> u64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .and_then(|t| t.duration_since(UNIX_EPOCH).map_err(std::io::Error::other))
        .map(|d| d.as_secs())
        .unwrap_or_else(|_| unix_timestamp_secs())
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(crate) fn next_unique_chat_id() -> Uuid {
    loop {
        let candidate = Uuid::new_v4();
        if !chat_file_path(candidate).exists() {
            return candidate;
        }
    }
}

fn derive_title(prompt: &str) -> String {
    let clean: String = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = clean.chars();
    let shortened: String = chars.by_ref().take(36).collect();
    if chars.next().is_some() {
        format!("{shortened}...")
    } else if shortened.is_empty() {
        String::from("New Chat")
    } else {
        shortened
    }
}

fn despawn_session_entity(
    commands: &Commands,
    query: &mut Query<(Entity, &ChatSessionId, &mut ChatTitle, &mut LastModified)>,
    target_id: Uuid,
) {
    for (entity, sid, _, _) in query.iter() {
        if sid.0 == target_id {
            commands.entity(entity).despawn();
        }
    }
}

fn rebuild_cache_from_query(
    cache: &mut SessionListCache,
    query: &Query<(Entity, &ChatSessionId, &mut ChatTitle, &mut LastModified)>,
) {
    let mut list: Vec<SessionSummary> = query
        .iter()
        .map(|(_, sid, title, modified)| SessionSummary {
            id: sid.0,
            title: title.0.clone(),
            last_modified: modified.0,
        })
        .collect();
    list.sort_by_key(|a| std::cmp::Reverse(a.last_modified));
    cache.0 = list;
}
