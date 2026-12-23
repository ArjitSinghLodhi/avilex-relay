use crate::config::{AppConfig, PinnedModelFiles};
use crate::sessions::next_unique_chat_id;
use avilex::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::thread::Thread;
use uuid::Uuid;

#[derive(States, Debug, Clone, PartialEq, Eq, Hash, Default)]
pub(crate) enum RelayState {
    #[default]
    Idle,
    VisionParsing,
    Researching,
    Generating,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum MessageRole {
    System,
    User,
    Assistant,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub(crate) enum TurnStep {
    Thought { text: String, completed: bool },
    Research { label: String, completed: bool },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ChatMessage {
    pub(crate) role: MessageRole,
    pub(crate) content: String,
    #[serde(default, alias = "attached_image_names")]
    pub(crate) attached_names: Vec<String>,
    #[serde(default)]
    pub(crate) injected_context: Option<String>,
    #[serde(default)]
    pub(crate) steps: Vec<TurnStep>,
}

#[derive(Resource, Serialize, Deserialize, Debug, Clone)]
pub(crate) struct ActiveChat {
    pub(crate) id: Uuid,
    pub(crate) title: String,
    pub(crate) messages: Vec<ChatMessage>,
    #[serde(skip)]
    pub(crate) last_error: Option<String>,
}

impl Default for ActiveChat {
    fn default() -> Self {
        Self {
            id: next_unique_chat_id(),
            title: String::from("New Chat"),
            messages: Vec::new(),
            last_error: None,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SessionSummary {
    pub(crate) id: Uuid,
    pub(crate) title: String,
    pub(crate) last_modified: u64,
}

#[derive(Resource, Default, Debug, Clone)]
pub(crate) struct SessionListCache(pub(crate) Vec<SessionSummary>);

#[derive(Resource, Default)]
pub(crate) struct ActiveTurnControl {
    pub(crate) generating_chat_id: Option<Uuid>,
    pub(crate) cancel_chat_id: Option<Uuid>,
    pub(crate) pending_turns: std::collections::VecDeque<StartTurnEvent>,
}

#[derive(Resource, Clone)]
pub(crate) struct WorkerWakeHandle(pub(crate) Thread);

#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[component(on_remove = crate::sessions::on_remove_chat_session)]
pub(crate) struct ChatSessionId(pub(crate) Uuid);

#[derive(Component, Debug, Clone)]
pub(crate) struct ChatTitle(pub(crate) String);

#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LastModified(pub(crate) u64);

#[derive(Debug, Clone)]
pub(crate) enum AttachmentInput {
    ImagePath { name: String, path: PathBuf },
    ImageBytes { name: String, png_bytes: Vec<u8> },
    TextFile { name: String, path: PathBuf },
}

impl AttachmentInput {
    pub(crate) fn name(&self) -> &str {
        match self {
            Self::ImagePath { name, .. }
            | Self::ImageBytes { name, .. }
            | Self::TextFile { name, .. } => name,
        }
    }

    pub(crate) fn is_image(&self) -> bool {
        matches!(self, Self::ImagePath { .. } | Self::ImageBytes { .. })
    }
}

#[derive(Event, Debug, Clone)]
pub(crate) struct StartTurnEvent {
    pub(crate) chat_id: Uuid,
    pub(crate) prompt: String,
    pub(crate) attachments: Vec<AttachmentInput>,
}

#[derive(Event, Clone)]
pub(crate) enum SessionActionEvent {
    NewChat,
    LoadChat(Uuid),
    RenameChat(Uuid, String),
    DeleteChat(Uuid),
    StopGeneration,
}

#[derive(Event, Clone)]
pub(crate) enum WorkerOutputEvent {
    StageChanged { chat_id: Uuid, stage: RelayState },
    ThoughtChunk { chat_id: Uuid, chunk: String },
    ThoughtFinished { chat_id: Uuid },
    ResearchStepStarted { chat_id: Uuid, label: String },
    ResearchStepCompleted { chat_id: Uuid, label: String },
    InjectedContext { chat_id: Uuid, context: String },
    TokenChunk { chat_id: Uuid, chunk: String },
    TurnFinished { chat_id: Uuid },
    VramError { chat_id: Uuid, message: String },
}

pub(crate) struct UiHandles {
    pub(crate) turn_writer: ParallelEventWriter<StartTurnEvent>,
    pub(crate) session_writer: ParallelEventWriter<SessionActionEvent>,
    pub(crate) config_reader: ParallelResourceAccessor<AppConfig>,
    pub(crate) chat_reader: ParallelResourceAccessor<ActiveChat>,
    pub(crate) sessions_reader: ParallelResourceAccessor<SessionListCache>,
    pub(crate) control_reader: ParallelResourceAccessor<ActiveTurnControl>,
    pub(crate) state_reader: ParallelResourceAccessor<State<RelayState>>,
}

pub(crate) struct WorkerHandles {
    pub(crate) output_writer: ParallelEventWriter<WorkerOutputEvent>,
    pub(crate) config_reader: ParallelResourceAccessor<AppConfig>,
    pub(crate) pinned_reader: ParallelResourceAccessor<PinnedModelFiles>,
    pub(crate) chat_reader: ParallelResourceAccessor<ActiveChat>,
    pub(crate) control_reader: ParallelResourceAccessor<ActiveTurnControl>,
}
