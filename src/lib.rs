mod config;
mod memory;
mod preflight;
mod protocol;
mod research;
mod sessions;
mod systems;
mod ui;
mod worker;

use avilex::prelude::*;
use config::{AppConfig, PinnedModelFiles};
use llama_cpp_2::llama_backend::LlamaBackend;
use protocol::{
    ActiveChat, ActiveTurnControl, RelayState, SessionActionEvent, SessionListCache,
    StartTurnEvent, UiHandles, WorkerHandles, WorkerOutputEvent, WorkerWakeHandle,
};
use sessions::{load_saved_sessions_system, manage_sessions_system};
use std::time::{Duration, Instant};
use systems::{
    handle_turn_system, notify_worker_system, startup_banner_system, sync_worker_output_system,
};
use ui::spawn_ui_thread;
use worker::spawn_gpu_worker;

pub struct RelayPlugin;

impl Plugin for RelayPlugin {
    fn build(&self, app: &mut App) {
        let (config, pinned) = config::load_and_pin();

        app.insert_resource(config)
            .insert_resource(pinned)
            .init_resource::<ActiveChat>()
            .init_resource::<SessionListCache>()
            .init_resource::<ActiveTurnControl>()
            .init_event::<StartTurnEvent>()
            .init_event::<SessionActionEvent>()
            .init_event::<WorkerOutputEvent>()
            .init_state::<RelayState>()
            .add_systems(
                Startup,
                (startup_banner_system, load_saved_sessions_system).chain(),
            )
            .add_systems(
                Update,
                (
                    manage_sessions_system,
                    handle_turn_system,
                    sync_worker_output_system,
                )
                    .chain(),
            )
            .add_systems(PostUpdate, notify_worker_system)
            .set_runner(relay_runner);
    }
}

fn relay_runner(app: &mut App) {
    app.build();
    app.run_startup();

    llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(false));
    let backend = LlamaBackend::init().expect("Failed to initialize LlamaBackend");

    {
        let world = app.world();
        let config = world.resource::<AppConfig>();
        let pinned = world.resource::<PinnedModelFiles>();
        preflight::run_startup_preflight(&backend, &config, &pinned);
    }

    let (ui_handles, worker_handles) = extract_handles(app);
    let worker_thread = spawn_gpu_worker(backend, worker_handles);
    app.insert_resource(WorkerWakeHandle(worker_thread.thread().clone()));
    let ui_thread = spawn_ui_thread(ui_handles);

    let tick_rate = Duration::from_millis(16);
    while !ui_thread.is_finished() {
        let start = Instant::now();
        app.update();
        if let Some(remaining) = tick_rate.checked_sub(start.elapsed()) {
            std::thread::sleep(remaining);
        }
    }
}

fn extract_handles(app: &App) -> (UiHandles, WorkerHandles) {
    let world = app.world();

    let ui_handles = UiHandles {
        turn_writer: world.par_event_writer::<StartTurnEvent>(),
        session_writer: world.par_event_writer::<SessionActionEvent>(),
        config_reader: world.par_resource_accessor::<AppConfig>(),
        chat_reader: world.par_resource_accessor::<ActiveChat>(),
        sessions_reader: world.par_resource_accessor::<SessionListCache>(),
        control_reader: world.par_resource_accessor::<ActiveTurnControl>(),
        state_reader: world.par_resource_accessor::<State<RelayState>>(),
    };

    let worker_handles = WorkerHandles {
        output_writer: world.par_event_writer::<WorkerOutputEvent>(),
        config_reader: world.par_resource_accessor::<AppConfig>(),
        pinned_reader: world.par_resource_accessor::<PinnedModelFiles>(),
        chat_reader: world.par_resource_accessor::<ActiveChat>(),
        control_reader: world.par_resource_accessor::<ActiveTurnControl>(),
    };

    (ui_handles, worker_handles)
}
