pub mod config;
pub mod convert;
pub mod db;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use e3d_io::db_element::DbElement;
use e3d_model::generation_options::{BackendFallback, GenerationOptions, ModelingBackend};
use e3d_model::pipeline::{
    EmitEvent, GenerateSink, GeneratedSurface, GenerationHooks, GenerationStopped, Stop,
    generate_subtree_with_sink,
};
use e3d_model::{CatalogueMeshCache, GeneratedElement, with_options};
use solidcraft_ui_egui::e3d_bridge::{
    E3dBackendKind, E3dBrowserBridge, E3dConfigSnapshot, E3dLoadEvent, E3dLoadProgress,
    E3dLoadResult, E3dReadReply, E3dRefNo, E3dSourceStatus,
};

use config::E3dAppConfig;
use db::{E3dSession, from_e3d_refno, to_e3d_refno};

const PROGRESS_THROTTLE: Duration = Duration::from_millis(80);
const MAX_REPORTED_ERRORS: usize = 8;

enum ReadCmd {
    Connect {
        config: E3dAppConfig,
        save: bool,
        emit_applied: bool,
    },
    Roots,
    Children(E3dRefNo),
    Attributes(E3dRefNo),
    Search {
        query: String,
        limit: usize,
    },
    Locate(E3dRefNo),
    Shutdown,
}

enum LoadCmd {
    Load {
        refno: E3dRefNo,
        backend: E3dBackendKind,
        cancel: Arc<AtomicBool>,
    },
    Shutdown,
}

struct SessionSlot {
    id: u64,
    session: Arc<E3dSession>,
}

struct BridgeShared {
    settings_dir: Option<PathBuf>,
    egui_ctx: Option<egui::Context>,
    config: RwLock<E3dAppConfig>,
    status: RwLock<E3dSourceStatus>,
    session: RwLock<Option<SessionSlot>>,
    next_session_id: AtomicU64,
    origin_offset_mm: Mutex<Option<[f64; 3]>>,
}

impl BridgeShared {
    fn request_repaint(&self) {
        if let Some(ctx) = self.egui_ctx.as_ref() {
            ctx.request_repaint();
        }
    }

    fn current_config(&self) -> E3dAppConfig {
        self.config
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|p| p.into_inner().clone())
    }

    fn current_status(&self) -> E3dSourceStatus {
        self.status
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|p| p.into_inner().clone())
    }

    fn set_status(&self, status: E3dSourceStatus) {
        let mut guard = self.status.write().unwrap_or_else(|p| p.into_inner());
        *guard = status;
    }

    fn set_config(&self, config: E3dAppConfig) {
        let mut guard = self.config.write().unwrap_or_else(|p| p.into_inner());
        *guard = config;
    }

    fn set_session(&self, session: Option<Arc<E3dSession>>) {
        let mut guard = self.session.write().unwrap_or_else(|p| p.into_inner());
        *guard = session.map(|session| SessionSlot {
            id: self.next_session_id.fetch_add(1, Ordering::Relaxed) + 1,
            session,
        });
    }

    fn get_session(&self) -> Option<(u64, Arc<E3dSession>)> {
        let guard = self.session.read().unwrap_or_else(|p| p.into_inner());
        guard.as_ref().map(|slot| (slot.id, Arc::clone(&slot.session)))
    }

    fn reset_origin_offset(&self) {
        let mut guard = self
            .origin_offset_mm
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *guard = None;
    }
}

/// Native read-only E3D bridge backed by dedicated Read and Build background workers.
pub struct NativeE3dBridge {
    shared: Arc<BridgeShared>,
    read_tx: mpsc::Sender<ReadCmd>,
    read_rx: mpsc::Receiver<E3dReadReply>,
    load_tx: mpsc::Sender<LoadCmd>,
    load_rx: mpsc::Receiver<E3dLoadEvent>,
    active_cancel: Option<Arc<AtomicBool>>,
    read_worker: Option<JoinHandle<()>>,
    load_worker: Option<JoinHandle<()>>,
}

impl NativeE3dBridge {
    pub fn new(settings_dir: Option<PathBuf>, egui_ctx: Option<egui::Context>) -> Self {
        let initial_config = config::load_or_detect(settings_dir.as_deref());
        Self::new_with_config(settings_dir, initial_config, egui_ctx)
    }

    pub fn new_with_config(
        settings_dir: Option<PathBuf>,
        initial_config: E3dAppConfig,
        egui_ctx: Option<egui::Context>,
    ) -> Self {
        let has_paths =
            !initial_config.db_path.trim().is_empty() && !initial_config.schema_path.trim().is_empty();
        let initial_status = E3dSourceStatus {
            connected: false,
            db_path: initial_config.db_path.clone(),
            schema_path: initial_config.schema_path.clone(),
            mdb: initial_config.mdb.clone(),
            summary: if has_paths {
                "Connecting...".to_owned()
            } else {
                "Not configured".to_owned()
            },
            last_error: None,
        };

        let shared = Arc::new(BridgeShared {
            settings_dir,
            egui_ctx,
            config: RwLock::new(initial_config.clone()),
            status: RwLock::new(initial_status),
            session: RwLock::new(None),
            next_session_id: AtomicU64::new(0),
            origin_offset_mm: Mutex::new(None),
        });

        let (read_cmd_tx, read_cmd_rx) = mpsc::channel::<ReadCmd>();
        let (read_rep_tx, read_rep_rx) = mpsc::channel::<E3dReadReply>();
        let (load_cmd_tx, load_cmd_rx) = mpsc::channel::<LoadCmd>();
        let (load_evt_tx, load_evt_rx) = mpsc::channel::<E3dLoadEvent>();

        let read_shared = Arc::clone(&shared);
        let read_worker = match std::thread::Builder::new()
            .name("e3d-read-worker".to_owned())
            .spawn(move || run_read_worker(read_shared, read_cmd_rx, read_rep_tx))
        {
            Ok(handle) => Some(handle),
            Err(err) => {
                let mut status = shared.current_status();
                status.last_error = Some(format!("failed to start E3D read worker: {err}"));
                shared.set_status(status);
                None
            }
        };

        let load_shared = Arc::clone(&shared);
        let load_worker = match std::thread::Builder::new()
            .name("e3d-build-worker".to_owned())
            .spawn(move || run_build_worker(load_shared, load_cmd_rx, load_evt_tx))
        {
            Ok(handle) => Some(handle),
            Err(err) => {
                let mut status = shared.current_status();
                if status.last_error.is_none() {
                    status.last_error = Some(format!("failed to start E3D build worker: {err}"));
                }
                shared.set_status(status);
                None
            }
        };

        if has_paths {
            let _ = read_cmd_tx.send(ReadCmd::Connect {
                config: initial_config,
                save: false,
                emit_applied: false,
            });
        }

        Self {
            shared,
            read_tx: read_cmd_tx,
            read_rx: read_rep_rx,
            load_tx: load_cmd_tx,
            load_rx: load_evt_rx,
            active_cancel: None,
            read_worker,
            load_worker,
        }
    }

    fn cancel_active_load(&mut self) {
        if let Some(flag) = self.active_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
    }
}

impl Drop for NativeE3dBridge {
    fn drop(&mut self) {
        self.cancel_active_load();
        let _ = self.read_tx.send(ReadCmd::Shutdown);
        let _ = self.load_tx.send(LoadCmd::Shutdown);
        if let Some(handle) = self.read_worker.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.load_worker.take() {
            let _ = handle.join();
        }
    }
}

impl E3dBrowserBridge for NativeE3dBridge {
    fn status(&self) -> E3dSourceStatus {
        self.shared.current_status()
    }

    fn config(&self) -> E3dConfigSnapshot {
        self.shared.current_config().to_snapshot()
    }

    fn apply_config(&mut self, config: E3dConfigSnapshot) {
        self.cancel_active_load();
        self.shared.reset_origin_offset();

        let cfg = E3dAppConfig::from_snapshot(&config);
        self.shared.set_config(cfg.clone());
        self.shared.set_status(E3dSourceStatus {
            connected: false,
            db_path: cfg.db_path.clone(),
            schema_path: cfg.schema_path.clone(),
            mdb: cfg.mdb.clone(),
            summary: "Connecting...".to_owned(),
            last_error: None,
        });

        let _ = self.read_tx.send(ReadCmd::Connect {
            config: cfg,
            save: true,
            emit_applied: true,
        });
    }

    fn request_roots(&mut self) {
        let _ = self.read_tx.send(ReadCmd::Roots);
    }

    fn request_children(&mut self, parent: E3dRefNo) {
        let _ = self.read_tx.send(ReadCmd::Children(parent));
    }

    fn request_attributes(&mut self, refno: E3dRefNo) {
        let _ = self.read_tx.send(ReadCmd::Attributes(refno));
    }

    fn request_search(&mut self, query: String, limit: usize) {
        let _ = self.read_tx.send(ReadCmd::Search { query, limit });
    }

    fn request_locate(&mut self, refno: E3dRefNo) {
        let _ = self.read_tx.send(ReadCmd::Locate(refno));
    }

    fn request_load(&mut self, refno: E3dRefNo, backend: E3dBackendKind) {
        self.cancel_active_load();
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_cancel = Some(Arc::clone(&cancel));
        let _ = self.load_tx.send(LoadCmd::Load {
            refno,
            backend,
            cancel,
        });
    }

    fn cancel_load(&mut self) {
        self.cancel_active_load();
    }

    fn poll_read(&mut self) -> Option<E3dReadReply> {
        self.read_rx.try_recv().ok()
    }

    fn poll_load(&mut self) -> Option<E3dLoadEvent> {
        self.load_rx.try_recv().ok()
    }

    fn on_scene_cleared(&mut self) {
        self.shared.reset_origin_offset();
    }
}

fn run_read_worker(
    shared: Arc<BridgeShared>,
    rx: mpsc::Receiver<ReadCmd>,
    tx: mpsc::Sender<E3dReadReply>,
) {
    let mut current_session: Option<Arc<E3dSession>> = None;

    while let Ok(cmd) = rx.recv() {
        let send_reply = |reply: E3dReadReply| {
            let _ = tx.send(reply);
            shared.request_repaint();
        };

        match cmd {
            ReadCmd::Shutdown => break,
            ReadCmd::Connect {
                config,
                save,
                emit_applied,
            } => {
                let mut save_error = None;
                if save && let Err(err) = config::save_to_settings_dir(shared.settings_dir.as_deref(), &config) {
                    save_error = Some(err);
                }

                let (status, error) = match E3dSession::open(&config) {
                    Ok(session) => {
                        let resolved_mdb = if session.resolved_mdb.is_empty() {
                            config.mdb.clone()
                        } else {
                            session.resolved_mdb.clone()
                        };
                        let status = E3dSourceStatus {
                            connected: true,
                            db_path: config.db_path.clone(),
                            schema_path: config.schema_path.clone(),
                            mdb: resolved_mdb,
                            summary: session.summary.clone(),
                            last_error: save_error.clone(),
                        };
                        let session = Arc::new(session);
                        current_session = Some(Arc::clone(&session));
                        shared.set_session(Some(session));
                        (status, save_error)
                    }
                    Err(err) => {
                        current_session = None;
                        shared.set_session(None);
                        let combined_err = match save_error {
                            Some(save_err) => format!("{err}; {save_err}"),
                            None => err,
                        };
                        let status = E3dSourceStatus {
                            connected: false,
                            db_path: config.db_path.clone(),
                            schema_path: config.schema_path.clone(),
                            mdb: config.mdb.clone(),
                            summary: "Disconnected".to_owned(),
                            last_error: Some(combined_err.clone()),
                        };
                        (status, Some(combined_err))
                    }
                };

                shared.set_status(status.clone());
                if emit_applied {
                    send_reply(E3dReadReply::ConfigApplied { status, error });
                } else {
                    send_reply(E3dReadReply::Status(status));
                }
            }
            ReadCmd::Roots => {
                let res = match current_session.as_ref() {
                    Some(session) => session.list_roots(),
                    None => Err("E3D source is not connected".to_owned()),
                };
                send_reply(E3dReadReply::Roots(res));
            }
            ReadCmd::Children(parent) => {
                let res = match current_session.as_ref() {
                    Some(session) => session.list_children(parent),
                    None => Err("E3D source is not connected".to_owned()),
                };
                send_reply(E3dReadReply::Children {
                    parent,
                    result: res,
                });
            }
            ReadCmd::Attributes(refno) => {
                let res = match current_session.as_ref() {
                    Some(session) => session.read_attributes(refno),
                    None => Err("E3D source is not connected".to_owned()),
                };
                send_reply(E3dReadReply::Attributes { refno, result: res });
            }
            ReadCmd::Search { query, limit } => {
                let res = match current_session.as_ref() {
                    Some(session) => session.search_nodes(&query, limit),
                    None => Err("E3D source is not connected".to_owned()),
                };
                send_reply(E3dReadReply::Search { query, result: res });
            }
            ReadCmd::Locate(refno) => {
                let res = match current_session.as_ref() {
                    Some(session) => session.locate_chain(refno),
                    None => Err("E3D source is not connected".to_owned()),
                };
                send_reply(E3dReadReply::Locate { refno, result: res });
            }
        }
    }
}

struct LoadHooks {
    cancel: Arc<AtomicBool>,
}

impl GenerationHooks for LoadHooks {
    fn should_stop(&self, _visited: usize) -> Option<Stop> {
        self.cancel
            .load(Ordering::Relaxed)
            .then_some(Stop::Cancelled)
    }
}

struct StreamingSink<'a> {
    root: E3dRefNo,
    cancel: &'a AtomicBool,
    tx: &'a mpsc::Sender<E3dLoadEvent>,
    shared: &'a BridgeShared,
    elements: Vec<GeneratedElement>,
    surfaces: Vec<GeneratedSurface>,
    completed: usize,
    last_emit: Instant,
}

impl<'a> StreamingSink<'a> {
    fn new(
        root: E3dRefNo,
        cancel: &'a AtomicBool,
        tx: &'a mpsc::Sender<E3dLoadEvent>,
        shared: &'a BridgeShared,
    ) -> Self {
        Self {
            root,
            cancel,
            tx,
            shared,
            elements: Vec::new(),
            surfaces: Vec::new(),
            completed: 0,
            last_emit: Instant::now(),
        }
    }

    fn maybe_emit_progress(&mut self, current_refno: E3dRefNo, current_label: String) {
        if self.last_emit.elapsed() < PROGRESS_THROTTLE {
            return;
        }
        self.last_emit = Instant::now();
        let _ = self.tx.send(E3dLoadEvent::Progress(E3dLoadProgress {
            root: Some(self.root),
            completed: self.completed,
            total: 0,
            current_refno: Some(current_refno),
            current_label,
            finished: false,
            cancelled: false,
        }));
        self.shared.request_repaint();
    }
}

impl GenerateSink for StreamingSink<'_> {
    fn event(&mut self, event: EmitEvent) {
        match event {
            EmitEvent::Element(generated) => {
                self.completed += 1;
                let refno = to_e3d_refno(generated.refno);
                let label = generated
                    .name
                    .as_deref()
                    .map(str::trim)
                    .filter(|n| !n.is_empty())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| format!("{} {}", generated.noun, refno.format_slash()));
                self.elements.push(generated);
                self.maybe_emit_progress(refno, label);
            }
            EmitEvent::Bodyless(record) => {
                if let Some(surface) = GeneratedSurface::from_bodyless(&record) {
                    self.completed += 1;
                    let refno = to_e3d_refno(surface.refno);
                    let label = surface
                        .name
                        .clone()
                        .unwrap_or_else(|| format!("{} {}", surface.noun, refno.format_slash()));
                    self.surfaces.push(surface);
                    self.maybe_emit_progress(refno, label);
                }
            }
            EmitEvent::Mark(_)
            | EmitEvent::TubeBatchDone { .. }
            | EmitEvent::EnterZone { .. }
            | EmitEvent::LeaveZone { .. } => {}
        }
    }

    fn aborted(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

fn run_build_worker(
    shared: Arc<BridgeShared>,
    rx: mpsc::Receiver<LoadCmd>,
    tx: mpsc::Sender<E3dLoadEvent>,
) {
    let mut cache = CatalogueMeshCache::default();
    let mut cached_session_id = 0u64;

    while let Ok(cmd) = rx.recv() {
        let send_event = |event: E3dLoadEvent| {
            let _ = tx.send(event);
            shared.request_repaint();
        };

        match cmd {
            LoadCmd::Shutdown => break,
            LoadCmd::Load {
                refno,
                backend,
                cancel,
            } => {
                if cancel.load(Ordering::Relaxed) {
                    send_event(E3dLoadEvent::Progress(E3dLoadProgress {
                        root: Some(refno),
                        completed: 0,
                        total: 0,
                        current_refno: Some(refno),
                        current_label: String::new(),
                        finished: true,
                        cancelled: true,
                    }));
                    continue;
                }

                let Some((session_id, session)) = shared.get_session() else {
                    send_event(E3dLoadEvent::Failed {
                        root: refno,
                        error: "E3D source is not connected".to_owned(),
                    });
                    continue;
                };

                if session_id != cached_session_id {
                    cache = CatalogueMeshCache::default();
                    cached_session_id = session_id;
                }

                let raw_refno = from_e3d_refno(refno);
                let root_el: DbElement = session.set.element(raw_refno);
                match root_el.exists() {
                    Ok(true) => {}
                    Ok(false) => {
                        send_event(E3dLoadEvent::Failed {
                            root: refno,
                            error: format!("element {refno} does not exist"),
                        });
                        continue;
                    }
                    Err(err) => {
                        send_event(E3dLoadEvent::Failed {
                            root: refno,
                            error: format!("read {refno}: {err}"),
                        });
                        continue;
                    }
                }

                let modeling_backend = match backend {
                    E3dBackendKind::ManifoldMesh => ModelingBackend::Manifold,
                    E3dBackendKind::SolidcoreBrep => ModelingBackend::Solidcore,
                };
                let gen_opts = GenerationOptions::defaults()
                    .with_backend(modeling_backend)
                    .with_backend_fallback(BackendFallback::FallbackToManifold);

                let hooks = LoadHooks {
                    cancel: Arc::clone(&cancel),
                };
                let mut sink = StreamingSink::new(refno, &cancel, &tx, &shared);

                let run_res = with_options(gen_opts, || {
                    generate_subtree_with_sink(root_el, &mut cache, &hooks, &mut sink)
                });

                match run_res {
                    Err(GenerationStopped::Hook {
                        stop: Stop::Cancelled,
                        ..
                    }) => {
                        send_event(E3dLoadEvent::Progress(E3dLoadProgress {
                            root: Some(refno),
                            completed: sink.completed,
                            total: sink.completed,
                            current_refno: Some(refno),
                            current_label: String::new(),
                            finished: true,
                            cancelled: true,
                        }));
                    }
                    Err(GenerationStopped::Hook { stop, visited }) => {
                        send_event(E3dLoadEvent::Failed {
                            root: refno,
                            error: format!(
                                "generation stopped after {visited} elements: {stop:?}"
                            ),
                        });
                    }
                    Err(GenerationStopped::Failed(err)) => {
                        send_event(E3dLoadEvent::Failed {
                            root: refno,
                            error: err.to_string(),
                        });
                    }
                    Ok(outcome) => {
                        if cancel.load(Ordering::Relaxed) {
                            send_event(E3dLoadEvent::Progress(E3dLoadProgress {
                                root: Some(refno),
                                completed: sink.completed,
                                total: sink.completed,
                                current_refno: Some(refno),
                                current_label: String::new(),
                                finished: true,
                                cancelled: true,
                            }));
                            continue;
                        }

                        let mut converted = {
                            let mut offset_guard = shared
                                .origin_offset_mm
                                .lock()
                                .unwrap_or_else(|p| p.into_inner());
                            convert::convert_elements(
                                &sink.elements,
                                &sink.surfaces,
                                backend,
                                &mut offset_guard,
                            )
                        };

                        let mut errors = Vec::new();
                        for inc in outcome.report.failed.iter().take(MAX_REPORTED_ERRORS) {
                            errors.push(format!("{} ({}): {}", inc.refno, inc.noun, inc.detail));
                        }
                        for warn in converted.warnings.drain(..).take(MAX_REPORTED_ERRORS) {
                            errors.push(warn);
                        }

                        send_event(E3dLoadEvent::Completed(E3dLoadResult {
                            root: refno,
                            backend,
                            geometries: converted.geometries,
                            errors,
                        }));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use solidcraft_ui_egui::e3d_bridge::E3dGeomPayload;

    const SAMPLE_DB_DIR: &str = "/Users/dongpengcheng/mnt/e3d31/AvevaPlantSample/aps000";
    const SAMPLE_SCHEMA_DIR: &str = "/Users/dongpengcheng/work/plant-code/e3d-io/schema/e3d31";

    fn sample_paths_available() -> bool {
        Path::new(SAMPLE_DB_DIR).is_dir()
            && Path::new(SAMPLE_SCHEMA_DIR).join("manifest.json").is_file()
    }

    #[test]
    fn real_readonly_aps_database_browse_and_dual_backend_load() {
        if !sample_paths_available() {
            return;
        }

        let cfg = E3dAppConfig {
            db_path: SAMPLE_DB_DIR.to_owned(),
            schema_path: SAMPLE_SCHEMA_DIR.to_owned(),
            mdb: "/ALL".to_owned(),
        };
        let session = E3dSession::open(&cfg).expect("open aps000 read-only");
        let roots = session.list_roots().expect("list roots");
        assert!(!roots.is_empty(), "expected non-empty SITE roots");

        // Expand children from the first root with children and inspect attributes.
        let root_with_children = roots
            .iter()
            .find(|r| r.has_children)
            .cloned()
            .unwrap_or_else(|| roots[0].clone());
        let children = session
            .list_children(root_with_children.refno)
            .expect("list children");
        assert!(!children.is_empty(), "expected children under root");

        let detail = session
            .read_attributes(children[0].refno)
            .expect("read attributes");
        assert!(!detail.attributes.is_empty());

        let chain = session
            .locate_chain(children[0].refno)
            .expect("locate chain");
        assert!(chain.len() >= 2);
        assert_eq!(chain.last().map(|n| n.refno), Some(children[0].refno));

        let hits = session
            .search_nodes(&children[0].refno_text, 10)
            .expect("search by refno");
        assert!(hits.iter().any(|h| h.refno == children[0].refno));

        // Find a small geometric element across the bound design databases that produces
        // non-empty geometry under both Manifold and Solidcore backends.
        let (target_ref, mesh_outcome, brep_outcome) =
            find_dual_backend_candidate(&session, &mut CatalogueMeshCache::default())
                .expect("find dual-backend geometry element in aps000");

        // Also verify locate_chain on the chosen geometric element.
        let geom_chain = session
            .locate_chain(to_e3d_refno(target_ref))
            .expect("locate geometric element chain");
        assert!(!geom_chain.is_empty());

        let mut offset_mesh = None;
        let converted_mesh = convert::convert_elements(
            &mesh_outcome.elements,
            &mesh_outcome.surfaces,
            E3dBackendKind::ManifoldMesh,
            &mut offset_mesh,
        );
        assert!(!converted_mesh.geometries.is_empty());
        assert!(matches!(
            converted_mesh.geometries[0].payload,
            E3dGeomPayload::Mesh(_)
        ));

        let mut offset_brep = None;
        let converted_brep = convert::convert_elements(
            &brep_outcome.elements,
            &brep_outcome.surfaces,
            E3dBackendKind::SolidcoreBrep,
            &mut offset_brep,
        );
        assert!(!converted_brep.geometries.is_empty());
        assert!(
            converted_brep
                .geometries
                .iter()
                .any(|g| matches!(g.payload, E3dGeomPayload::Brep(_))),
            "expected at least one Solidcore B-rep payload"
        );
    }

    fn find_dual_backend_candidate(
        session: &E3dSession,
        cache: &mut CatalogueMeshCache,
    ) -> Option<(
        e3d_io::refno::RefNo,
        e3d_model::pipeline::GenerationOutcome,
        e3d_model::pipeline::GenerationOutcome,
    )> {
        let target_nouns = ["BOX", "CYLI", "CONE", "SNOU", "DISH", "PYRA", "PANE", "SCTN"];
        let wanted_hashes: Vec<u32> = target_nouns
            .iter()
            .map(|n| e3d_attlib::db1_hash(n))
            .collect();

        for (dbno, path) in &session.design_dbs {
            let engine = match session.set.pinned_sesno(*dbno) {
                Some(sesno) => e3d_io::ReadOnlyEngine::open_at(path, sesno),
                None => e3d_io::ReadOnlyEngine::open(path),
            };
            let mut engine = match engine {
                Ok(e) => e,
                Err(_) => continue,
            };
            let Ok(scan) = engine.scan_elements(e3d_io::ScanTier::Header) else {
                continue;
            };
            let mut tried = 0usize;
            for item in scan {
                let Ok(scanned) = item else {
                    continue;
                };
                if !wanted_hashes.contains(&scanned.noun_hash) {
                    continue;
                }
                tried += 1;
                if tried > 8 {
                    break;
                }
                let el = session.set.element(scanned.refno);
                let Ok(mesh_outcome) = with_options(
                    GenerationOptions::defaults().with_backend(ModelingBackend::Manifold),
                    || e3d_model::pipeline::generate_subtree_with_cache(el.clone(), cache),
                ) else {
                    continue;
                };
                if mesh_outcome.elements.is_empty() {
                    continue;
                }
                let Ok(brep_outcome) = with_options(
                    GenerationOptions::defaults()
                        .with_backend(ModelingBackend::Solidcore)
                        .with_backend_fallback(BackendFallback::FallbackToManifold),
                    || e3d_model::pipeline::generate_subtree_with_cache(el, cache),
                ) else {
                    continue;
                };
                if brep_outcome
                    .elements
                    .iter()
                    .any(|e| e.brep.as_ref().is_some_and(|b| !b.world_bodies.is_empty()))
                {
                    return Some((scanned.refno, mesh_outcome, brep_outcome));
                }
            }
        }
        None
    }

    #[test]
    fn bridge_workers_handle_disconnected_requests_cancel_and_reset() {
        use std::time::{Duration, Instant};

        let mut bridge = NativeE3dBridge::new_with_config(None, E3dAppConfig::default(), None);
        assert!(!bridge.status().connected);

        let dummy_ref = E3dRefNo::from_parts(100, 1);
        bridge.request_roots();
        bridge.request_children(dummy_ref);
        bridge.request_attributes(dummy_ref);
        bridge.request_search("PIPE".to_owned(), 10);
        bridge.request_locate(dummy_ref);

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut replies = Vec::new();
        while replies.len() < 5 && Instant::now() < deadline {
            if let Some(reply) = bridge.poll_read() {
                replies.push(reply);
            } else {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        assert_eq!(replies.len(), 5);
        assert!(matches!(replies[0], E3dReadReply::Roots(Err(_))));
        assert!(matches!(replies[1], E3dReadReply::Children { .. }));
        assert!(matches!(replies[2], E3dReadReply::Attributes { .. }));
        assert!(matches!(replies[3], E3dReadReply::Search { .. }));
        assert!(matches!(replies[4], E3dReadReply::Locate { .. }));

        {
            let mut offset = bridge.shared.origin_offset_mm.lock().unwrap();
            *offset = Some([1.0, 2.0, 3.0]);
        }
        bridge.on_scene_cleared();
        assert_eq!(*bridge.shared.origin_offset_mm.lock().unwrap(), None);

        bridge.request_load(dummy_ref, E3dBackendKind::ManifoldMesh);
        bridge.cancel_load();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut got_load_event = false;
        while Instant::now() < deadline {
            if let Some(evt) = bridge.poll_load() {
                match evt {
                    E3dLoadEvent::Progress(p) if p.cancelled && p.finished => {
                        got_load_event = true;
                        break;
                    }
                    E3dLoadEvent::Failed { .. } => {
                        got_load_event = true;
                        break;
                    }
                    _ => {}
                }
            } else {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        assert!(got_load_event);

        bridge.apply_config(E3dConfigSnapshot {
            db_path: "/nonexistent/e3d/db".to_owned(),
            schema_path: "/nonexistent/e3d/schema".to_owned(),
            mdb: "/ALL".to_owned(),
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut got_applied = false;
        while Instant::now() < deadline {
            if let Some(E3dReadReply::ConfigApplied { status, error }) = bridge.poll_read() {
                assert!(!status.connected);
                assert!(error.is_some());
                got_applied = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(got_applied);
    }
}
