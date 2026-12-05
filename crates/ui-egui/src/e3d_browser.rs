//! On-demand E3D model tree browser panel, tree cache, and scene registry.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use egui::{Pos2, Rect, Sense, pos2, vec2};
use serde_json::json;
use solidcraft_engine::Sel;
use solidcraft_engine::doc::{Document, FeatureKind, ModelState, SharedRecords};
use solidcraft_engine::geom::Aabb3;
use solidcraft_theme::Tokens;

use crate::SolveApp;
use crate::e3d_bridge::{
    E3dBackendKind, E3dBrowserBridge, E3dConfigSnapshot, E3dGeomPayload, E3dLoadEvent, E3dLoadProgress, E3dLoadResult, E3dNodeDetail,
    E3dNodeDto, E3dNodeGeometry, E3dReadReply, E3dRefNo, E3dSourceStatus,
};
use crate::ui_kit::{self, BackingTooltipExt as _};

const MAX_SEARCH_RESULTS: usize = 200;
const INSPECTOR_HEIGHT: f32 = 150.0;
const MIN_TREE_HEIGHT: f32 = 120.0;

/// Derived four-state visibility of an E3D node in the SolidCraft scene.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum E3dEyeState {
    /// Neither this node nor any cached descendant has geometry loaded in the scene.
    Unloaded,
    /// All loaded geometry in this subtree is visible (and no cached child is unloaded).
    Shown,
    /// All loaded geometry in this subtree is hidden.
    Hidden,
    /// Mix of visible and hidden items, or only part of the cached subtree is loaded.
    Partial,
}

/// Flattened row entry produced by DFS traversal of [`E3dTreeModel`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VisibleRow {
    pub refno: E3dRefNo,
    pub depth: usize,
}

/// On-demand hierarchy cache and DFS flattener for the E3D model tree.
#[derive(Default)]
pub struct E3dTreeModel {
    pub roots: Vec<E3dRefNo>,
    pub nodes: HashMap<E3dRefNo, E3dNodeDto>,
    pub children: HashMap<E3dRefNo, Vec<E3dRefNo>>,
    pub loading: HashSet<E3dRefNo>,
    pub failed: HashMap<E3dRefNo, String>,
    pub expanded: HashSet<E3dRefNo>,
    pub roots_loading: bool,
    pub roots_error: Option<String>,
    visible_cache: Vec<VisibleRow>,
    dirty: bool,
}

impl E3dTreeModel {
    /// Clears all cached nodes, children, expansion states, loading flags, and errors.
    pub fn clear(&mut self) {
        self.roots.clear();
        self.nodes.clear();
        self.children.clear();
        self.loading.clear();
        self.failed.clear();
        self.expanded.clear();
        self.roots_loading = false;
        self.roots_error = None;
        self.visible_cache.clear();
        self.dirty = false;
    }

    pub fn begin_roots(&mut self) {
        self.roots_loading = true;
        self.roots_error = None;
    }

    pub fn set_roots(&mut self, list: Vec<E3dNodeDto>) {
        self.roots_loading = false;
        self.roots_error = None;
        self.roots.clear();
        for dto in list {
            let r = dto.refno;
            self.nodes.insert(r, dto);
            if !self.roots.contains(&r) {
                self.roots.push(r);
            }
        }
        self.dirty = true;
    }

    pub fn set_roots_failed(&mut self, error: String) {
        self.roots_loading = false;
        self.roots_error = Some(error);
    }

    pub fn begin_children(&mut self, parent: E3dRefNo) {
        self.loading.insert(parent);
        self.failed.remove(&parent);
    }

    pub fn set_children(&mut self, parent: E3dRefNo, list: Vec<E3dNodeDto>) {
        self.loading.remove(&parent);
        self.failed.remove(&parent);
        let mut child_ids = Vec::with_capacity(list.len());
        for dto in list {
            let r = dto.refno;
            self.nodes.insert(r, dto);
            if r != parent && !child_ids.contains(&r) {
                child_ids.push(r);
            }
        }
        if let Some(parent_node) = self.nodes.get_mut(&parent) {
            parent_node.has_children = !child_ids.is_empty();
        }
        self.children.insert(parent, child_ids);
        self.dirty = true;
    }

    pub fn set_children_failed(&mut self, parent: E3dRefNo, error: String) {
        self.loading.remove(&parent);
        self.failed.insert(parent, error);
    }

    pub fn is_expanded(&self, refno: E3dRefNo) -> bool {
        self.expanded.contains(&refno)
    }

    pub fn has_loaded_children(&self, refno: E3dRefNo) -> bool {
        self.children.contains_key(&refno)
    }

    pub fn expand(&mut self, refno: E3dRefNo) {
        if self.expanded.insert(refno) {
            self.dirty = true;
        }
    }

    pub fn collapse(&mut self, refno: E3dRefNo) {
        if self.expanded.remove(&refno) {
            self.dirty = true;
        }
    }

    pub fn toggle_expanded(&mut self, refno: E3dRefNo) -> bool {
        let now_open = if self.expanded.remove(&refno) {
            false
        } else {
            self.expanded.insert(refno);
            true
        };
        self.dirty = true;
        now_open
    }

    /// Inserts a root-to-target node chain (from `request_locate`) and expands all ancestors.
    pub fn apply_locate_chain(&mut self, chain: &[E3dNodeDto]) -> Option<E3dRefNo> {
        let target = chain.last()?.refno;
        for (idx, dto) in chain.iter().enumerate() {
            let refno = dto.refno;
            self.nodes.insert(refno, dto.clone());
            if idx == 0 && dto.owner.is_none() && !self.roots.contains(&refno) {
                self.roots.push(refno);
            }
            if let Some(owner) = dto.owner.or_else(|| idx.checked_sub(1).and_then(|p| chain.get(p).map(|n| n.refno))) {
                let entry = self.children.entry(owner).or_default();
                if !entry.contains(&refno) && refno != owner {
                    entry.push(refno);
                }
            }
            if idx + 1 < chain.len() {
                self.expanded.insert(refno);
            }
        }
        self.dirty = true;
        Some(target)
    }

    /// Returns DFS-flattened visible rows, rebuilding only when tree topology or expansion changed.
    pub fn visible_rows(&mut self) -> &[VisibleRow] {
        if self.dirty {
            self.rebuild_visible();
        }
        &self.visible_cache
    }

    fn rebuild_visible(&mut self) {
        self.visible_cache.clear();
        let mut visited = HashSet::new();
        for root in self.roots.clone() {
            self.push_visible_dfs(root, 0, &mut visited);
        }
        self.dirty = false;
    }

    fn push_visible_dfs(&mut self, refno: E3dRefNo, depth: usize, visited: &mut HashSet<E3dRefNo>) {
        if !visited.insert(refno) || !self.nodes.contains_key(&refno) {
            return;
        }
        self.visible_cache.push(VisibleRow { refno, depth });
        if self.expanded.contains(&refno)
            && let Some(children) = self.children.get(&refno).cloned()
        {
            for child in children {
                self.push_visible_dfs(child, depth + 1, visited);
            }
        }
    }

    /// Derives the four-state visibility icon for `refno` across its loaded subtree.
    pub fn eye_state(
        &self,
        refno: E3dRefNo,
        scene: &E3dSceneRegistry,
        feature_hidden: impl Fn(u64) -> bool,
    ) -> E3dEyeState {
        self.eye_state_with_bodies(refno, scene, |_| false, feature_hidden)
    }

    /// Derives the four-state visibility icon for `refno`, checking per-body visibility when available.
    pub fn eye_state_with_bodies(
        &self,
        refno: E3dRefNo,
        scene: &E3dSceneRegistry,
        body_hidden: impl Fn(&str) -> bool,
        feature_hidden: impl Fn(u64) -> bool,
    ) -> E3dEyeState {
        let mut stack = vec![refno];
        let mut visited = HashSet::new();
        let mut any_loaded = false;
        let mut any_shown = false;
        let mut any_hidden = false;
        let mut any_unloaded_child = false;

        while let Some(curr) = stack.pop() {
            if !visited.insert(curr) {
                continue;
            }
            if scene.is_loaded(curr) {
                any_loaded = true;
                let features = scene.feature_ids(curr);
                let bodies = scene.body_names(curr);
                let all_feats_hidden = !features.is_empty() && features.iter().all(|&fid| feature_hidden(fid));
                let any_feat_hidden = features.iter().any(|&fid| feature_hidden(fid));

                if scene.is_node_hidden(curr) || all_feats_hidden {
                    any_hidden = true;
                } else if any_feat_hidden {
                    any_hidden = true;
                    any_shown = true;
                } else if !bodies.is_empty() {
                    for body in bodies {
                        if body_hidden(body) {
                            any_hidden = true;
                        } else {
                            any_shown = true;
                        }
                    }
                } else {
                    any_shown = true;
                }
            } else if curr != refno {
                any_unloaded_child = true;
            }

            if let Some(children) = self.children.get(&curr) {
                for &child in children {
                    stack.push(child);
                }
            } else if self.nodes.get(&curr).is_some_and(|n| n.has_children) && !scene.is_loaded(curr) {
                any_unloaded_child = true;
            }
        }

        if !any_loaded {
            E3dEyeState::Unloaded
        } else if any_shown && !any_hidden && !any_unloaded_child {
            E3dEyeState::Shown
        } else if any_hidden && !any_shown {
            E3dEyeState::Hidden
        } else {
            E3dEyeState::Partial
        }
    }

    /// Collects `refno` and all currently cached descendants (cycle-safe).
    pub fn cached_subtree(&self, refno: E3dRefNo) -> Vec<E3dRefNo> {
        let mut out = Vec::new();
        let mut stack = vec![refno];
        let mut visited = HashSet::new();
        while let Some(curr) = stack.pop() {
            if !visited.insert(curr) {
                continue;
            }
            out.push(curr);
            if let Some(children) = self.children.get(&curr) {
                for &child in children.iter().rev() {
                    stack.push(child);
                }
            }
        }
        out
    }
}

/// Tracks which E3D nodes have been loaded into the SolidCraft scene.
#[derive(Default, Clone, Debug)]
pub struct E3dSceneRegistry {
    pub loaded_nodes: HashMap<E3dRefNo, E3dBackendKind>,
    pub node_features: HashMap<E3dRefNo, Vec<u64>>,
    pub feature_to_refno: HashMap<u64, E3dRefNo>,
    pub node_bodies: HashMap<E3dRefNo, Vec<String>>,
    pub body_to_refno: HashMap<String, E3dRefNo>,
    pub hidden_nodes: HashSet<E3dRefNo>,
}

impl E3dSceneRegistry {
    pub fn clear(&mut self) {
        self.loaded_nodes.clear();
        self.node_features.clear();
        self.feature_to_refno.clear();
        self.node_bodies.clear();
        self.body_to_refno.clear();
        self.hidden_nodes.clear();
    }

    pub fn is_loaded(&self, refno: E3dRefNo) -> bool {
        self.loaded_nodes.contains_key(&refno)
    }

    pub fn feature_ids(&self, refno: E3dRefNo) -> &[u64] {
        self.node_features.get(&refno).map_or(&[], Vec::as_slice)
    }

    pub fn body_names(&self, refno: E3dRefNo) -> &[String] {
        self.node_bodies.get(&refno).map_or(&[], Vec::as_slice)
    }

    pub fn refno_for_body(&self, body: &str) -> Option<E3dRefNo> {
        self.body_to_refno.get(body).copied()
    }

    pub fn refno_for_feature(&self, fid: u64) -> Option<E3dRefNo> {
        self.feature_to_refno.get(&fid).copied()
    }

    pub fn is_node_hidden(&self, refno: E3dRefNo) -> bool {
        self.hidden_nodes.contains(&refno)
    }

    pub fn set_node_hidden(&mut self, refno: E3dRefNo, hidden: bool) {
        if hidden {
            self.hidden_nodes.insert(refno);
        } else {
            self.hidden_nodes.remove(&refno);
        }
    }

    pub fn register_loaded(&mut self, refno: E3dRefNo, backend: E3dBackendKind, features: Vec<u64>, bodies: Vec<String>) {
        self.unload_node(refno);
        self.loaded_nodes.insert(refno, backend);
        for &fid in &features {
            self.feature_to_refno.insert(fid, refno);
        }
        for body in &bodies {
            self.body_to_refno.insert(body.clone(), refno);
        }
        self.node_features.insert(refno, features);
        self.node_bodies.insert(refno, bodies);
    }

    pub fn unload_node(&mut self, refno: E3dRefNo) -> (Vec<u64>, Vec<String>) {
        self.loaded_nodes.remove(&refno);
        self.hidden_nodes.remove(&refno);
        let features = self.node_features.remove(&refno).unwrap_or_default();
        for &fid in &features {
            self.feature_to_refno.remove(&fid);
        }
        let bodies = self.node_bodies.remove(&refno).unwrap_or_default();
        for body in &bodies {
            self.body_to_refno.remove(body);
        }
        (features, bodies)
    }
}

/// Browser panel state stored on [`SolveApp`].
pub struct State {
    pub bridge: Option<Box<dyn E3dBrowserBridge>>,
    pub tree: E3dTreeModel,
    pub scene: E3dSceneRegistry,
    pub selected: Option<E3dRefNo>,
    pub detail: Option<E3dNodeDetail>,
    pub detail_open: bool,
    pub detail_loading: Option<E3dRefNo>,
    pub search_query: String,
    pub search_submitted: String,
    pub search_results: Vec<E3dNodeDto>,
    pub search_loading: bool,
    pub search_error: Option<String>,
    pub backend: E3dBackendKind,
    pub config_draft: E3dConfigSnapshot,
    pub config_open: bool,
    pub status: E3dSourceStatus,
    pub load_progress: Option<E3dLoadProgress>,
    pub last_error: Option<String>,
    pub pending_scroll_to: Option<E3dRefNo>,
    pub pending_focus_refno: Option<E3dRefNo>,
    pending_loads: VecDeque<E3dLoadResult>,
    pending_stale_features: Vec<u64>,
    pending_stale_bodies: Vec<String>,
    pending_scene_cleared: bool,
    last_synced_selection: Vec<Sel>,
    roots_requested: bool,
}

impl Default for State {
    fn default() -> Self {
        Self::new(None)
    }
}

impl State {
    pub fn new(bridge: Option<Box<dyn E3dBrowserBridge>>) -> Self {
        let (status, config_draft) = match bridge.as_ref() {
            Some(b) => (b.status(), b.config()),
            None => (E3dSourceStatus::default(), E3dConfigSnapshot::default()),
        };
        Self {
            bridge,
            tree: E3dTreeModel::default(),
            scene: E3dSceneRegistry::default(),
            selected: None,
            detail: None,
            detail_open: true,
            detail_loading: None,
            search_query: String::new(),
            search_submitted: String::new(),
            search_results: Vec::new(),
            search_loading: false,
            search_error: None,
            backend: E3dBackendKind::default(),
            config_draft,
            config_open: false,
            status,
            load_progress: None,
            last_error: None,
            pending_scroll_to: None,
            pending_focus_refno: None,
            pending_loads: VecDeque::new(),
            pending_stale_features: Vec::new(),
            pending_stale_bodies: Vec::new(),
            pending_scene_cleared: false,
            last_synced_selection: Vec::new(),
            roots_requested: false,
        }
    }

    /// Returns `true` only when a host bridge is installed.
    pub fn is_available(&self) -> bool {
        self.bridge.is_some()
    }

    /// Resets transient tree/search/selection/progress state when switching or reloading a source.
    pub fn reset_for_source_switch(&mut self) {
        if !self.scene.loaded_nodes.is_empty() {
            for fids in self.scene.node_features.values() {
                self.pending_stale_features.extend(fids.iter().copied());
            }
            for bodies in self.scene.node_bodies.values() {
                self.pending_stale_bodies.extend(bodies.iter().cloned());
            }
            self.pending_scene_cleared = true;
        }
        self.tree.clear();
        self.scene.clear();
        self.selected = None;
        self.detail = None;
        self.detail_loading = None;
        self.search_results.clear();
        self.search_submitted.clear();
        self.search_loading = false;
        self.search_error = None;
        self.load_progress = None;
        self.last_error = None;
        self.pending_scroll_to = None;
        self.pending_focus_refno = None;
        self.pending_loads.clear();
        self.roots_requested = false;
    }

    pub fn request_roots(&mut self) {
        if let Some(bridge) = self.bridge.as_mut() {
            self.roots_requested = true;
            self.tree.begin_roots();
            bridge.request_roots();
        }
    }

    pub fn apply_config_and_reload(&mut self) {
        let cfg = self.config_draft.clone();
        self.reset_for_source_switch();
        if let Some(bridge) = self.bridge.as_mut() {
            bridge.apply_config(cfg);
            self.roots_requested = true;
            self.tree.begin_roots();
            bridge.request_roots();
        }
    }

    pub fn request_load(&mut self, refno: E3dRefNo) {
        self.last_error = None;
        if let Some(bridge) = self.bridge.as_mut() {
            self.load_progress = Some(E3dLoadProgress {
                root: Some(refno),
                completed: 0,
                total: 0,
                current_refno: Some(refno),
                current_label: self.tree.nodes.get(&refno).map(|n| display_node_name(n).to_owned()).unwrap_or_default(),
                finished: false,
                cancelled: false,
            });
            bridge.request_load(refno, self.backend);
        }
    }

    pub fn cancel_load(&mut self) {
        if let Some(bridge) = self.bridge.as_mut() {
            bridge.cancel_load();
        }
        if let Some(progress) = self.load_progress.as_mut() {
            progress.cancelled = true;
            progress.finished = true;
        }
    }

    pub fn request_search(&mut self) {
        let query = self.search_query.trim().to_owned();
        self.search_submitted = query.clone();
        if query.is_empty() {
            self.search_results.clear();
            self.search_loading = false;
            self.search_error = None;
            return;
        }
        self.search_loading = true;
        self.search_error = None;
        if let Some(bridge) = self.bridge.as_mut() {
            bridge.request_search(query, MAX_SEARCH_RESULTS);
        }
    }

    pub fn clear_search(&mut self) {
        self.search_query.clear();
        self.search_submitted.clear();
        self.search_results.clear();
        self.search_loading = false;
        self.search_error = None;
    }

    pub fn request_locate(&mut self, refno: E3dRefNo) {
        if let Some(bridge) = self.bridge.as_mut() {
            bridge.request_locate(refno);
        }
    }

    pub fn header_action(&mut self, id: &str) {
        match id {
            "refresh" => {
                self.reset_for_source_switch();
                self.request_roots();
            }
            "settings" => {
                self.config_open = !self.config_open;
            }
            _ => {}
        }
    }

    pub fn drain_replies(&mut self) -> bool {
        let mut changed = false;
        let Some(mut bridge) = self.bridge.take() else {
            return false;
        };

        while let Some(reply) = bridge.poll_read() {
            changed = true;
            match reply {
                E3dReadReply::Status(status) => {
                    self.status = status;
                }
                E3dReadReply::ConfigApplied { status, error } => {
                    self.status = status;
                    self.last_error = error.or_else(|| self.status.last_error.clone());
                }
                E3dReadReply::Roots(Ok(nodes)) => {
                    self.tree.set_roots(nodes);
                }
                E3dReadReply::Roots(Err(err)) => {
                    self.tree.set_roots_failed(err.clone());
                    self.last_error = Some(err);
                }
                E3dReadReply::Children { parent, result } => match result {
                    Ok(nodes) => self.tree.set_children(parent, nodes),
                    Err(err) => {
                        self.tree.set_children_failed(parent, err.clone());
                        self.last_error = Some(err);
                    }
                },
                E3dReadReply::Attributes { refno, result } => {
                    if self.detail_loading == Some(refno) {
                        self.detail_loading = None;
                    }
                    if self.selected == Some(refno) {
                        match result {
                            Ok(detail) => {
                                self.tree.nodes.insert(detail.node.refno, detail.node.clone());
                                self.detail = Some(detail);
                            }
                            Err(err) => {
                                self.last_error = Some(err);
                            }
                        }
                    }
                }
                E3dReadReply::Search { query, result } => {
                    if self.search_submitted == query {
                        self.search_loading = false;
                        match result {
                            Ok(nodes) => {
                                self.search_error = None;
                                self.search_results = nodes;
                            }
                            Err(err) => {
                                self.search_error = Some(err);
                            }
                        }
                    }
                }
                E3dReadReply::Locate { refno, result } => match result {
                    Ok(chain) => {
                        if let Some(target) = self.tree.apply_locate_chain(&chain) {
                            self.selected = Some(target);
                            self.detail_loading = Some(target);
                            bridge.request_attributes(target);
                            self.pending_scroll_to = Some(target);
                            self.clear_search();
                        } else {
                            self.pending_scroll_to = Some(refno);
                        }
                    }
                    Err(err) => {
                        self.last_error = Some(err);
                    }
                },
            }
        }

        while let Some(event) = bridge.poll_load() {
            changed = true;
            match event {
                E3dLoadEvent::Progress(progress) => {
                    if progress.finished {
                        self.load_progress = None;
                    } else {
                        self.load_progress = Some(progress);
                    }
                }
                E3dLoadEvent::Completed(result) => {
                    self.load_progress = None;
                    if !result.errors.is_empty() {
                        self.last_error = result.errors.first().cloned();
                    }
                    self.pending_loads.push_back(result);
                }
                E3dLoadEvent::Failed { root: _, error } => {
                    self.load_progress = None;
                    self.last_error = Some(error);
                }
            }
        }

        self.bridge = Some(bridge);
        changed
    }
}

/// Polls bridge replies, injects loaded geometry, and synchronizes E3D scene selection.
pub fn tick(app: &mut SolveApp, ctx: &egui::Context) {
    if !app.e3d.is_available() {
        return;
    }
    if !app.e3d.roots_requested && app.e3d.status.connected && app.e3d.tree.roots.is_empty() && !app.e3d.tree.roots_loading {
        app.e3d.request_roots();
    }
    let mut changed = flush_pending_stale(app);
    if app.e3d.drain_replies() {
        changed = true;
    }
    if process_pending_loads(app) {
        changed = true;
    }
    if sync_selection_from_session(app) {
        changed = true;
    }
    if let Some(refno) = app.e3d.pending_focus_refno.take() {
        focus_node(app, refno);
        changed = true;
    }
    if changed {
        ctx.request_repaint();
    }
    if app.e3d.tree.roots_loading || !app.e3d.tree.loading.is_empty() || app.e3d.search_loading || app.e3d.load_progress.is_some() {
        ctx.request_repaint_after(std::time::Duration::from_millis(33));
    }
}

/// Processes all queued [`E3dLoadResult`] batches and injects geometry into `app.session`.
pub fn process_pending_loads(app: &mut SolveApp) -> bool {
    let mut changed = flush_pending_stale(app);
    while let Some(result) = app.e3d.pending_loads.pop_front() {
        if ingest_load_result(app, result) {
            changed = true;
        }
    }
    changed
}

/// Selects an E3D node in the browser tree, requests its attributes, and syncs 3D body selection.
pub fn select_node(app: &mut SolveApp, refno: E3dRefNo) {
    app.e3d.selected = Some(refno);
    app.e3d.detail_loading = Some(refno);
    if let Some(bridge) = app.e3d.bridge.as_mut() {
        bridge.request_attributes(refno);
    }

    let bodies = app.e3d.scene.body_names(refno).to_vec();
    if bodies.is_empty() {
        if !app.session.selection.is_empty() {
            let _ = app.session.execute("select.set", &json!({ "items": [] }));
        }
    } else {
        let state = session_model_state(app);
        let items: Vec<_> = bodies
            .iter()
            .filter(|name| state.body(name).is_some())
            .map(|name| json!({ "type": "body", "name": name }))
            .collect();
        if let Err(err) = app.session.execute("select.set", &json!({ "items": items })) {
            app.e3d.last_error = Some(err.to_string());
        }
    }
    app.e3d.last_synced_selection = app.session.selection.clone();
}

/// Unloads `refno` and any loaded descendants from both the E3D registry and `app.session`.
pub fn unload_node(app: &mut SolveApp, refno: E3dRefNo) {
    let targets = collect_subtree_loaded_refnos(app, refno);
    let removed = remove_nodes_from_session(app, &targets);
    if removed {
        app.session.refresh();
        app.e3d.last_synced_selection = app.session.selection.clone();
    }
    if app.e3d.scene.loaded_nodes.is_empty()
        && let Some(bridge) = app.e3d.bridge.as_mut()
    {
        bridge.on_scene_cleared();
    }
}

/// Unloads every E3D node currently injected in `app.session` and notifies the bridge.
pub fn clear_scene(app: &mut SolveApp) {
    let all_refnos: Vec<E3dRefNo> = app.e3d.scene.loaded_nodes.keys().copied().collect();
    let had_scene = !all_refnos.is_empty() || !app.e3d.pending_stale_features.is_empty() || !app.e3d.pending_stale_bodies.is_empty();
    let removed = remove_nodes_from_session(app, &all_refnos);
    let flushed = flush_pending_stale_without_notify(app);
    if removed || flushed {
        app.session.refresh();
        app.e3d.last_synced_selection = app.session.selection.clone();
    }
    if had_scene && app.e3d.scene.loaded_nodes.is_empty() {
        app.e3d.pending_scene_cleared = false;
        if let Some(bridge) = app.e3d.bridge.as_mut() {
            bridge.on_scene_cleared();
        }
    }
}

/// Toggles visibility of `refno` and its loaded subtree, or triggers a load when unloaded.
pub fn toggle_eye(app: &mut SolveApp, refno: E3dRefNo) {
    let state = node_eye_state(app, refno);
    match state {
        E3dEyeState::Unloaded => {
            app.e3d.request_load(refno);
        }
        E3dEyeState::Shown => set_subtree_visibility(app, refno, false),
        E3dEyeState::Hidden | E3dEyeState::Partial => set_subtree_visibility(app, refno, true),
    }
}

/// Frames the camera around `refno`'s loaded bodies or fallback `world_bbox`.
pub fn focus_node(app: &mut SolveApp, refno: E3dRefNo) {
    let Some(bounds) = resolve_node_bounds(app, refno) else {
        return;
    };
    focus_camera_on_bounds(app, bounds);
}

/// Returns whether `refno` has loaded geometry bounds or a cached `world_bbox` suitable for framing.
pub(crate) fn can_focus_node(app: &SolveApp, refno: E3dRefNo) -> bool {
    let subtree = collect_subtree_refnos(app, refno);
    let any_loaded_body = subtree.iter().any(|r| !app.e3d.scene.body_names(*r).is_empty());
    if any_loaded_body {
        return true;
    }
    subtree.iter().any(|r| app.e3d.tree.nodes.get(r).and_then(|n| n.world_bbox).is_some())
}

fn node_eye_state(app: &SolveApp, refno: E3dRefNo) -> E3dEyeState {
    let hidden: HashSet<&str> = app.session.visibility.hidden_bodies.iter().map(String::as_str).collect();
    if hidden.is_empty() {
        return app.e3d.tree.eye_state_with_bodies(refno, &app.e3d.scene, |_| false, |_| false);
    }
    let state = session_model_state(app);
    app.e3d.tree.eye_state_with_bodies(
        refno,
        &app.e3d.scene,
        |body| hidden.contains(body),
        |fid| {
            let mut has_body = false;
            let mut all_hidden = true;
            for b in state.bodies.iter().filter(|b| b.feature == fid) {
                has_body = true;
                if !hidden.contains(b.name.as_str()) {
                    all_hidden = false;
                    break;
                }
            }
            has_body && all_hidden
        },
    )
}

fn set_subtree_visibility(app: &mut SolveApp, refno: E3dRefNo, visible: bool) {
    let targets = collect_subtree_loaded_refnos(app, refno);
    let mut fids = Vec::new();
    let mut seen_fids = HashSet::new();
    let mut body_items = Vec::new();
    let mut seen_bodies = HashSet::new();
    let model_state = session_model_state(app);

    for item in targets {
        app.e3d.scene.set_node_hidden(item, !visible);
        for &fid in app.e3d.scene.feature_ids(item) {
            if seen_fids.insert(fid) && model_state.bodies.iter().any(|b| b.feature == fid) {
                fids.push(fid);
            }
        }
        for name in app.e3d.scene.body_names(item) {
            if seen_bodies.insert(name.clone()) && model_state.body(name).is_some() {
                body_items.push(name.clone());
            }
        }
    }

    if !fids.is_empty() {
        for chunk in fids.chunks(10_000) {
            if let Err(err) = app.session.execute("browser.visibility", &json!({ "visible": visible, "features": chunk })) {
                app.e3d.last_error = Some(err.to_string());
                break;
            }
        }
    } else if !body_items.is_empty() {
        for chunk in body_items.chunks(10_000) {
            if let Err(err) = app.session.execute("browser.visibility", &json!({ "visible": visible, "items": chunk })) {
                app.e3d.last_error = Some(err.to_string());
                break;
            }
        }
    }
}

fn flush_pending_stale(app: &mut SolveApp) -> bool {
    let notify = app.e3d.pending_scene_cleared && app.e3d.scene.loaded_nodes.is_empty();
    let changed = flush_pending_stale_without_notify(app);
    if changed {
        app.session.refresh();
        app.e3d.last_synced_selection = app.session.selection.clone();
    }
    if notify {
        app.e3d.pending_scene_cleared = false;
        if let Some(bridge) = app.e3d.bridge.as_mut() {
            bridge.on_scene_cleared();
        }
    }
    changed || notify
}

fn flush_pending_stale_without_notify(app: &mut SolveApp) -> bool {
    let fids: HashSet<u64> = app.e3d.pending_stale_features.drain(..).collect();
    let bodies: HashSet<String> = app.e3d.pending_stale_bodies.drain(..).collect();
    if fids.is_empty() && bodies.is_empty() {
        return false;
    }
    purge_features_and_bodies_from_session(app, &fids, &bodies);
    true
}

fn ingest_load_result(app: &mut SolveApp, result: E3dLoadResult) -> bool {
    let was_empty = app.e3d.scene.loaded_nodes.is_empty();
    let incoming_refnos: Vec<E3dRefNo> = result.geometries.iter().map(|g| g.refno).collect();
    let needs_cleanup_refresh = remove_nodes_from_session(app, &incoming_refnos);

    struct InsertedNode {
        refno: E3dRefNo,
        fids: Vec<u64>,
        color_rgba: Option<[u8; 4]>,
    }

    let mut inserted_order: Vec<E3dRefNo> = Vec::new();
    let mut inserted_by_refno: HashMap<E3dRefNo, InsertedNode> = HashMap::new();
    let mut any_inserted = false;

    for geom in &result.geometries {
        let Some((kind, planned_body_names)) = build_geom_feature(geom) else {
            continue;
        };
        let feat_name = unique_e3d_feature_name(&app.session.doc, geom.refno, &geom.name);
        match app.session.doc_mut().add_feature(kind, Some(&feat_name)) {
            Ok(fid) => {
                if let Some(f) = app.session.doc_mut().feature_mut(fid) {
                    f.body_names = planned_body_names;
                }
                any_inserted = true;
                let entry = inserted_by_refno.entry(geom.refno).or_insert_with(|| {
                    inserted_order.push(geom.refno);
                    InsertedNode { refno: geom.refno, fids: Vec::new(), color_rgba: geom.color_rgba }
                });
                entry.fids.push(fid);
                if geom.color_rgba.is_some() {
                    entry.color_rgba = geom.color_rgba;
                }
            }
            Err(err) => {
                app.e3d.last_error = Some(err.to_string());
            }
        }
    }

    if needs_cleanup_refresh || any_inserted {
        app.session.refresh();
    }

    let model_state = session_model_state(app);
    let mut bodies_by_feature: HashMap<u64, Vec<String>> = HashMap::new();
    for body in &model_state.bodies {
        bodies_by_feature.entry(body.feature).or_default().push(body.name.clone());
    }

    let mut failed_fids = HashSet::new();
    let mut registered_refnos = Vec::new();
    let mut bodies_by_color: HashMap<[u8; 4], Vec<String>> = HashMap::new();

    for refno in inserted_order {
        let Some(node) = inserted_by_refno.remove(&refno) else {
            continue;
        };
        let mut valid_fids = Vec::new();
        let mut bodies = Vec::new();
        for fid in node.fids {
            let made = bodies_by_feature.remove(&fid).unwrap_or_default();
            if let Some(err) = app.session.model.result(fid).and_then(|r| r.error.as_ref()) {
                if app.e3d.last_error.is_none() {
                    app.e3d.last_error = Some(err.clone());
                }
                if made.is_empty() {
                    failed_fids.insert(fid);
                    continue;
                }
            }
            valid_fids.push(fid);
            bodies.extend(made);
        }

        if bodies.is_empty() && valid_fids.is_empty() {
            continue;
        }

        if let Some(rgba) = node.color_rgba
            && !bodies.is_empty()
        {
            bodies_by_color.entry(rgba).or_default().extend(bodies.iter().cloned());
        }

        app.e3d.scene.register_loaded(node.refno, result.backend, valid_fids, bodies);
        registered_refnos.push(node.refno);
    }

    if !failed_fids.is_empty() {
        app.session.doc_mut().features.retain(|f| !failed_fids.contains(&f.id));
        app.session.refresh();
    }
    for ([r, g, b, a], bodies) in bodies_by_color {
        let opacity = (f64::from(a) / 255.0).clamp(0.0, 1.0);
        for chunk in bodies.chunks(10_000) {
            if let Err(err) = app.session.execute(
                "appearance.assign",
                &json!({ "bodies": chunk, "color": [r, g, b], "opacity": opacity }),
            ) && app.e3d.last_error.is_none()
            {
                app.e3d.last_error = Some(err.to_string());
            }
        }
    }

    app.e3d.last_synced_selection = app.session.selection.clone();

    let requested_focus = app.e3d.pending_focus_refno == Some(result.root);
    if !registered_refnos.is_empty() && (was_empty || requested_focus) {
        if requested_focus {
            app.e3d.pending_focus_refno = None;
        }
        let target_bounds = resolve_node_bounds(app, result.root).or_else(|| combined_loaded_bounds(app, &registered_refnos));
        if let Some(bounds) = target_bounds {
            focus_camera_on_bounds(app, bounds);
        }
    }

    if !needs_cleanup_refresh && app.e3d.scene.loaded_nodes.is_empty() && !was_empty
        && let Some(bridge) = app.e3d.bridge.as_mut()
    {
        bridge.on_scene_cleared();
    }

    needs_cleanup_refresh || any_inserted
}

fn build_geom_feature(geom: &E3dNodeGeometry) -> Option<(FeatureKind, Vec<String>)> {
    let source_label = format!("e3d:{}", geom.refno.format_slash());
    match &geom.payload {
        E3dGeomPayload::Mesh(meshes) => {
            if meshes.is_empty() {
                return None;
            }
            let fallback_color = geom.color_rgba.map(|[r, g, b, _]| [f32::from(r) / 255.0, f32::from(g) / 255.0, f32::from(b) / 255.0]);
            let mut prepared_meshes = Vec::with_capacity(meshes.len());
            let mut body_names = Vec::with_capacity(meshes.len());
            for (idx, mesh) in meshes.iter().enumerate() {
                let mut cloned = mesh.clone();
                if cloned.color.is_none() {
                    cloned.color = fallback_color;
                }
                let bname = planned_body_name(geom.refno, &geom.name, &cloned.name, idx);
                cloned.name = bname.clone();
                body_names.push(bname);
                prepared_meshes.push(cloned);
            }
            Some((FeatureKind::MeshImport { file: source_label, meshes: prepared_meshes }, body_names))
        }
        E3dGeomPayload::Brep(records) => {
            if records.bodies.is_empty() {
                return None;
            }
            let body_names: Vec<String> = records
                .bodies
                .iter()
                .enumerate()
                .map(|(idx, b)| planned_body_name(geom.refno, &geom.name, &b.name, idx))
                .collect();
            let kind = FeatureKind::Import {
                file: source_label,
                step: Arc::from(""),
                components: Vec::new(),
                skip: Vec::new(),
                records: Some(SharedRecords::new(records.clone())),
                body_index: None,
            };
            Some((kind, body_names))
        }
    }
}

fn sanitize_identifier(raw: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_sep = false;
        } else if (ch == '_' || ch == '-' || ch == ' ') && !prev_sep && !out.is_empty() {
            out.push('_');
            prev_sep = true;
        }
        if out.chars().count() >= max_chars {
            break;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    out
}

fn planned_body_name(refno: E3dRefNo, node_name: &str, item_name: &str, idx: usize) -> String {
    let hint = if !item_name.trim().is_empty() { item_name } else { node_name };
    let clean = sanitize_identifier(hint, 28);
    if clean.is_empty() {
        format!("e3d_{}_{idx}", refno.format_underscore())
    } else {
        format!("e3d_{}_{clean}_{idx}", refno.format_underscore())
    }
}

fn unique_e3d_feature_name(doc: &Document, refno: E3dRefNo, label: &str) -> String {
    let clean = sanitize_identifier(label, 28);
    let base = if clean.is_empty() {
        format!("E3D {}", refno.format_slash())
    } else {
        format!("E3D {} {clean}", refno.format_slash())
    };
    if doc.features.iter().all(|f| f.name != base) {
        return base;
    }
    for n in 2..=10_000 {
        let candidate = format!("{base} ({n})");
        if doc.features.iter().all(|f| f.name != candidate) {
            return candidate;
        }
    }
    format!("E3D {} {}", refno.format_slash(), doc.next_id)
}

fn collect_subtree_refnos(app: &SolveApp, root: E3dRefNo) -> Vec<E3dRefNo> {
    let mut out = app.e3d.tree.cached_subtree(root);
    let mut seen: HashSet<E3dRefNo> = out.iter().copied().collect();
    for &refno in app.e3d.scene.loaded_nodes.keys() {
        if seen.contains(&refno) {
            continue;
        }
        if is_owner_descendant(&app.e3d.tree.nodes, refno, root) && seen.insert(refno) {
            out.push(refno);
        }
    }
    out
}

fn collect_subtree_loaded_refnos(app: &SolveApp, root: E3dRefNo) -> Vec<E3dRefNo> {
    collect_subtree_refnos(app, root)
        .into_iter()
        .filter(|r| app.e3d.scene.is_loaded(*r))
        .collect()
}

fn is_owner_descendant(nodes: &HashMap<E3dRefNo, E3dNodeDto>, candidate: E3dRefNo, ancestor: E3dRefNo) -> bool {
    let mut curr = candidate;
    let mut visited = HashSet::new();
    while visited.insert(curr) {
        if curr == ancestor {
            return true;
        }
        let Some(owner) = nodes.get(&curr).and_then(|n| n.owner) else {
            return false;
        };
        curr = owner;
    }
    false
}

fn remove_nodes_from_session(app: &mut SolveApp, refnos: &[E3dRefNo]) -> bool {
    let mut removed_fids = HashSet::new();
    let mut removed_bodies = HashSet::new();
    for &refno in refnos {
        let (fids, bodies) = app.e3d.scene.unload_node(refno);
        removed_fids.extend(fids);
        removed_bodies.extend(bodies);
    }
    if removed_fids.is_empty() && removed_bodies.is_empty() {
        return false;
    }
    purge_features_and_bodies_from_session(app, &removed_fids, &removed_bodies);
    true
}

fn purge_features_and_bodies_from_session(app: &mut SolveApp, fids: &HashSet<u64>, bodies: &HashSet<String>) {
    if !fids.is_empty() || !bodies.is_empty() {
        let doc = app.session.doc_mut();
        if !fids.is_empty() {
            doc.features.retain(|f| !fids.contains(&f.id));
        }
        for name in bodies {
            doc.body_components.remove(name);
            doc.body_offsets.remove(name);
            doc.appearances.bodies.remove(name);
        }
    }
    if !bodies.is_empty() {
        app.session.visibility.hidden_bodies.retain(|n| !bodies.contains(n));
    }
    app.session.selection.retain(|sel| !selection_references_removed(sel, fids, bodies));
}

fn selection_references_removed(sel: &Sel, fids: &HashSet<u64>, bodies: &HashSet<String>) -> bool {
    match sel {
        Sel::Body { name } => bodies.contains(name),
        Sel::Face { body, .. } | Sel::Edge { body, .. } | Sel::Vertex { body, .. } => bodies.contains(body),
        Sel::Feature { id } => fids.contains(id),
        _ => false,
    }
}

fn sync_selection_from_session(app: &mut SolveApp) -> bool {
    if app.session.selection == app.e3d.last_synced_selection {
        return false;
    }
    app.e3d.last_synced_selection = app.session.selection.clone();

    let hit = app.session.selection.iter().rev().find_map(|sel| match sel {
        Sel::Body { name } => app.e3d.scene.refno_for_body(name),
        Sel::Face { body, .. } | Sel::Edge { body, .. } | Sel::Vertex { body, .. } => app.e3d.scene.refno_for_body(body),
        Sel::Feature { id } => app.e3d.scene.refno_for_feature(*id),
        _ => None,
    });

    match hit {
        Some(refno) => {
            if app.e3d.selected != Some(refno) {
                app.e3d.selected = Some(refno);
                app.e3d.detail_loading = Some(refno);
                if let Some(bridge) = app.e3d.bridge.as_mut() {
                    bridge.request_attributes(refno);
                }
            }
            reveal_or_locate_node(app, refno);
            true
        }
        None => {
            if app.e3d.selected.is_some_and(|r| app.e3d.scene.is_loaded(r)) {
                app.e3d.selected = None;
                app.e3d.detail = None;
                app.e3d.detail_loading = None;
                true
            } else {
                false
            }
        }
    }
}

fn reveal_or_locate_node(app: &mut SolveApp, refno: E3dRefNo) {
    let mut chain = Vec::new();
    let mut curr = refno;
    let mut visited = HashSet::new();
    let mut reached_root = false;

    while visited.insert(curr) {
        chain.push(curr);
        if app.e3d.tree.roots.contains(&curr) {
            reached_root = true;
            break;
        }
        let Some(owner) = app.e3d.tree.nodes.get(&curr).and_then(|n| n.owner) else {
            break;
        };
        curr = owner;
    }

    if reached_root {
        for &ancestor in chain.iter().skip(1) {
            app.e3d.tree.expand(ancestor);
        }
        app.e3d.pending_scroll_to = Some(refno);
    } else {
        app.e3d.request_locate(refno);
    }
}

fn session_model_state(app: &SolveApp) -> Arc<ModelState> {
    match app.session.world_state() {
        Ok(state) => state,
        Err(_) => app.session.model.state(),
    }
}

fn resolve_node_bounds(app: &SolveApp, refno: E3dRefNo) -> Option<Aabb3> {
    let subtree = collect_subtree_refnos(app, refno);
    if let Some(bounds) = combined_loaded_bounds(app, &subtree) {
        return Some(bounds);
    }
    if let Some(dto_bbox) = app.e3d.tree.nodes.get(&refno).and_then(|n| n.world_bbox).and_then(aabb_from_array) {
        return Some(dto_bbox);
    }
    let mut combined = Aabb3::EMPTY;
    for r in subtree {
        if let Some(bb) = app.e3d.tree.nodes.get(&r).and_then(|n| n.world_bbox).and_then(aabb_from_array) {
            combined = combined.union(&bb);
        }
    }
    (!combined.is_empty() && combined.min.is_finite() && combined.max.is_finite()).then_some(combined)
}

fn combined_loaded_bounds(app: &SolveApp, refnos: &[E3dRefNo]) -> Option<Aabb3> {
    let mut body_names = HashSet::new();
    for &refno in refnos {
        for name in app.e3d.scene.body_names(refno) {
            body_names.insert(name.as_str());
        }
    }
    if body_names.is_empty() {
        return None;
    }
    let state = session_model_state(app);
    let mut combined = Aabb3::EMPTY;
    for body in &state.bodies {
        if body_names.contains(body.name.as_str()) {
            let mut bb = body.mesh_bounds();
            if bb.is_empty() {
                bb = body.outline_bounds();
            }
            combined = combined.union(&bb);
        }
    }
    (!combined.is_empty() && combined.min.is_finite() && combined.max.is_finite()).then_some(combined)
}

fn aabb_from_array(bbox: [f64; 6]) -> Option<Aabb3> {
    if !bbox.iter().all(|v| v.is_finite()) {
        return None;
    }
    let bounds = Aabb3 {
        min: [bbox[0], bbox[1], bbox[2]].into(),
        max: [bbox[3], bbox[4], bbox[5]].into(),
    };
    (!bounds.is_empty()).then_some(bounds)
}

fn focus_camera_on_bounds(app: &mut SolveApp, bounds: Aabb3) {
    if bounds.is_empty() || !bounds.min.is_finite() || !bounds.max.is_finite() {
        return;
    }
    let to = app.fitted_bounds(app.cam, &bounds);
    app.animate_to(to);
    if app.viewport.layout.is_some() {
        app.pending_fit = Some((app.cam, bounds, true, false));
        app.fit_waits = 0;
    }
}

/// Maps an E3D noun to an existing SolidCraft icon identifier.
fn icon_for_noun(noun: &str) -> &'static str {
    let upper = noun.trim().to_ascii_uppercase();
    match upper.as_str() {
        "WORL" | "SITE" | "ZONE" | "GPWL" | "GRP" => "folder",
        "EQUI" | "SUBE" => "component",
        "PIPE" | "BRAN" | "TUBI" | "ELBO" | "TEE" | "VALV" | "FLAN" | "REDU" | "OLET" | "INST" => "pipe",
        "STRU" | "FRMW" | "SBFR" | "SCTN" | "GENSEC" => "frame_member",
        "PANE" | "WALL" | "FLOOR" | "BOX" => "box",
        _ => "body",
    }
}

fn display_node_name(node: &E3dNodeDto) -> &str {
    let trimmed = node.name.trim();
    if trimmed.is_empty() { node.refno_text.as_str() } else { trimmed }
}

/// Renders the shared E3D Browser panel body.
pub(crate) fn shared_content(app: &mut SolveApp, ui: &mut egui::Ui) {
    let t = Tokens::get();
    let pad = t.space_8;
    let avail = ui.available_rect_before_wrap();
    let inner_width = (avail.width() - pad * 2.0).max(120.0);
    ui.add_space(t.space_4);

    let mut actions = UiActions::default();
    ui.horizontal(|ui| {
        ui.add_space(pad);
        ui.vertical(|ui| {
            ui.set_width(inner_width);
            render_top_controls(app, ui, &mut actions);
            ui.add_space(t.space_4);
            t.secondary_hline(ui.painter(), ui.max_rect().x_range(), ui.cursor().top(), t.dialog_rule);
            ui.add_space(t.space_4);
            render_tree_or_search(app, ui, &mut actions);
            ui.add_space(t.space_4);
            t.secondary_hline(ui.painter(), ui.max_rect().x_range(), ui.cursor().top(), t.dialog_rule);
            ui.add_space(t.space_4);
            render_inspector(app, ui);
        });
    });

    apply_ui_actions(app, ui, actions);
}

#[derive(Default)]
struct UiActions {
    apply_config: bool,
    run_search: bool,
    clear_search: bool,
    locate_query: Option<E3dRefNo>,
    cancel_load: bool,
    dismiss_error: bool,
    refresh_roots: bool,
    toggle_expand: Option<E3dRefNo>,
    select: Option<E3dRefNo>,
    toggle_eye: Option<E3dRefNo>,
    load: Option<E3dRefNo>,
    focus: Option<E3dRefNo>,
    locate_node: Option<E3dRefNo>,
    context_menu: Option<(Pos2, E3dRefNo)>,
}

fn render_top_controls(app: &mut SolveApp, ui: &mut egui::Ui, actions: &mut UiActions) {
    let t = Tokens::get();

    // Status row + source config toggle + refresh button.
    ui.horizontal(|ui| {
        let dot_color = if app.e3d.status.connected { t.accent } else { t.form_dim };
        let (dot_rect, _) = ui.allocate_exact_size(vec2(t.space_10, t.control_height), Sense::hover());
        ui.painter().circle_filled(dot_rect.center(), 4.0, dot_color);

        let status_label = if app.e3d.status.connected {
            tr!(app, "e3d.status_connected")
        } else {
            tr!(app, "e3d.status_disconnected")
        };
        let summary = if app.e3d.status.summary.is_empty() {
            status_label.to_owned()
        } else {
            format!("{status_label} · {}", app.e3d.status.summary)
        };
        ui.add(egui::Label::new(egui::RichText::new(summary).size(t.font_small).color(t.text_dim)).truncate());

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let refresh_tip = tr!(app, "e3d.action_refresh");
            let refresh_rect = ui.allocate_exact_size(vec2(t.space_24, t.space_24), Sense::hover()).0;
            if ui_kit::quiet_icon_button_at(ui, refresh_rect, "refresh", refresh_tip).backing_on_hover_text(refresh_tip).clicked() {
                actions.refresh_roots = true;
            }
            let cfg_tip = tr!(app, "e3d.config_toggle");
            let cfg_rect = ui.allocate_exact_size(vec2(t.space_24, t.space_24), Sense::hover()).0;
            if ui_kit::quiet_icon_button_at(ui, cfg_rect, "settings", cfg_tip).backing_on_hover_text(cfg_tip).clicked() {
                app.e3d.config_open = !app.e3d.config_open;
            }
        });
    });

    // Collapsible source configuration form.
    if app.e3d.config_open {
        let db_label = tr!(app, "e3d.db_path");
        let db_hint = tr!(app, "e3d.db_path_hint");
        let schema_label = tr!(app, "e3d.schema_path");
        let schema_hint = tr!(app, "e3d.schema_path_hint");
        let mdb_label = tr!(app, "e3d.mdb");
        let mdb_hint = tr!(app, "e3d.mdb_hint");
        let connect_label = tr!(app, "e3d.connect_reload");
        ui.add_space(t.space_4);
        ui_kit::text_row(ui, db_label, &mut app.e3d.config_draft.db_path, db_hint);
        ui_kit::text_row(ui, schema_label, &mut app.e3d.config_draft.schema_path, schema_hint);
        ui_kit::text_row(ui, mdb_label, &mut app.e3d.config_draft.mdb, mdb_hint);
        ui.add_space(t.space_2);
        if ui_kit::button(ui, connect_label, ui_kit::Button::Primary).clicked() {
            actions.apply_config = true;
        }
        ui.add_space(t.space_4);
    }

    // Backend switcher row.
    ui.add_space(t.space_2);
    let backend_options = [tr!(app, "e3d.backend_manifold"), tr!(app, "e3d.backend_brep")];
    let mut selected_backend = E3dBackendKind::ALL.iter().position(|&b| b == app.e3d.backend).unwrap_or(0);
    let resp = ui_kit::choice_row(ui, tr!(app, "e3d.backend_label"), "e3d_backend", &mut selected_backend, &backend_options);
    if resp.changed()
        && let Some(&kind) = E3dBackendKind::ALL.get(selected_backend)
    {
        app.e3d.backend = kind;
    }

    // Search and locate bar.
    ui.add_space(t.space_2);
    ui.horizontal(|ui| {
        let search_btn_label = tr!(app, "e3d.search_btn");
        let locate_btn_label = tr!(app, "e3d.locate_btn");
        let parsed_refno = E3dRefNo::parse_text(&app.e3d.search_query).ok();
        let has_query = !app.e3d.search_query.trim().is_empty();
        let reserved_w = 118.0;
        let field_w = (ui.available_width() - reserved_w).max(60.0);
        let search_hint = tr!(app, "e3d.search_hint");
        ui.allocate_ui_with_layout(vec2(field_w, t.control_height), egui::Layout::left_to_right(egui::Align::Center), |ui| {
            let (enter, _changed) = ui_kit::text_field(ui, &mut app.e3d.search_query, search_hint);
            if enter && has_query {
                actions.run_search = true;
            }
        });
        if ui_kit::button(ui, search_btn_label, ui_kit::Button::Enabled(has_query)).clicked() {
            actions.run_search = true;
        }
        if let Some(refno) = parsed_refno {
            if ui_kit::button(ui, locate_btn_label, ui_kit::Button::Normal).clicked() {
                actions.locate_query = Some(refno);
            }
        } else if (!app.e3d.search_submitted.is_empty() || !app.e3d.search_results.is_empty() || app.e3d.search_error.is_some())
            && ui_kit::button(ui, tr!(app, "e3d.clear_search"), ui_kit::Button::Normal).clicked()
        {
            actions.clear_search = true;
        }
    });

    // Active load progress bar + cancel button.
    if let Some(progress) = app.e3d.load_progress.as_ref().filter(|p| !p.finished) {
        ui.add_space(t.space_4);
        ui.horizontal(|ui| {
            let bar_w = (ui.available_width() - 68.0).max(40.0);
            let (bar_rect, _) = ui.allocate_exact_size(vec2(bar_w, t.space_16), Sense::hover());
            ui.painter().rect_filled(bar_rect, t.radius_sm, t.control_fill);
            let fraction = if progress.total > 0 {
                (progress.completed as f32 / progress.total as f32).clamp(0.0, 1.0)
            } else {
                0.25
            };
            let fill_rect = Rect::from_min_size(bar_rect.min, vec2(bar_rect.width() * fraction, bar_rect.height()));
            ui.painter().rect_filled(fill_rect, t.radius_sm, t.accent);
            let text = tr!(
                app,
                "e3d.loading_progress",
                completed = &progress.completed.to_string(),
                total = &progress.total.to_string(),
                label = &progress.current_label
            );
            ui.painter().with_clip_rect(ui.clip_rect().intersect(bar_rect)).text(
                bar_rect.center(),
                egui::Align2::CENTER_CENTER,
                text,
                egui::FontId::proportional(t.font_small),
                t.text,
            );
            if ui_kit::button(ui, tr!(app, "e3d.cancel_load"), ui_kit::Button::DangerOutlined).clicked() {
                actions.cancel_load = true;
            }
        });
    }

    // Error banner.
    if let Some(err) = app.e3d.last_error.as_deref() {
        ui.add_space(t.space_4);
        ui.horizontal(|ui| {
            let msg_w = (ui.available_width() - t.space_24 - t.space_4).max(40.0);
            ui.allocate_ui_with_layout(vec2(msg_w, t.control_height), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(egui::RichText::new(err).size(t.font_small).color(t.error)).truncate());
            });
            let close_rect = ui.allocate_exact_size(vec2(t.space_16 + t.space_4, t.space_16 + t.space_4), Sense::hover()).0;
            if ui_kit::quiet_icon_button_at(ui, close_rect, "close", tr!(app, "e3d.clear_search")).clicked() {
                actions.dismiss_error = true;
            }
        });
    }
}

fn render_tree_or_search(app: &mut SolveApp, ui: &mut egui::Ui, actions: &mut UiActions) {
    let t = Tokens::get();
    let inspector_reserve = if app.e3d.detail_open { INSPECTOR_HEIGHT } else { t.control_height + t.space_12 };
    let tree_height = (ui.available_height() - inspector_reserve).max(MIN_TREE_HEIGHT);

    let showing_search =
        app.e3d.search_loading || app.e3d.search_error.is_some() || !app.e3d.search_submitted.is_empty();
    if showing_search {
        render_search_results(app, ui, tree_height, actions);
        return;
    }

    if app.e3d.tree.roots_loading && app.e3d.tree.roots.is_empty() {
        ui.allocate_ui(vec2(ui.available_width(), tree_height), |ui| {
            ui.add_space(t.space_12);
            ui.label(egui::RichText::new(tr!(app, "e3d.loading_roots")).size(t.font_small).color(t.text_dim));
        });
        return;
    }

    let visible_count = app.e3d.tree.visible_rows().len();
    if visible_count == 0 {
        ui.allocate_ui(vec2(ui.available_width(), tree_height), |ui| {
            ui.add_space(t.space_12);
            ui.label(egui::RichText::new(tr!(app, "e3d.empty_tree")).size(t.font_small).color(t.text_dim));
        });
        return;
    }

    let scroll_to = app.e3d.pending_scroll_to.take().and_then(|target| {
        app.e3d
            .tree
            .visible_rows()
            .iter()
            .position(|row| row.refno == target)
    });

    let mut scroll = egui::ScrollArea::vertical()
        .id_salt("e3d_browser_tree")
        .max_height(tree_height)
        .min_scrolled_height(tree_height)
        .auto_shrink([false, false]);
    if let Some(row_idx) = scroll_to {
        let target_y = row_idx as f32 * ui_kit::TREE_ROW_HEIGHT;
        scroll = scroll.vertical_scroll_offset(target_y.max(0.0));
    }

    let load_label = tr!(app, "e3d.load_btn");
    let reload_label = tr!(app, "e3d.reload_btn");
    let focus_label = tr!(app, "e3d.focus_btn");
    let eye_unloaded_tip = tr!(app, "e3d.eye_unloaded");
    let eye_shown_tip = tr!(app, "e3d.eye_shown");
    let eye_hidden_tip = tr!(app, "e3d.eye_hidden");
    let eye_partial_tip = tr!(app, "e3d.eye_partial");

    scroll.show_rows(ui, ui_kit::TREE_ROW_HEIGHT, visible_count, |ui, range| {
        let slice = app.e3d.tree.visible_rows().get(range).unwrap_or(&[]).to_vec();
        for row_entry in slice {
            let Some(node) = app.e3d.tree.nodes.get(&row_entry.refno) else {
                continue;
            };
            let refno = node.refno;
            let loaded = app.e3d.scene.is_loaded(refno);
            let eye_state = node_eye_state(app, refno);
            let expanded = app.e3d.tree.is_expanded(refno);
            let is_loading_children = app.e3d.tree.loading.contains(&refno);
            let child_failed = app.e3d.tree.failed.contains_key(&refno);
            let focusable = can_focus_node(app, refno);

            let noun_tag = format!("[{}]", node.noun);
            let label = display_node_name(node);
            let handle = format!("e3d:node:{}", node.refno.0);

            let partial_badge = (eye_state == E3dEyeState::Partial).then_some(ui_kit::IconBadge {
                glyph: "dots",
                fill: t.panel,
                ink: t.accent,
                outlined: true,
            });
            let eye_tip = match eye_state {
                E3dEyeState::Unloaded => eye_unloaded_tip,
                E3dEyeState::Shown => eye_shown_tip,
                E3dEyeState::Hidden => eye_hidden_tip,
                E3dEyeState::Partial => eye_partial_tip,
            };

            let load_target = format!("e3d:load:{}", refno.0);
            let focus_target = format!("e3d:focus:{}", refno.0);
            let row_actions = [
                ui_kit::TreeAction {
                    icon: if loaded { "reload" } else { "import" },
                    hover_only: true,
                    label: if loaded { reload_label } else { load_label },
                    reason: None,
                    target: &load_target,
                },
                ui_kit::TreeAction {
                    icon: "fit",
                    hover_only: true,
                    label: focus_label,
                    reason: (!focusable).then_some(focus_label),
                    target: &focus_target,
                },
            ];

            let fold = if node.has_children || is_loading_children { Some(expanded) } else { None };
            let tree_row = ui_kit::Row {
                depth: row_entry.depth,
                fold,
                eye: Some(matches!(eye_state, E3dEyeState::Shown | E3dEyeState::Partial)),
                icon: icon_for_noun(&node.noun),
                label,
                handle: Some(&handle),
                name: true,
                selected: app.e3d.selected == Some(refno),
                dim: matches!(eye_state, E3dEyeState::Unloaded | E3dEyeState::Hidden),
                icon_badge: partial_badge,
                tip: Some(eye_tip),
                status: child_failed.then_some(ui_kit::Status::Error),
                secondary: &noun_tag,
                count: &node.refno_text,
                actions: &row_actions,
                ..Default::default()
            };

            let resp = ui_kit::tree_row(ui, egui::Id::unique(("e3d_tree_row", refno.0)), &tree_row);
            if resp.fold {
                actions.toggle_expand = Some(refno);
            }
            if resp.eye {
                actions.toggle_eye = Some(refno);
            }
            if resp.clicked {
                actions.select = Some(refno);
            }
            if resp.double {
                actions.load = Some(refno);
            }
            if resp.actions.first().is_some_and(egui::Response::clicked) {
                actions.load = Some(refno);
            }
            if resp.actions.get(1).is_some_and(egui::Response::clicked) {
                actions.focus = Some(refno);
            }
            if let Some(pos) = resp.secondary {
                actions.context_menu = Some((pos, refno));
            }
        }
    });
}

fn render_search_results(app: &mut SolveApp, ui: &mut egui::Ui, tree_height: f32, actions: &mut UiActions) {
    let t = Tokens::get();
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(tr!(app, "e3d.search_results")).size(t.font_small).color(t.text_dim));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui_kit::button(ui, tr!(app, "e3d.clear_search"), ui_kit::Button::Normal).clicked() {
                actions.clear_search = true;
            }
        });
    });

    if let Some(err) = app.e3d.search_error.as_deref() {
        ui.label(egui::RichText::new(err).size(t.font_small).color(t.error));
        return;
    }
    if app.e3d.search_results.is_empty() && !app.e3d.search_loading {
        ui.allocate_ui(vec2(ui.available_width(), (tree_height - t.control_height).max(40.0)), |ui| {
            ui.add_space(t.space_8);
            ui.label(egui::RichText::new(tr!(app, "e3d.search_empty")).size(t.font_small).color(t.text_dim));
        });
        return;
    }

    let list_h = (tree_height - t.control_height - t.space_4).max(60.0);
    let locate_label = tr!(app, "e3d.locate_btn");
    let total = app.e3d.search_results.len();
    egui::ScrollArea::vertical()
        .id_salt("e3d_search_results")
        .max_height(list_h)
        .min_scrolled_height(list_h)
        .auto_shrink([false, false])
        .show_rows(ui, ui_kit::TREE_ROW_HEIGHT, total, |ui, range| {
            let slice = app.e3d.search_results.get(range).unwrap_or(&[]).to_vec();
            for dto in slice {
                let refno = dto.refno;
                let noun_tag = format!("[{}]", dto.noun);
                let target_id = format!("e3d:search_locate:{}", refno.0);
                let row_actions = [ui_kit::TreeAction {
                    icon: "zoom",
                    hover_only: false,
                    label: locate_label,
                    reason: None,
                    target: &target_id,
                }];
                let row = ui_kit::Row {
                    depth: 0,
                    icon: icon_for_noun(&dto.noun),
                    label: display_node_name(&dto),
                    name: true,
                    selected: app.e3d.selected == Some(refno),
                    secondary: &noun_tag,
                    count: &dto.refno_text,
                    actions: &row_actions,
                    ..Default::default()
                };
                let resp = ui_kit::tree_row(ui, egui::Id::unique(("e3d_search_row", refno.0)), &row);
                if resp.clicked {
                    actions.select = Some(refno);
                }
                if resp.double || resp.actions.first().is_some_and(egui::Response::clicked) {
                    actions.locate_node = Some(refno);
                }
                if let Some(pos) = resp.secondary {
                    actions.context_menu = Some((pos, refno));
                }
            }
        });
}

fn render_inspector(app: &mut SolveApp, ui: &mut egui::Ui) {
    let t = Tokens::get();
    let header_rect = ui.allocate_exact_size(vec2(ui.available_width(), t.control_height), Sense::click()).0;
    let header_resp = ui.interact(header_rect, ui.make_persistent_id("e3d_inspector_header"), Sense::click());
    if header_resp.hovered() {
        ui.painter().rect_filled(header_rect, t.radius_sm, t.hover);
    }
    ui_kit::disclosure(ui.painter(), pos2(header_rect.left() + t.space_8, header_rect.center().y), app.e3d.detail_open, t.text_dim);
    let title = tr!(app, "e3d.inspector_title");
    ui.painter().text(
        pos2(header_rect.left() + t.space_16 + t.space_4, header_rect.center().y),
        egui::Align2::LEFT_CENTER,
        title,
        egui::FontId::proportional(t.font_label),
        t.text,
    );
    if header_resp.clicked() {
        app.e3d.detail_open = !app.e3d.detail_open;
    }

    if !app.e3d.detail_open {
        return;
    }

    let Some(detail) = app.e3d.detail.as_ref() else {
        ui.add_space(t.space_4);
        ui.label(egui::RichText::new(tr!(app, "e3d.inspector_empty")).size(t.font_small).color(t.text_dim));
        return;
    };

    ui.add_space(t.space_4);
    ui.label(
        egui::RichText::new(format!("{} [{}] ({})", display_node_name(&detail.node), detail.node.noun, detail.node.refno_text))
            .size(t.font_small)
            .color(t.text),
    );
    if let Some([minx, miny, minz, maxx, maxy, maxz]) = detail.node.world_bbox {
        let bounds_text = format!(
            "{}: [{minx:.1}, {miny:.1}, {minz:.1}] .. [{maxx:.1}, {maxy:.1}, {maxz:.1}]",
            tr!(app, "e3d.bounds_label")
        );
        ui.label(egui::RichText::new(bounds_text).size(t.font_small).color(t.text_dim));
    }

    let list_h = (INSPECTOR_HEIGHT - t.control_height * 2.0).max(60.0);
    egui::ScrollArea::vertical()
        .id_salt("e3d_inspector_attrs")
        .max_height(list_h)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            for attr in &detail.attributes {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&attr.key).size(t.font_small).color(t.text_dim));
                    ui.label(egui::RichText::new(&attr.value).size(t.font_small).color(t.text));
                });
            }
        });
}

fn apply_ui_actions(app: &mut SolveApp, ui: &egui::Ui, actions: UiActions) {
    if actions.apply_config {
        clear_scene(app);
        app.e3d.apply_config_and_reload();
    }
    if actions.refresh_roots {
        clear_scene(app);
        app.e3d.header_action("refresh");
    }
    if actions.run_search {
        app.e3d.request_search();
    }
    if actions.clear_search {
        app.e3d.clear_search();
    }
    if let Some(refno) = actions.locate_query.or(actions.locate_node) {
        app.e3d.request_locate(refno);
    }
    if actions.cancel_load {
        app.e3d.cancel_load();
    }
    if actions.dismiss_error {
        app.e3d.last_error = None;
    }
    if let Some(refno) = actions.toggle_expand {
        let now_open = app.e3d.tree.toggle_expanded(refno);
        if now_open
            && !app.e3d.tree.has_loaded_children(refno)
            && !app.e3d.tree.loading.contains(&refno)
            && let Some(bridge) = app.e3d.bridge.as_mut()
        {
            app.e3d.tree.begin_children(refno);
            bridge.request_children(refno);
        }
    }
    if let Some(refno) = actions.select {
        select_node(app, refno);
    }
    if let Some(refno) = actions.toggle_eye {
        toggle_eye(app, refno);
    }
    if let Some(refno) = actions.load {
        app.e3d.request_load(refno);
    }
    if let Some(refno) = actions.focus {
        focus_node(app, refno);
        ui.ctx().request_repaint();
    }
    if let Some((at, refno)) = actions.context_menu {
        select_node(app, refno);
        crate::context_menu::open_for(app, at, crate::context_menu::Target::E3dNode { refno: refno.0 });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::e3d_bridge::{E3dAttrEntry, E3dLoadResult};
    use solidcraft_engine::doc::MeshData;
    use std::collections::VecDeque;
    use std::sync::{Arc as StdArc, atomic::{AtomicUsize, Ordering}};

    fn dto(db: u32, elno: u32, name: &str, noun: &str, owner: Option<E3dRefNo>, has_children: bool) -> E3dNodeDto {
        let refno = E3dRefNo::from_parts(db, elno);
        E3dNodeDto {
            refno,
            refno_text: refno.format_slash(),
            name: name.into(),
            noun: noun.into(),
            owner,
            has_children,
            world_bbox: Some([0.0, 0.0, 0.0, 100.0, 100.0, 100.0]),
        }
    }

    fn box_mesh_data(name: &str, min: [f64; 3], max: [f64; 3]) -> MeshData {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let positions: StdArc<[f64]> = vec![
            x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0,
            x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1,
        ]
        .into();
        let triangles: StdArc<[u32]> = vec![
            0, 2, 1, 0, 3, 2,
            4, 5, 6, 4, 6, 7,
            0, 1, 5, 0, 5, 4,
            1, 2, 6, 1, 6, 5,
            2, 3, 7, 2, 7, 6,
            3, 0, 4, 3, 4, 7,
        ]
        .into();
        MeshData {
            name: name.into(),
            positions,
            triangles,
            corner_normals: StdArc::from([]),
            color: None,
        }
    }

    struct MockBridge {
        status: E3dSourceStatus,
        config: E3dConfigSnapshot,
        read_replies: VecDeque<E3dReadReply>,
        load_events: VecDeque<E3dLoadEvent>,
        requested_roots: usize,
        requested_children: Vec<E3dRefNo>,
        requested_attributes: Vec<E3dRefNo>,
        requested_locates: Vec<E3dRefNo>,
        requested_loads: Vec<(E3dRefNo, E3dBackendKind)>,
        cancelled: usize,
        cleared_count: StdArc<AtomicUsize>,
    }

    impl Default for MockBridge {
        fn default() -> Self {
            Self {
                status: E3dSourceStatus {
                    connected: true,
                    db_path: "/tmp/db".into(),
                    schema_path: "/tmp/attlib.dat".into(),
                    mdb: "ALL".into(),
                    summary: "test mdb".into(),
                    last_error: None,
                },
                config: E3dConfigSnapshot {
                    db_path: "/tmp/db".into(),
                    schema_path: "/tmp/attlib.dat".into(),
                    mdb: "ALL".into(),
                },
                read_replies: VecDeque::new(),
                load_events: VecDeque::new(),
                requested_roots: 0,
                requested_children: Vec::new(),
                requested_attributes: Vec::new(),
                requested_locates: Vec::new(),
                requested_loads: Vec::new(),
                cancelled: 0,
                cleared_count: StdArc::new(AtomicUsize::new(0)),
            }
        }
    }

    impl E3dBrowserBridge for MockBridge {
        fn status(&self) -> E3dSourceStatus {
            self.status.clone()
        }
        fn config(&self) -> E3dConfigSnapshot {
            self.config.clone()
        }
        fn apply_config(&mut self, config: E3dConfigSnapshot) {
            self.config = config;
        }
        fn request_roots(&mut self) {
            self.requested_roots += 1;
        }
        fn request_children(&mut self, parent: E3dRefNo) {
            self.requested_children.push(parent);
        }
        fn request_attributes(&mut self, refno: E3dRefNo) {
            self.requested_attributes.push(refno);
        }
        fn request_search(&mut self, _query: String, _limit: usize) {}
        fn request_locate(&mut self, refno: E3dRefNo) {
            self.requested_locates.push(refno);
        }
        fn request_load(&mut self, refno: E3dRefNo, backend: E3dBackendKind) {
            self.requested_loads.push((refno, backend));
        }
        fn cancel_load(&mut self) {
            self.cancelled += 1;
        }
        fn poll_read(&mut self) -> Option<E3dReadReply> {
            self.read_replies.pop_front()
        }
        fn poll_load(&mut self) -> Option<E3dLoadEvent> {
            self.load_events.pop_front()
        }
        fn on_scene_cleared(&mut self) {
            self.cleared_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn refno_formats_and_parses_slash_underscore_and_raw() {
        let r = E3dRefNo::from_parts(24381, 42);
        assert_eq!(r.dbnum(), 24381);
        assert_eq!(r.elno(), 42);
        assert_eq!(r.format_slash(), "24381/42");
        assert_eq!(r.format_underscore(), "24381_42");
        assert_eq!(E3dRefNo::parse_text("24381/42").unwrap(), r);
        assert_eq!(E3dRefNo::parse_text("=24381_42").unwrap(), r);
        assert_eq!(E3dRefNo::parse_text(&r.0.to_string()).unwrap(), r);
        assert!(E3dRefNo::parse_text("   ").is_err());
    }

    #[test]
    fn tree_model_dfs_flattening_and_locate_chain_work() {
        let mut tree = E3dTreeModel::default();
        let site = dto(1, 1, "SITE-A", "SITE", None, true);
        let zone = dto(1, 2, "ZONE-A", "ZONE", Some(site.refno), true);
        let pipe = dto(1, 3, "PIPE-100", "PIPE", Some(zone.refno), false);

        tree.set_roots(vec![site.clone()]);
        assert_eq!(tree.visible_rows(), &[VisibleRow { refno: site.refno, depth: 0 }]);

        assert!(tree.toggle_expanded(site.refno));
        tree.set_children(site.refno, vec![zone.clone()]);
        assert_eq!(
            tree.visible_rows(),
            &[VisibleRow { refno: site.refno, depth: 0 }, VisibleRow { refno: zone.refno, depth: 1 }]
        );

        let located = tree.apply_locate_chain(&[site.clone(), zone.clone(), pipe.clone()]);
        assert_eq!(located, Some(pipe.refno));
        assert!(tree.is_expanded(site.refno));
        assert!(tree.is_expanded(zone.refno));
        assert_eq!(
            tree.visible_rows(),
            &[
                VisibleRow { refno: site.refno, depth: 0 },
                VisibleRow { refno: zone.refno, depth: 1 },
                VisibleRow { refno: pipe.refno, depth: 2 },
            ]
        );

        tree.clear();
        assert!(tree.visible_rows().is_empty());
        assert!(tree.nodes.is_empty());
    }

    #[test]
    fn tree_model_eye_state_derives_all_four_states() {
        let mut tree = E3dTreeModel::default();
        let mut scene = E3dSceneRegistry::default();
        let zone = dto(1, 10, "ZONE", "ZONE", None, true);
        let p1 = dto(1, 11, "P1", "PIPE", Some(zone.refno), false);
        let p2 = dto(1, 12, "P2", "PIPE", Some(zone.refno), false);
        tree.set_roots(vec![zone.clone()]);
        tree.set_children(zone.refno, vec![p1.clone(), p2.clone()]);

        assert_eq!(tree.eye_state(zone.refno, &scene, |_| false), E3dEyeState::Unloaded);

        scene.register_loaded(p1.refno, E3dBackendKind::ManifoldMesh, vec![101], vec!["b1".into()]);
        assert_eq!(tree.eye_state(p1.refno, &scene, |_| false), E3dEyeState::Shown);
        assert_eq!(tree.eye_state(p2.refno, &scene, |_| false), E3dEyeState::Unloaded);
        assert_eq!(tree.eye_state(zone.refno, &scene, |_| false), E3dEyeState::Partial);

        scene.register_loaded(p2.refno, E3dBackendKind::ManifoldMesh, vec![102], vec!["b2".into()]);
        assert_eq!(tree.eye_state(zone.refno, &scene, |_| false), E3dEyeState::Shown);

        assert_eq!(tree.eye_state(p1.refno, &scene, |fid| fid == 101), E3dEyeState::Hidden);
        assert_eq!(tree.eye_state(zone.refno, &scene, |fid| fid == 101), E3dEyeState::Partial);

        assert_eq!(tree.eye_state(zone.refno, &scene, |_| true), E3dEyeState::Hidden);
    }

    #[test]
    fn state_handles_source_switch_replies_and_without_bridge_fallback() {
        let mut no_bridge_app = SolveApp::new(solidcraft_engine::Session::default(), Default::default());
        assert!(!no_bridge_app.e3d.is_available());
        crate::panel_runtime::ensure_production(&mut no_bridge_app).unwrap();
        let runtime = no_bridge_app.panel_runtime().unwrap();
        assert!(!runtime.layout().layout().sections.iter().any(|s| s.active.0 == "e3d-browser"));

        let root = dto(2, 1, "SITE-X", "SITE", None, true);
        let child = dto(2, 2, "EQUI-1", "EQUI", Some(root.refno), false);
        let mut bridge = MockBridge::default();
        bridge.read_replies.push_back(E3dReadReply::Roots(Ok(vec![root.clone()])));
        bridge.read_replies.push_back(E3dReadReply::Children {
            parent: root.refno,
            result: Ok(vec![child.clone()]),
        });
        bridge.read_replies.push_back(E3dReadReply::Attributes {
            refno: child.refno,
            result: Ok(E3dNodeDetail {
                node: child.clone(),
                attributes: vec![E3dAttrEntry {
                    key: "NAME".into(),
                    value: "/EQUI-1".into(),
                }],
            }),
        });
        bridge.load_events.push_back(E3dLoadEvent::Completed(E3dLoadResult {
            root: child.refno,
            backend: E3dBackendKind::ManifoldMesh,
            geometries: Vec::new(),
            errors: Vec::new(),
        }));

        let services = crate::Services { e3d_bridge: Some(Box::new(bridge)), ..Default::default() };
        let mut app = SolveApp::new(solidcraft_engine::Session::default(), services);
        assert!(app.e3d.is_available());
        select_node(&mut app, child.refno);
        assert!(app.e3d.drain_replies());
        assert_eq!(app.e3d.tree.roots, vec![root.refno]);
        assert_eq!(app.e3d.detail.as_ref().map(|d| d.attributes.len()), Some(1));

        app.e3d.apply_config_and_reload();
        assert!(app.e3d.tree.roots.is_empty());
        assert!(app.e3d.selected.is_none());
        assert!(app.e3d.detail.is_none());
        assert!(app.e3d.tree.roots_loading);
    }

    #[test]
    fn shared_content_renders_with_mock_bridge_and_context_menu_works() {
        let root = dto(3, 10, "SITE-R", "SITE", None, true);
        let mut bridge = MockBridge::default();
        bridge.read_replies.push_back(E3dReadReply::Roots(Ok(vec![root.clone()])));

        let services = crate::Services { e3d_bridge: Some(Box::new(bridge)), ..Default::default() };
        let mut app = SolveApp::new(solidcraft_engine::Session::default(), services);
        app.e3d.drain_replies();
        select_node(&mut app, root.refno);

        let ctx = crate::fonts::test_context();
        let rect = egui::Rect::from_min_size(Pos2::ZERO, vec2(320.0, 640.0));
        let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(rect), ..Default::default() }, |ui| {
            shared_content(&mut app, ui);
        });
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();

        assert_eq!(node_eye_state(&app, root.refno), E3dEyeState::Unloaded);
        toggle_eye(&mut app, root.refno);
        assert!(app.e3d.load_progress.is_some());
        app.e3d.scene.register_loaded(root.refno, E3dBackendKind::ManifoldMesh, vec![7], Vec::new());
        assert_eq!(node_eye_state(&app, root.refno), E3dEyeState::Shown);
        toggle_eye(&mut app, root.refno);
        assert_eq!(node_eye_state(&app, root.refno), E3dEyeState::Hidden);
        toggle_eye(&mut app, root.refno);
        assert_eq!(node_eye_state(&app, root.refno), E3dEyeState::Shown);

        let target = crate::context_menu::Target::E3dNode { refno: root.refno.0 };
        assert!(crate::context_menu::check_target(&app, &target).is_ok());
        let menu_items = crate::context_menu::items(&app, &target);
        let copy_item = menu_items.iter().find(|it| it.id == "ui.e3dCopyRefno").unwrap();
        crate::context_menu::run_item(&mut app, copy_item, Pos2::ZERO);
        assert_eq!(app.clipboard_text.as_deref(), Some("3/10"));
        let unload_item = menu_items.iter().find(|it| it.id == "ui.e3dUnload").unwrap();
        crate::context_menu::run_item(&mut app, unload_item, Pos2::ZERO);
        assert!(!app.e3d.scene.is_loaded(root.refno));
    }

    #[test]
    fn mesh_batch_injection_and_idempotent_reload_update_session_and_registry() {
        let root = dto(10, 1, "ZONE-M", "ZONE", None, true);
        let n1 = dto(10, 2, "PIPE-A", "PIPE", Some(root.refno), false);
        let n2 = dto(10, 3, "PIPE-B", "PIPE", Some(root.refno), false);

        let mut bridge = MockBridge::default();
        bridge.read_replies.push_back(E3dReadReply::Roots(Ok(vec![root.clone()])));
        bridge.read_replies.push_back(E3dReadReply::Children {
            parent: root.refno,
            result: Ok(vec![n1.clone(), n2.clone()]),
        });
        bridge.load_events.push_back(E3dLoadEvent::Completed(E3dLoadResult {
            root: root.refno,
            backend: E3dBackendKind::ManifoldMesh,
            geometries: vec![
                E3dNodeGeometry {
                    refno: n1.refno,
                    name: n1.name.clone(),
                    noun: n1.noun.clone(),
                    color_rgba: Some([220, 40, 30, 255]),
                    payload: E3dGeomPayload::Mesh(vec![box_mesh_data("seg1", [0.0, 0.0, 0.0], [100.0, 100.0, 100.0])]),
                },
                E3dNodeGeometry {
                    refno: n2.refno,
                    name: n2.name.clone(),
                    noun: n2.noun.clone(),
                    color_rgba: None,
                    payload: E3dGeomPayload::Mesh(vec![box_mesh_data("seg2", [200.0, 0.0, 0.0], [300.0, 100.0, 100.0])]),
                },
            ],
            errors: Vec::new(),
        }));

        let services = crate::Services { e3d_bridge: Some(Box::new(bridge)), ..Default::default() };
        let mut app = SolveApp::new(solidcraft_engine::Session::default(), services);
        app.preferences.look_at_anim = false;
        let ctx = crate::fonts::test_context();

        tick(&mut app, &ctx);

        let world = app.session.world_state().unwrap();
        assert_eq!(app.session.doc.features.len(), 2, "two MeshImport features created");
        assert_eq!(world.bodies.len(), 2, "two mesh bodies evaluated");
        assert!(app.e3d.scene.is_loaded(n1.refno));
        assert!(app.e3d.scene.is_loaded(n2.refno));

        let b1 = app.e3d.scene.body_names(n1.refno).to_vec();
        let b2 = app.e3d.scene.body_names(n2.refno).to_vec();
        assert_eq!(b1.len(), 1);
        assert_eq!(b2.len(), 1);
        assert_eq!(app.e3d.scene.refno_for_body(&b1[0]), Some(n1.refno));
        assert_eq!(app.e3d.scene.refno_for_body(&b2[0]), Some(n2.refno));
        assert_eq!(app.session.doc.appearances.bodies.get(&b1[0]).map(|l| l.color), Some([220, 40, 30]));
        assert!((app.cam.target.x - 150.0).abs() < 1e-3, "camera auto-framed combined batch center");

        let old_n1_fid = app.e3d.scene.feature_ids(n1.refno)[0];
        let reload_result = E3dLoadResult {
            root: n1.refno,
            backend: E3dBackendKind::ManifoldMesh,
            geometries: vec![E3dNodeGeometry {
                refno: n1.refno,
                name: n1.name.clone(),
                noun: n1.noun.clone(),
                color_rgba: Some([10, 180, 90, 255]),
                payload: E3dGeomPayload::Mesh(vec![box_mesh_data("seg1", [500.0, 0.0, 0.0], [600.0, 100.0, 100.0])]),
            }],
            errors: Vec::new(),
        };
        assert!(ingest_load_result(&mut app, reload_result));

        let world_after = app.session.world_state().unwrap();
        assert_eq!(app.session.doc.features.len(), 2, "idempotent reload replaces feature count cleanly");
        assert_eq!(world_after.bodies.len(), 2, "idempotent reload keeps body count unchanged");
        let new_n1_fid = app.e3d.scene.feature_ids(n1.refno)[0];
        assert_ne!(new_n1_fid, old_n1_fid);
        let new_b1 = &app.e3d.scene.body_names(n1.refno)[0];
        assert_eq!(app.e3d.scene.refno_for_body(new_b1), Some(n1.refno));
        let reloaded_bounds = world_after.body(new_b1).unwrap().mesh_bounds();
        assert!((reloaded_bounds.min.x - 500.0).abs() < 1e-6);
        assert!((reloaded_bounds.max.x - 600.0).abs() < 1e-6);
        assert_eq!(app.session.doc.appearances.bodies.get(new_b1).map(|l| l.color), Some([10, 180, 90]));
    }

    #[test]
    fn brep_import_records_injects_solid_body_into_session() {
        let solid = solidcraft_kernel::box_solid([0.0, 0.0, 0.0].into(), [40.0, 20.0, 10.0].into()).unwrap();
        let (shared, _) = solidcraft_kernel::records_from_bodies(
            "EQUI-BREP",
            &[solidcraft_kernel::NativeRecordBody { name: "Vessel".into(), body: &solid }],
        )
        .unwrap();
        let mut records = (*shared).clone();
        records.native = false;

        let node = dto(11, 5, "VESSEL-1", "EQUI", None, false);
        let mut bridge = MockBridge::default();
        bridge.read_replies.push_back(E3dReadReply::Roots(Ok(vec![node.clone()])));
        bridge.load_events.push_back(E3dLoadEvent::Completed(E3dLoadResult {
            root: node.refno,
            backend: E3dBackendKind::SolidcoreBrep,
            geometries: vec![E3dNodeGeometry {
                refno: node.refno,
                name: node.name.clone(),
                noun: node.noun.clone(),
                color_rgba: Some([80, 140, 210, 255]),
                payload: E3dGeomPayload::Brep(records),
            }],
            errors: Vec::new(),
        }));

        let services = crate::Services { e3d_bridge: Some(Box::new(bridge)), ..Default::default() };
        let mut app = SolveApp::new(solidcraft_engine::Session::default(), services);
        let ctx = crate::fonts::test_context();

        tick(&mut app, &ctx);

        let world = app.session.world_state().unwrap();
        assert_eq!(app.session.doc.features.len(), 1);
        assert!(matches!(app.session.doc.features[0].kind, FeatureKind::Import { records: Some(_), .. }));
        assert_eq!(world.bodies.len(), 1);
        assert!(!world.bodies[0].body.is_mesh(), "SolidcoreBrep should evaluate to an exact B-rep solid");
        let bodies = app.e3d.scene.body_names(node.refno);
        assert_eq!(bodies, &[world.bodies[0].name.clone()]);
        assert_eq!(app.e3d.scene.loaded_nodes.get(&node.refno), Some(&E3dBackendKind::SolidcoreBrep));
    }

    #[test]
    fn four_state_eye_syncs_hidden_bodies_via_browser_visibility() {
        let zone = dto(12, 1, "ZONE-V", "ZONE", None, true);
        let p1 = dto(12, 2, "P1", "PIPE", Some(zone.refno), false);
        let p2 = dto(12, 3, "P2", "PIPE", Some(zone.refno), false);

        let mut bridge = MockBridge::default();
        bridge.read_replies.push_back(E3dReadReply::Roots(Ok(vec![zone.clone()])));
        bridge.read_replies.push_back(E3dReadReply::Children {
            parent: zone.refno,
            result: Ok(vec![p1.clone(), p2.clone()]),
        });
        bridge.load_events.push_back(E3dLoadEvent::Completed(E3dLoadResult {
            root: zone.refno,
            backend: E3dBackendKind::ManifoldMesh,
            geometries: vec![
                E3dNodeGeometry {
                    refno: p1.refno,
                    name: p1.name.clone(),
                    noun: p1.noun.clone(),
                    color_rgba: None,
                    payload: E3dGeomPayload::Mesh(vec![box_mesh_data("m1", [0.0, 0.0, 0.0], [10.0, 10.0, 10.0])]),
                },
                E3dNodeGeometry {
                    refno: p2.refno,
                    name: p2.name.clone(),
                    noun: p2.noun.clone(),
                    color_rgba: None,
                    payload: E3dGeomPayload::Mesh(vec![box_mesh_data("m2", [20.0, 0.0, 0.0], [30.0, 10.0, 10.0])]),
                },
            ],
            errors: Vec::new(),
        }));

        let services = crate::Services { e3d_bridge: Some(Box::new(bridge)), ..Default::default() };
        let mut app = SolveApp::new(solidcraft_engine::Session::default(), services);
        let ctx = crate::fonts::test_context();

        tick(&mut app, &ctx);

        let b1 = app.e3d.scene.body_names(p1.refno)[0].clone();
        let b2 = app.e3d.scene.body_names(p2.refno)[0].clone();
        assert_eq!(node_eye_state(&app, zone.refno), E3dEyeState::Shown);
        assert!(app.session.visibility.hidden_bodies.is_empty());

        toggle_eye(&mut app, p1.refno);
        assert_eq!(node_eye_state(&app, p1.refno), E3dEyeState::Hidden);
        assert_eq!(node_eye_state(&app, p2.refno), E3dEyeState::Shown);
        assert_eq!(node_eye_state(&app, zone.refno), E3dEyeState::Partial);
        assert_eq!(app.session.visibility.hidden_bodies, vec![b1.clone()]);

        toggle_eye(&mut app, zone.refno);
        assert_eq!(node_eye_state(&app, zone.refno), E3dEyeState::Shown);
        assert!(app.session.visibility.hidden_bodies.is_empty());

        toggle_eye(&mut app, zone.refno);
        assert_eq!(node_eye_state(&app, zone.refno), E3dEyeState::Hidden);
        assert!(app.session.visibility.hidden_bodies.contains(&b1));
        assert!(app.session.visibility.hidden_bodies.contains(&b2));

        toggle_eye(&mut app, zone.refno);
        assert_eq!(node_eye_state(&app, zone.refno), E3dEyeState::Shown);
        assert!(app.session.visibility.hidden_bodies.is_empty());
    }

    #[test]
    fn bidirectional_selection_focus_and_unload_cleanup_with_on_scene_cleared() {
        let root = dto(13, 1, "SITE-S", "SITE", None, true);
        let n1 = dto(13, 2, "PUMP-1", "EQUI", Some(root.refno), false);
        let n2 = dto(13, 3, "PUMP-2", "EQUI", Some(root.refno), false);
        let n3_unloaded = E3dNodeDto {
            world_bbox: Some([2000.0, 2000.0, 2000.0, 2100.0, 2100.0, 2100.0]),
            ..dto(13, 4, "PUMP-3", "EQUI", Some(root.refno), false)
        };

        let mut bridge = MockBridge::default();
        let cleared_count = StdArc::clone(&bridge.cleared_count);
        bridge.read_replies.push_back(E3dReadReply::Roots(Ok(vec![root.clone()])));
        bridge.read_replies.push_back(E3dReadReply::Children {
            parent: root.refno,
            result: Ok(vec![n1.clone(), n2.clone(), n3_unloaded.clone()]),
        });
        bridge.load_events.push_back(E3dLoadEvent::Completed(E3dLoadResult {
            root: root.refno,
            backend: E3dBackendKind::ManifoldMesh,
            geometries: vec![
                E3dNodeGeometry {
                    refno: n1.refno,
                    name: n1.name.clone(),
                    noun: n1.noun.clone(),
                    color_rgba: Some([100, 110, 120, 255]),
                    payload: E3dGeomPayload::Mesh(vec![box_mesh_data("m1", [0.0, 0.0, 0.0], [20.0, 20.0, 20.0])]),
                },
                E3dNodeGeometry {
                    refno: n2.refno,
                    name: n2.name.clone(),
                    noun: n2.noun.clone(),
                    color_rgba: Some([200, 210, 220, 255]),
                    payload: E3dGeomPayload::Mesh(vec![box_mesh_data("m2", [1000.0, 1000.0, 1000.0], [1040.0, 1040.0, 1040.0])]),
                },
            ],
            errors: Vec::new(),
        }));

        let services = crate::Services { e3d_bridge: Some(Box::new(bridge)), ..Default::default() };
        let mut app = SolveApp::new(solidcraft_engine::Session::default(), services);
        app.preferences.look_at_anim = false;
        let ctx = crate::fonts::test_context();

        tick(&mut app, &ctx);

        let b1 = app.e3d.scene.body_names(n1.refno)[0].clone();
        let b2 = app.e3d.scene.body_names(n2.refno)[0].clone();

        select_node(&mut app, n1.refno);
        assert_eq!(app.e3d.selected, Some(n1.refno));
        assert_eq!(app.session.selection, vec![Sel::Body { name: b1.clone() }]);
        tick(&mut app, &ctx);
        assert_eq!(app.e3d.selected, Some(n1.refno), "tree selection does not retrigger loop");

        app.e3d.tree.collapse(root.refno);
        assert!(!app.e3d.tree.is_expanded(root.refno));
        app.session.execute("select.set", &json!({ "items": [{ "type": "body", "name": b2 }] })).unwrap();
        tick(&mut app, &ctx);
        assert_eq!(app.e3d.selected, Some(n2.refno), "viewport selection highlights E3D tree node");
        assert!(app.e3d.tree.is_expanded(root.refno), "ancestors expand automatically on viewport selection");
        assert_eq!(app.e3d.pending_scroll_to, Some(n2.refno));

        focus_node(&mut app, n2.refno);
        assert!((app.cam.target.x - 1020.0).abs() < 1e-3);
        assert!((app.cam.target.y - 1020.0).abs() < 1e-3);
        assert!((app.cam.target.z - 1020.0).abs() < 1e-3);

        focus_node(&mut app, n3_unloaded.refno);
        assert!((app.cam.target.x - 2050.0).abs() < 1e-3);

        unload_node(&mut app, n1.refno);
        assert!(!app.e3d.scene.is_loaded(n1.refno));
        assert!(app.e3d.scene.is_loaded(n2.refno));
        assert_eq!(app.session.doc.features.len(), 1);
        assert_eq!(cleared_count.load(Ordering::Relaxed), 0);

        unload_node(&mut app, n2.refno);
        assert!(app.e3d.scene.loaded_nodes.is_empty());
        assert!(app.session.doc.features.is_empty());
        assert!(app.session.world_state().unwrap().bodies.is_empty());
        assert!(app.session.doc.appearances.bodies.is_empty());
        assert!(app.session.selection.is_empty());
        assert_eq!(cleared_count.load(Ordering::Relaxed), 1);
    }
}
