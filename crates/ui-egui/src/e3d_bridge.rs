//! Bridge contract between SolidCraft UI (`crates/ui-egui`) and an external E3D data/geometry source.
//!
//! This module intentionally contains zero `e3d-io` or `e3d-model` dependencies so `solidcraft-ui-egui`
//! stays portable and builds on `wasm32`.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use solidcraft_engine::doc::MeshData;
use solidcraft_engine::kernel::ImportRecords;

/// Packed 64-bit E3D reference number (`(dbnum << 32) | elno`).
#[derive(Hash, Eq, PartialEq, Copy, Clone, Debug, Ord, PartialOrd, Serialize, Deserialize)]
pub struct E3dRefNo(pub u64);

impl E3dRefNo {
    /// Construct a packed reference number from database number and element number.
    pub const fn from_parts(dbnum: u32, elno: u32) -> Self {
        Self(((dbnum as u64) << 32) | (elno as u64))
    }

    /// Database number (upper 32 bits).
    pub const fn dbnum(self) -> u32 {
        (self.0 >> 32) as u32
    }

    /// Element number (lower 32 bits).
    pub const fn elno(self) -> u32 {
        (self.0 & 0xffff_ffff) as u32
    }

    /// Format as canonical E3D slash text (`"<dbnum>/<elno>"`).
    pub fn format_slash(self) -> String {
        format!("{}/{}", self.dbnum(), self.elno())
    }

    /// Format as underscore text (`"<dbnum>_<elno>"`).
    pub fn format_underscore(self) -> String {
        format!("{}_{}", self.dbnum(), self.elno())
    }

    /// Parse `"dbnum/elno"`, `"dbnum_elno"`, or raw 64-bit decimal integer text.
    pub fn parse_text(input: &str) -> Result<Self, String> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err("empty E3D RefNo".into());
        }
        let cleaned = trimmed.strip_prefix('=').unwrap_or(trimmed).trim();
        for sep in ['/', '_'] {
            if let Some((left, right)) = cleaned.split_once(sep) {
                let dbnum: u32 = left.trim().parse().map_err(|e| format!("invalid E3D dbnum `{left}`: {e}"))?;
                let elno: u32 = right.trim().parse().map_err(|e| format!("invalid E3D elno `{right}`: {e}"))?;
                return Ok(Self::from_parts(dbnum, elno));
            }
        }
        let raw: u64 = cleaned.parse().map_err(|e| format!("invalid E3D RefNo `{cleaned}`: {e}"))?;
        Ok(Self(raw))
    }
}

impl fmt::Display for E3dRefNo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.dbnum(), self.elno())
    }
}

impl FromStr for E3dRefNo {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_text(s)
    }
}

/// Geometry generation backend selectable in the E3D browser.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum E3dBackendKind {
    #[default]
    ManifoldMesh,
    SolidcoreBrep,
}

impl E3dBackendKind {
    pub const ALL: [Self; 2] = [Self::ManifoldMesh, Self::SolidcoreBrep];

    pub const fn label_key(self) -> &'static str {
        match self {
            Self::ManifoldMesh => "e3d.backend_manifold",
            Self::SolidcoreBrep => "e3d.backend_brep",
        }
    }
}

/// Lightweight node metadata transferred across the bridge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct E3dNodeDto {
    pub refno: E3dRefNo,
    pub refno_text: String,
    pub name: String,
    pub noun: String,
    pub owner: Option<E3dRefNo>,
    pub has_children: bool,
    pub world_bbox: Option<[f64; 6]>,
}

/// Single attribute key-value pair for the inspector.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct E3dAttrEntry {
    pub key: String,
    pub value: String,
}

/// Detailed node payload with attributes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct E3dNodeDetail {
    pub node: E3dNodeDto,
    pub attributes: Vec<E3dAttrEntry>,
}

/// Editable source configuration snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct E3dConfigSnapshot {
    pub db_path: String,
    pub schema_path: String,
    pub mdb: String,
}

/// Connection/source status snapshot reported by the bridge.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct E3dSourceStatus {
    pub connected: bool,
    pub db_path: String,
    pub schema_path: String,
    pub mdb: String,
    pub summary: String,
    pub last_error: Option<String>,
}

/// Geometry payload for one loaded E3D node.
#[derive(Clone, Debug)]
pub enum E3dGeomPayload {
    Mesh(Vec<MeshData>),
    Brep(ImportRecords),
}

/// One loaded node's geometry ready for scene ingestion.
#[derive(Clone, Debug)]
pub struct E3dNodeGeometry {
    pub refno: E3dRefNo,
    pub name: String,
    pub noun: String,
    pub color_rgba: Option<[u8; 4]>,
    pub payload: E3dGeomPayload,
}

/// Result of loading a subtree or node.
#[derive(Clone, Debug)]
pub struct E3dLoadResult {
    pub root: E3dRefNo,
    pub backend: E3dBackendKind,
    pub geometries: Vec<E3dNodeGeometry>,
    pub errors: Vec<String>,
}

/// Progress snapshot emitted while a load task runs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct E3dLoadProgress {
    pub root: Option<E3dRefNo>,
    pub completed: usize,
    pub total: usize,
    pub current_refno: Option<E3dRefNo>,
    pub current_label: String,
    pub finished: bool,
    pub cancelled: bool,
}

/// Asynchronous reply from read/metadata bridge requests.
#[derive(Clone, Debug)]
pub enum E3dReadReply {
    Status(E3dSourceStatus),
    ConfigApplied { status: E3dSourceStatus, error: Option<String> },
    Roots(Result<Vec<E3dNodeDto>, String>),
    Children { parent: E3dRefNo, result: Result<Vec<E3dNodeDto>, String> },
    Attributes { refno: E3dRefNo, result: Result<E3dNodeDetail, String> },
    Search { query: String, result: Result<Vec<E3dNodeDto>, String> },
    Locate { refno: E3dRefNo, result: Result<Vec<E3dNodeDto>, String> },
}

/// Asynchronous reply from geometry loading bridge requests.
#[derive(Clone, Debug)]
pub enum E3dLoadEvent {
    Progress(E3dLoadProgress),
    Completed(E3dLoadResult),
    Failed { root: E3dRefNo, error: String },
}

/// Host-injected bridge driving E3D hierarchy reads and geometry loading off the UI thread.
pub trait E3dBrowserBridge: Send {
    fn status(&self) -> E3dSourceStatus;
    fn config(&self) -> E3dConfigSnapshot;
    fn apply_config(&mut self, config: E3dConfigSnapshot);
    fn request_roots(&mut self);
    fn request_children(&mut self, parent: E3dRefNo);
    fn request_attributes(&mut self, refno: E3dRefNo);
    fn request_search(&mut self, query: String, limit: usize);
    fn request_locate(&mut self, refno: E3dRefNo);
    fn request_load(&mut self, refno: E3dRefNo, backend: E3dBackendKind);
    fn cancel_load(&mut self);
    fn poll_read(&mut self) -> Option<E3dReadReply>;
    fn poll_load(&mut self) -> Option<E3dLoadEvent>;
    /// Called after all E3D nodes have been unloaded from the scene so the bridge can reset cached scene state.
    fn on_scene_cleared(&mut self) {}
}
