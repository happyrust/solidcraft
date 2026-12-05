use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use solidcraft_ui_egui::e3d_bridge::E3dConfigSnapshot;

const CONFIG_FILE_NAME: &str = "e3d_browser.ron";
const DEFAULT_MDB: &str = "/ALL";

/// Persisted configuration for the native E3D database browser.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct E3dAppConfig {
    pub db_path: String,
    pub schema_path: String,
    pub mdb: String,
}

impl E3dAppConfig {
    pub fn to_snapshot(&self) -> E3dConfigSnapshot {
        E3dConfigSnapshot {
            db_path: self.db_path.clone(),
            schema_path: self.schema_path.clone(),
            mdb: self.mdb.clone(),
        }
    }

    pub fn from_snapshot(snapshot: &E3dConfigSnapshot) -> Self {
        Self {
            db_path: snapshot.db_path.trim().to_owned(),
            schema_path: snapshot.schema_path.trim().to_owned(),
            mdb: snapshot.mdb.trim().to_owned(),
        }
    }

    pub fn is_empty_paths(&self) -> bool {
        self.db_path.trim().is_empty() && self.schema_path.trim().is_empty()
    }
}

pub fn config_file_path(settings_dir: &Path) -> PathBuf {
    settings_dir.join(CONFIG_FILE_NAME)
}

pub fn load_config_file(path: &Path) -> Result<Option<E3dAppConfig>, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("read {}: {err}", path.display())),
    };
    if text.trim().is_empty() {
        return Ok(None);
    }
    let parsed: E3dAppConfig =
        ron::from_str(&text).map_err(|err| format!("parse {}: {err}", path.display()))?;
    Ok(Some(parsed))
}

pub fn save_config_file(path: &Path, config: &E3dAppConfig) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|err| format!("create {}: {err}", parent.display()))?;
    }
    let pretty = ron::ser::PrettyConfig::default();
    let encoded = ron::ser::to_string_pretty(config, pretty)
        .map_err(|err| format!("serialize E3D config: {err}"))?;
    std::fs::write(path, encoded).map_err(|err| format!("write {}: {err}", path.display()))
}

/// Loads `settings_dir/e3d_browser.ron`, falling back to detected local dev paths when absent.
pub fn load_or_detect(settings_dir: Option<&Path>) -> E3dAppConfig {
    load_or_detect_with(settings_dir, detect_default_config)
}

fn load_or_detect_with(
    settings_dir: Option<&Path>,
    detector: impl FnOnce() -> E3dAppConfig,
) -> E3dAppConfig {
    if let Some(dir) = settings_dir {
        let path = config_file_path(dir);
        match load_config_file(&path) {
            Ok(Some(cfg)) if !cfg.is_empty_paths() => return cfg,
            Ok(Some(_)) | Ok(None) => {}
            Err(err) => {
                log::warn!("e3d config fallback after read error: {err}");
            }
        }
    }
    detector()
}

pub fn save_to_settings_dir(
    settings_dir: Option<&Path>,
    config: &E3dAppConfig,
) -> Result<(), String> {
    let Some(dir) = settings_dir else {
        return Ok(());
    };
    save_config_file(&config_file_path(dir), config)
}

pub fn detect_default_config() -> E3dAppConfig {
    let mut schema_candidates: Vec<PathBuf> = Vec::new();
    if let Some(env_schema) = std::env::var_os("E3D_SCHEMA_DIR").filter(|v| !v.is_empty()) {
        schema_candidates.push(PathBuf::from(env_schema));
    }
    schema_candidates.push(PathBuf::from(
        "/Users/dongpengcheng/work/plant-code/e3d-io/schema/e3d31",
    ));
    if let Ok(rel_schema) = std::fs::canonicalize(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../e3d-io/schema/e3d31"),
    ) {
        schema_candidates.push(rel_schema);
    }

    let mut db_candidates: Vec<PathBuf> = Vec::new();
    if let Some(env_db) = std::env::var_os("E3D_DB_DIR").filter(|v| !v.is_empty()) {
        db_candidates.push(PathBuf::from(env_db));
    }
    db_candidates.push(PathBuf::from(
        "/Users/dongpengcheng/mnt/e3d31/AvevaPlantSample/aps000",
    ));
    db_candidates.push(PathBuf::from(
        "/Users/dongpengcheng/mnt/e3d31-cache/AvevaPlantSample/aps000",
    ));
    db_candidates.push(PathBuf::from(
        "/Users/dongpengcheng/mnt/e3dproj-cache/AvevaMarineSample/ams000",
    ));
    db_candidates.push(PathBuf::from(
        "/Users/dongpengcheng/mnt/e3dproj/AvevaMarineSample/ams000",
    ));

    detect_default_config_from(&schema_candidates, &db_candidates)
}

fn detect_default_config_from(
    schema_candidates: &[PathBuf],
    db_candidates: &[PathBuf],
) -> E3dAppConfig {
    let schema_path = schema_candidates
        .iter()
        .find(|p| p.join("manifest.json").is_file())
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();

    let db_path = db_candidates
        .iter()
        .find(|p| p.is_dir())
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mdb = if !db_path.is_empty() {
        DEFAULT_MDB.to_owned()
    } else {
        String::new()
    };

    E3dAppConfig {
        db_path,
        schema_path,
        mdb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "solidcraft_e3d_cfg_test_{prefix}_{}_{id}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn ron_roundtrip_preserves_fields() {
        let dir = TempDirGuard::new("roundtrip");
        let path = config_file_path(dir.path());
        let cfg = E3dAppConfig {
            db_path: "/tmp/aps000".into(),
            schema_path: "/tmp/e3d31".into(),
            mdb: "/ALL".into(),
        };
        save_config_file(&path, &cfg).unwrap();
        let loaded = load_config_file(&path).unwrap().unwrap();
        assert_eq!(loaded, cfg);
    }

    #[test]
    fn missing_or_empty_config_falls_back_to_detector() {
        let dir = TempDirGuard::new("fallback");
        let fallback = E3dAppConfig {
            db_path: "/detected/db".into(),
            schema_path: "/detected/schema".into(),
            mdb: "/ALL".into(),
        };

        let missing = load_or_detect_with(Some(dir.path()), || fallback.clone());
        assert_eq!(missing, fallback);

        let path = config_file_path(dir.path());
        std::fs::write(&path, "   \n").unwrap();
        let empty_file = load_or_detect_with(Some(dir.path()), || fallback.clone());
        assert_eq!(empty_file, fallback);

        let empty_paths = E3dAppConfig::default();
        save_config_file(&path, &empty_paths).unwrap();
        let blank_paths = load_or_detect_with(Some(dir.path()), || fallback.clone());
        assert_eq!(blank_paths, fallback);
    }

    #[test]
    fn detector_returns_editable_empty_config_when_no_candidates_exist() {
        let missing_schema = [PathBuf::from("/nonexistent/e3d/schema")];
        let missing_db = [PathBuf::from("/nonexistent/e3d/aps000")];
        let cfg = detect_default_config_from(&missing_schema, &missing_db);
        assert!(cfg.db_path.is_empty());
        assert!(cfg.schema_path.is_empty());
        assert!(cfg.mdb.is_empty());
    }
}
