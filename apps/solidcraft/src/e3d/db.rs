use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use e3d_io::db_element::{DbElement, DbFilePin, DbFileResolver, DbSet};
use e3d_io::mdb::{MdbBinding, MdbDeclaration, scan_roots};
use e3d_io::meta::DbDescriptor;
use e3d_io::record::descriptor::DescriptorValue;
use e3d_io::refno::RefNo;
use e3d_io::{ReadOnlyEngine, ScanTier, SchemaPack};
use e3d_model::DirectoryDbResolver;
use solidcraft_ui_egui::e3d_bridge::{
    E3dAttrEntry, E3dNodeDetail, E3dNodeDto, E3dRefNo,
};

use super::config::E3dAppConfig;

const MAX_LOCATE_DEPTH: usize = 128;
const ELEMENT_CACHE_LIMIT: usize = 50_000;
const FOREIGN_ROOT_SCAN_TIMEOUT: Duration = Duration::from_secs(5);

pub fn to_e3d_refno(refno: RefNo) -> E3dRefNo {
    E3dRefNo::from_parts(refno.word0, refno.word1)
}

pub fn from_e3d_refno(refno: E3dRefNo) -> RefNo {
    RefNo::new(refno.dbnum(), refno.elno())
}

/// Read-only opened E3D project/database session backed by `e3d-io`.
pub struct E3dSession {
    pub set: Arc<DbSet>,
    pub roots: Vec<RefNo>,
    root_set: HashSet<RefNo>,
    pub design_dbs: Vec<(u32, PathBuf)>,
    pub resolved_mdb: String,
    pub summary: String,
}

impl E3dSession {
    pub fn open(config: &E3dAppConfig) -> Result<Self, String> {
        let schema_raw = config.schema_path.trim();
        let db_raw = config.db_path.trim();
        if schema_raw.is_empty() {
            return Err("schema_path is empty".to_owned());
        }
        if db_raw.is_empty() {
            return Err("db_path is empty".to_owned());
        }

        let schema_path = Path::new(schema_raw);
        let db_path = Path::new(db_raw);

        let pack = SchemaPack::open(schema_path)
            .map_err(|err| format!("open schema pack `{}`: {err}", schema_path.display()))?;
        let attlib_path = pack
            .attlib()
            .map_err(|err| format!("locate attlib.dat in `{}`: {err}", schema_path.display()))?;
        let attlib = pack
            .load_attlib()
            .map_err(|err| format!("load attlib.dat `{}`: {err}", attlib_path.display()))?;
        let template_dir = pack
            .template("DESI")
            .map_err(|err| format!("locate DESI template: {err}"))?
            .parent()
            .map(Path::to_path_buf)
            .ok_or_else(|| "DESI template has no parent directory".to_owned())?;

        if db_path.is_file() {
            return Self::open_single_file(db_path, &attlib_path, &template_dir);
        }
        if !db_path.is_dir() {
            return Err(format!("db_path `{}` does not exist", db_path.display()));
        }

        let project_dir = resolve_project_dir(db_path);
        if let Some((code, sys_path)) = find_system_db(&project_dir)
            && let Some(session) = Self::try_open_mdb(
                &pack,
                &attlib_path,
                &attlib,
                &project_dir,
                &code,
                &sys_path,
                config.mdb.trim(),
            )?
        {
            return Ok(session);
        }

        Self::open_directory_fallback(&project_dir, &attlib_path, &attlib, &template_dir)
    }

    fn open_single_file(
        db_file: &Path,
        attlib_path: &Path,
        template_dir: &Path,
    ) -> Result<Self, String> {
        let descriptor = DbDescriptor::read_file(db_file)
            .map_err(|err| format!("read header of `{}`: {err}", db_file.display()))?;
        let db_type = descriptor
            .db_type_name()
            .ok_or_else(|| format!("unknown DB type in `{}`", db_file.display()))?;
        let template = e3d_io::db_element::template_file_for(template_dir, &db_type)
            .map_err(|err| format!("locate template for {db_type}: {err}"))?;
        let set = DbSet::with_attlib_file(attlib_path)
            .map_err(|err| format!("create DbSet: {err}"))?
            .with_element_cache_limit(ELEMENT_CACHE_LIMIT);
        let dbno = set
            .add_db(DbFilePin {
                file: db_file.to_path_buf(),
                template,
                db_type: Some(db_type.clone()),
                sesno: None,
            })
            .map_err(|err| format!("open `{}`: {err}", db_file.display()))?;
        let set = Arc::new(set);
        let world_ref = descriptor.world_refno();
        let roots = collect_world_roots(&set, world_ref)?;
        let root_set = roots.iter().copied().collect();
        let summary = format!("{} ({db_type}, {} roots)", dbno, roots.len());
        Ok(Self {
            set,
            roots,
            root_set,
            design_dbs: vec![(dbno, db_file.to_path_buf())],
            resolved_mdb: String::new(),
            summary,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn try_open_mdb(
        pack: &SchemaPack,
        attlib_path: &Path,
        attlib: &e3d_attlib::AttlibData,
        project_dir: &Path,
        code: &str,
        sys_path: &Path,
        requested_mdb: &str,
    ) -> Result<Option<Self>, String> {
        let mdb_list = MdbDeclaration::mdb_names(pack, sys_path)
            .map_err(|err| format!("list MDBs in `{}`: {err}", sys_path.display()))?;
        if mdb_list.is_empty() {
            return Ok(None);
        }

        let target_mdb = match pick_mdb_name(&mdb_list, requested_mdb) {
            Some(name) => name,
            None => {
                let available: Vec<&str> = mdb_list.iter().map(|(_, n)| n.as_str()).collect();
                return Err(format!(
                    "MDB `{requested_mdb}` not found in `{}` (available: {})",
                    sys_path.display(),
                    available.join(", ")
                ));
            }
        };

        let Some(declaration) = MdbDeclaration::read(pack, sys_path, &target_mdb)
            .map_err(|err| format!("read MDB `{target_mdb}`: {err}"))?
        else {
            return Ok(None);
        };

        let has_foreign = declaration
            .databases
            .iter()
            .any(|db| db.project_code.is_some());
        let scans = if has_foreign {
            let search_root = project_dir
                .parent()
                .and_then(Path::parent)
                .or_else(|| project_dir.parent())
                .map(Path::to_path_buf)
                .into_iter()
                .collect::<Vec<_>>();
            scan_roots(&search_root, FOREIGN_ROOT_SCAN_TIMEOUT)
        } else {
            Vec::new()
        };

        let binding = MdbBinding::bind(
            &declaration,
            code,
            std::slice::from_ref(&project_dir.to_path_buf()),
            &scans,
        )
        .map_err(|err| format!("bind MDB `{target_mdb}`: {err}"))?;

        let design_dbs: Vec<(u32, PathBuf)> = binding
            .design_databases()
            .into_iter()
            .map(|(dbno, path)| (dbno, path.to_path_buf()))
            .collect();
        if design_dbs.is_empty() {
            return Ok(None);
        }

        let (resolver, _resolver_problems) = binding.resolver(pack);
        let mut set = DbSet::with_attlib_file_and_resolver(attlib_path, Box::new(resolver))
            .map_err(|err| format!("open DbSet for MDB `{target_mdb}`: {err}"))?;
        if let Ok((uda_catalog, _)) = binding.load_uda_catalog(pack, attlib) {
            set = set.with_uda_catalog(Arc::new(uda_catalog));
        }
        set = set.with_element_cache_limit(ELEMENT_CACHE_LIMIT);
        let set = Arc::new(set);

        let site_roots = binding
            .site_roots(&set)
            .map_err(|err| format!("enumerate SITE roots for `{target_mdb}`: {err}"))?;
        let mut roots: Vec<RefNo> = site_roots.into_iter().map(|s| s.site).collect();
        if roots.is_empty() {
            for (_, path) in &design_dbs {
                if let Ok(desc) = DbDescriptor::read_file(path) {
                    roots.extend(collect_world_roots(&set, desc.world_refno())?);
                }
            }
        }
        let root_set = roots.iter().copied().collect();
        let summary = format!(
            "{code} {target_mdb} · {} DB · {} SITE",
            design_dbs.len(),
            roots.len()
        );
        Ok(Some(Self {
            set,
            roots,
            root_set,
            design_dbs,
            resolved_mdb: target_mdb,
            summary,
        }))
    }

    fn open_directory_fallback(
        project_dir: &Path,
        attlib_path: &Path,
        attlib: &e3d_attlib::AttlibData,
        template_dir: &Path,
    ) -> Result<Self, String> {
        let mut resolver = DirectoryDbResolver::scan(
            std::slice::from_ref(&project_dir.to_path_buf()),
            template_dir,
        )
        .map_err(|err| format!("scan `{}`: {err}", project_dir.display()))?;
        let _ = resolver.adopt_foreign_dbs(project_dir, attlib_path, template_dir);

        let mut design_dbnos = resolver.dbnos_of_type("DESI");
        if design_dbnos.is_empty() {
            design_dbnos = resolver
                .dbnos()
                .into_iter()
                .filter(|dbno| {
                    resolver
                        .resolve(*dbno)
                        .and_then(|p| p.db_type)
                        .is_none_or(|t| !matches!(t.as_str(), "SYST" | "COMM" | "MISC" | "GLOB"))
                })
                .collect();
        }
        if design_dbnos.is_empty() {
            return Err(format!(
                "no design databases found in `{}`",
                project_dir.display()
            ));
        }

        let mut design_dbs = Vec::with_capacity(design_dbnos.len());
        for &dbno in &design_dbnos {
            if let Some(pin) = e3d_io::db_element::DbFileResolver::resolve(&resolver, dbno) {
                design_dbs.push((dbno, pin.file));
            }
        }

        let dict_dbnos = resolver.dbnos_of_type("DICT");
        let (uda_catalog, _) = resolver.uda_catalog(&dict_dbnos, template_dir, attlib);

        let mut set = DbSet::with_attlib_file_and_resolver(attlib_path, Box::new(resolver))
            .map_err(|err| format!("open DbSet for `{}`: {err}", project_dir.display()))?
            .with_uda_catalog(Arc::new(uda_catalog))
            .with_element_cache_limit(ELEMENT_CACHE_LIMIT);
        let _ = &mut set;
        let set = Arc::new(set);

        let mut roots = Vec::new();
        for (dbno, _) in &design_dbs {
            let meta = set
                .metadata(*dbno)
                .map_err(|err| format!("read metadata for DB {dbno}: {err}"))?;
            roots.extend(collect_world_roots(&set, meta.world)?);
        }
        let root_set = roots.iter().copied().collect();
        let summary = format!("{} DB · {} roots", design_dbs.len(), roots.len());
        Ok(Self {
            set,
            roots,
            root_set,
            design_dbs,
            resolved_mdb: String::new(),
            summary,
        })
    }

    pub fn list_roots(&self) -> Result<Vec<E3dNodeDto>, String> {
        let mut out = Vec::with_capacity(self.roots.len());
        for &root_ref in &self.roots {
            let el = self.set.element(root_ref);
            match self.build_node_dto(&el, None, Some(None)) {
                Ok(dto) => out.push(dto),
                Err(err) => {
                    log::warn!("skip unreadable root {root_ref}: {err}");
                }
            }
        }
        Ok(out)
    }

    pub fn list_children(&self, parent: E3dRefNo) -> Result<Vec<E3dNodeDto>, String> {
        let parent_ref = from_e3d_refno(parent);
        let parent_el = self.set.element(parent_ref);
        let exists = parent_el
            .exists()
            .map_err(|err| format!("check element {parent}: {err}"))?;
        if !exists {
            return Err(format!("element {parent} does not exist"));
        }

        let members = parent_el
            .member_names()
            .map_err(|err| format!("read children of {parent}: {err}"))?;
        let mut out = Vec::with_capacity(members.len());
        for (child_el, elem_name) in members {
            match self.build_node_dto(&child_el, Some(elem_name.short), Some(Some(parent))) {
                Ok(dto) => out.push(dto),
                Err(err) => {
                    log::warn!("skip unreadable child {}: {err}", child_el.refno());
                }
            }
        }
        Ok(out)
    }

    pub fn read_attributes(&self, refno: E3dRefNo) -> Result<E3dNodeDetail, String> {
        let raw_ref = from_e3d_refno(refno);
        let el = self.set.element(raw_ref);
        let exists = el
            .exists()
            .map_err(|err| format!("check element {refno}: {err}"))?;
        if !exists {
            return Err(format!("element {refno} does not exist"));
        }

        let node = self.build_node_dto(&el, None, None)?;
        let extraction = el
            .extraction()
            .map_err(|err| format!("extract attributes of {refno}: {err}"))?;

        let mut attributes = Vec::new();
        let mut seen_keys = HashSet::new();

        for attr in &extraction.attributes {
            let Some(val) = attr.value.as_ref() else {
                continue;
            };
            if matches!(val, DescriptorValue::Unset) {
                continue;
            }
            let value_text = val.to_string();
            if value_text.is_empty() {
                continue;
            }
            if seen_keys.insert(attr.name.to_ascii_uppercase()) {
                attributes.push(E3dAttrEntry {
                    key: attr.name.clone(),
                    value: value_text,
                });
            }
        }

        if !seen_keys.contains("REFNO") {
            attributes.insert(
                0,
                E3dAttrEntry {
                    key: "REFNO".to_owned(),
                    value: node.refno_text.clone(),
                },
            );
        }
        if !seen_keys.contains("TYPE") {
            attributes.insert(
                1.min(attributes.len()),
                E3dAttrEntry {
                    key: "TYPE".to_owned(),
                    value: node.noun.clone(),
                },
            );
        }

        Ok(E3dNodeDetail { node, attributes })
    }

    pub fn search_nodes(&self, query: &str, limit: usize) -> Result<Vec<E3dNodeDto>, String> {
        let trimmed = query.trim();
        if trimmed.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        let mut results = Vec::new();
        let mut seen = HashSet::new();

        if let Ok(parsed_ref) = E3dRefNo::parse_text(trimmed) {
            let raw = from_e3d_refno(parsed_ref);
            let el = self.set.element(raw);
            if el.exists().unwrap_or(false)
                && let Ok(dto) = self.build_node_dto(&el, None, None)
            {
                seen.insert(raw);
                results.push(dto);
                if results.len() >= limit {
                    return Ok(results);
                }
            }
        }

        let is_explicit_refno = trimmed.starts_with('=')
            || ((trimmed.contains('/') || trimmed.contains('_'))
                && E3dRefNo::parse_text(trimmed).is_ok());
        if is_explicit_refno && !results.is_empty() {
            return Ok(results);
        }

        if trimmed.starts_with('/') {
            for &(dbno, _) in &self.design_dbs {
                if let Ok(Some(hit)) = self.set.find_by_name(dbno, trimmed)
                    && seen.insert(hit)
                {
                    let el = self.set.element(hit);
                    if let Ok(dto) = self.build_node_dto(&el, None, None) {
                        results.push(dto);
                        if results.len() >= limit {
                            return Ok(results);
                        }
                    }
                }
            }
        }

        let needle = trimmed.trim_start_matches('/').to_ascii_lowercase();
        if needle.is_empty() {
            return Ok(results);
        }

        // Check cached roots first so unnamed roots like "SITE 2" remain searchable.
        for &root_ref in &self.roots {
            if seen.contains(&root_ref) {
                continue;
            }
            let el = self.set.element(root_ref);
            if let Ok(dto) = self.build_node_dto(&el, None, Some(None))
                && (dto.name.to_ascii_lowercase().contains(&needle)
                    || dto.noun.to_ascii_lowercase().contains(&needle))
            {
                seen.insert(root_ref);
                results.push(dto);
                if results.len() >= limit {
                    return Ok(results);
                }
            }
        }

        for (dbno, path) in &self.design_dbs {
            let engine = match self.set.pinned_sesno(*dbno) {
                Some(sesno) => ReadOnlyEngine::open_at(path, sesno),
                None => ReadOnlyEngine::open(path),
            };
            let mut engine = match engine {
                Ok(e) => e,
                Err(err) => {
                    log::warn!("search skip DB {} (`{}`): {err}", dbno, path.display());
                    continue;
                }
            };
            let scan = match engine.scan_elements(ScanTier::Named) {
                Ok(s) => s,
                Err(err) => {
                    log::warn!("search scan skip DB {}: {err}", dbno);
                    continue;
                }
            };
            for item in scan {
                let Ok(scanned) = item else {
                    continue;
                };
                if seen.contains(&scanned.refno) {
                    continue;
                }
                let Some(stored) = scanned.name.as_deref() else {
                    continue;
                };
                if !stored.to_ascii_lowercase().contains(&needle) {
                    continue;
                }
                let el = self.set.element(scanned.refno);
                if let Ok(dto) = self.build_node_dto(&el, Some(stored.to_owned()), None) {
                    seen.insert(scanned.refno);
                    results.push(dto);
                    if results.len() >= limit {
                        return Ok(results);
                    }
                }
            }
        }

        Ok(results)
    }

    pub fn locate_chain(&self, refno: E3dRefNo) -> Result<Vec<E3dNodeDto>, String> {
        let target_raw = from_e3d_refno(refno);
        let target_el = self.set.element(target_raw);
        let exists = target_el
            .exists()
            .map_err(|err| format!("check element {refno}: {err}"))?;
        if !exists {
            return Err(format!("element {refno} does not exist"));
        }

        let mut rev_chain = Vec::new();
        let mut visited = HashSet::new();
        let mut curr = target_raw;

        for _ in 0..MAX_LOCATE_DEPTH {
            if !visited.insert(curr) {
                break;
            }
            let el = self.set.element(curr);
            rev_chain.push(el);
            if self.root_set.contains(&curr) {
                break;
            }
            let Some(el_ref) = rev_chain.last() else {
                break;
            };
            match el_ref.owner() {
                Ok(Some(owner)) => curr = owner.refno(),
                Ok(None) => break,
                Err(err) => return Err(format!("read owner of {curr}: {err}")),
            }
        }

        rev_chain.reverse();
        let mut out = Vec::with_capacity(rev_chain.len());
        let mut prev_ref: Option<E3dRefNo> = None;
        for (idx, el) in rev_chain.iter().enumerate() {
            let owner_override = if idx == 0 { Some(None) } else { Some(prev_ref) };
            let dto = self.build_node_dto(el, None, owner_override)?;
            prev_ref = Some(dto.refno);
            out.push(dto);
        }
        Ok(out)
    }

    fn build_node_dto(
        &self,
        el: &DbElement,
        display_name: Option<String>,
        owner_override: Option<Option<E3dRefNo>>,
    ) -> Result<E3dNodeDto, String> {
        let refno = el.refno();
        let noun = el
            .element_type()
            .map_err(|err| format!("read TYPE of {refno}: {err}"))?;
        let name = match display_name {
            Some(n) => n,
            None => el
                .display_name()
                .map(|n| n.short)
                .unwrap_or_else(|_| String::new()),
        };
        let owner = match owner_override {
            Some(ov) => ov,
            None => {
                if self.root_set.contains(&refno) {
                    None
                } else {
                    el.owner()
                        .ok()
                        .flatten()
                        .map(|o| to_e3d_refno(o.refno()))
                }
            }
        };
        let has_children = el.member_count().map(|count| count > 0).unwrap_or(false);
        let e3d_ref = to_e3d_refno(refno);
        Ok(E3dNodeDto {
            refno: e3d_ref,
            refno_text: e3d_ref.format_slash(),
            name,
            noun,
            owner,
            has_children,
            world_bbox: None,
        })
    }
}

fn collect_world_roots(set: &Arc<DbSet>, world_ref: RefNo) -> Result<Vec<RefNo>, String> {
    let world_el = set.element(world_ref);
    if !world_el.exists().unwrap_or(false) {
        return Ok(Vec::new());
    }
    let members = world_el
        .member_refnos()
        .map_err(|err| format!("read WORL members of {world_ref}: {err}"))?;
    let mut sites = Vec::new();
    for member_ref in &members {
        let el = set.element(*member_ref);
        if el.element_type().is_ok_and(|t| t == "SITE") {
            sites.push(*member_ref);
        }
    }
    if !sites.is_empty() {
        return Ok(sites);
    }
    if !members.is_empty() {
        return Ok(members);
    }
    Ok(vec![world_ref])
}

fn resolve_project_dir(path: &Path) -> PathBuf {
    if find_system_db(path).is_some() {
        return path.to_path_buf();
    }
    if let Ok(entries) = std::fs::read_dir(path) {
        let mut subdirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().ends_with("000"))
                    && find_system_db(p).is_some()
            })
            .collect();
        subdirs.sort();
        if subdirs.len() == 1
            && let Some(only) = subdirs.into_iter().next()
        {
            return only;
        }
    }
    path.to_path_buf()
}

fn find_system_db(dir: &Path) -> Option<(String, PathBuf)> {
    let dir_code = dir
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|name| {
            let lower = name.to_ascii_lowercase();
            lower
                .strip_suffix("000")
                .filter(|c| !c.is_empty())
                .map(|c| c.to_ascii_uppercase())
        });

    let entries = std::fs::read_dir(dir).ok()?;
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();

    if let Some(code) = &dir_code {
        let wanted = format!("{code}sys");
        if let Some(found) = files.iter().find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case(&wanted))
        }) {
            return Some((code.clone(), found.clone()));
        }
    }

    let mut sys_candidates = Vec::new();
    for path in files {
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !fname.to_ascii_lowercase().ends_with("sys") || fname.len() <= 3 {
            continue;
        }
        if let Ok(desc) = DbDescriptor::read_file(&path)
            && desc.db_type_name().as_deref() == Some("SYST")
        {
            let code = fname[..fname.len() - 3].to_ascii_uppercase();
            sys_candidates.push((code, path));
        }
    }
    if sys_candidates.len() == 1 {
        sys_candidates.into_iter().next()
    } else {
        None
    }
}

fn pick_mdb_name(mdbs: &[(RefNo, String)], requested: &str) -> Option<String> {
    let trimmed = requested.trim();
    if trimmed.is_empty() {
        return mdbs
            .iter()
            .find(|(_, name)| name.eq_ignore_ascii_case("/ALL"))
            .or_else(|| mdbs.first())
            .map(|(_, name)| name.clone());
    }
    if let Some((_, exact)) = mdbs.iter().find(|(_, name)| name == trimmed) {
        return Some(exact.clone());
    }
    if let Some((_, ci)) = mdbs
        .iter()
        .find(|(_, name)| name.eq_ignore_ascii_case(trimmed))
    {
        return Some(ci.clone());
    }
    let normalized = trimmed.trim_start_matches('/');
    let with_slash = format!("/{normalized}");
    if let Some((_, ci)) = mdbs
        .iter()
        .find(|(_, name)| name.eq_ignore_ascii_case(&with_slash))
    {
        return Some(ci.clone());
    }
    None
}

/// Keeps `BTreeMap` helper ready if callers want deterministic ordering by refno.
#[allow(dead_code)]
fn _dedup_ordered(items: Vec<E3dNodeDto>) -> Vec<E3dNodeDto> {
    let mut map = BTreeMap::new();
    for item in items {
        map.entry(item.refno).or_insert(item);
    }
    map.into_values().collect()
}
