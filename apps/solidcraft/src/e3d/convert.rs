use std::collections::HashMap;
use std::sync::Arc;

use e3d_model::elmodl::GeneratedElement;
use e3d_model::mesh::TriMesh;
use e3d_model::pipeline::GeneratedSurface;
use glam::{DMat4, DVec3};
use solidcraft_engine::doc::MeshData;
use solidcraft_engine::kernel::{ImportRecords, RecordBody, StepNode};
use solidcraft_ui_egui::e3d_bridge::{
    E3dBackendKind, E3dGeomPayload, E3dNodeGeometry, E3dRefNo,
};

use super::db::to_e3d_refno;

const IDENTITY_M4: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

const CREASE_ANGLE_DEG: f64 = 45.0;

#[derive(Debug, Default)]
pub struct ConvertBatchResult {
    pub geometries: Vec<E3dNodeGeometry>,
    pub warnings: Vec<String>,
}

pub fn convert_elements(
    elements: &[GeneratedElement],
    surfaces: &[GeneratedSurface],
    backend: E3dBackendKind,
    origin_offset_mm: &mut Option<[f64; 3]>,
) -> ConvertBatchResult {
    let mut out = ConvertBatchResult::default();

    for elem in elements {
        let (geom, warnings) = convert_one_element(elem, backend, origin_offset_mm);
        out.warnings.extend(warnings);
        if let Some(geom) = geom {
            out.geometries.push(geom);
        }
    }

    for surface in surfaces {
        if let Some(geom) = convert_surface(surface, origin_offset_mm) {
            out.geometries.push(geom);
        }
    }

    out
}

pub fn convert_one_element(
    elem: &GeneratedElement,
    backend: E3dBackendKind,
    origin_offset_mm: &mut Option<[f64; 3]>,
) -> (Option<E3dNodeGeometry>, Vec<String>) {
    let mut warnings = Vec::new();
    let refno = to_e3d_refno(elem.refno);
    let node_name = display_label(elem.name.as_deref(), &elem.noun, refno);
    let color_rgb = element_color_rgb(elem);
    let color_rgba = Some(rgb_to_rgba(color_rgb, element_opacity(elem)));

    for note in &elem.notes {
        if note.starts_with("solidcore_fallback:") {
            warnings.push(format!("{} ({}): {note}", refno, elem.noun));
        }
    }

    if backend == E3dBackendKind::SolidcoreBrep
        && let Some(payload) = elem.brep.as_ref()
        && !payload.world_bodies.is_empty()
    {
        match convert_brep_payload(
            elem,
            payload,
            refno,
            &node_name,
            color_rgb,
            origin_offset_mm,
        ) {
            Ok((records, brep_warnings)) => {
                warnings.extend(brep_warnings);
                return (
                    Some(E3dNodeGeometry {
                        refno,
                        name: node_name,
                        noun: elem.noun.clone(),
                        color_rgba,
                        payload: E3dGeomPayload::Brep(records),
                    }),
                    warnings,
                );
            }
            Err(reason) => {
                warnings.push(format!(
                    "{} ({}): B-rep conversion fell back to mesh: {reason}",
                    refno, elem.noun
                ));
            }
        }
    }

    let tri_mesh = elem.mesh();
    let Some(mesh_data) = tri_mesh_to_mesh_data(
        &node_name,
        &tri_mesh,
        Some(color_rgb),
        origin_offset_mm,
    ) else {
        return (None, warnings);
    };

    (
        Some(E3dNodeGeometry {
            refno,
            name: node_name,
            noun: elem.noun.clone(),
            color_rgba,
            payload: E3dGeomPayload::Mesh(vec![mesh_data]),
        }),
        warnings,
    )
}

fn convert_brep_payload(
    elem: &GeneratedElement,
    payload: &e3d_model::brep::BrepElementPayload,
    refno: E3dRefNo,
    node_name: &str,
    color_rgb: [f32; 3],
    origin_offset_mm: &mut Option<[f64; 3]>,
) -> Result<(ImportRecords, Vec<String>), String> {
    let offset = ensure_offset_from_brep(payload, elem, origin_offset_mm);
    let shift = DMat4::from_translation(-DVec3::from_array(offset));
    let is_zero_shift = offset == [0.0, 0.0, 0.0];

    let mut record_bodies = Vec::with_capacity(payload.world_bodies.len());
    let mut warnings = Vec::new();

    for (idx, body) in payload.world_bodies.iter().enumerate() {
        let converted = if is_zero_shift {
            body.to_record()
        } else {
            body.transformed(shift).and_then(|b| b.to_record())
        };
        let brep = match converted {
            Ok(brep) => brep,
            Err(err) => {
                warnings.push(format!(
                    "{} ({}) body #{idx} failed to_record: {err}",
                    refno, elem.noun
                ));
                continue;
            }
        };

        let face_count = brep.faces.len();
        let face_origin: Vec<u64> = (0..face_count as u64).collect();
        let sheet = brep.regions.len() <= 1;
        let body_name = payload
            .local_bodies
            .get(idx)
            .map(|(name, _)| name.trim())
            .filter(|name| !name.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                if payload.world_bodies.len() == 1 {
                    node_name.to_owned()
                } else {
                    format!("{node_name}_{idx}")
                }
            });

        record_bodies.push(RecordBody {
            name: body_name,
            path: vec![node_name.to_owned()],
            instance: None,
            color: Some(color_rgb),
            paint: None,
            hidden: false,
            placement: None,
            brep: Some(brep),
            face_origin,
            mesh: None,
            copy_of: None,
            sheet,
        });
    }

    if record_bodies.is_empty() {
        return Err(if warnings.is_empty() {
            "no B-rep bodies produced".to_owned()
        } else {
            warnings.join("; ")
        });
    }

    let body_indices: Vec<usize> = (0..record_bodies.len()).collect();
    let item_ids: Vec<u64> = (0..record_bodies.len()).map(|i| i as u64).collect();
    let tree = vec![StepNode {
        name: node_name.to_owned(),
        transform: IDENTITY_M4,
        bodies: body_indices,
        items: item_ids,
        left_out: Vec::new(),
        children: Vec::new(),
    }];

    let mut records = ImportRecords::new(record_bodies, tree, warnings.clone(), "E3D".to_owned());
    records.native = true;
    Ok((records, warnings))
}

fn convert_surface(
    surface: &GeneratedSurface,
    origin_offset_mm: &mut Option<[f64; 3]>,
) -> Option<E3dNodeGeometry> {
    let refno = to_e3d_refno(surface.refno);
    let node_name = display_label(surface.name.as_deref(), &surface.noun, refno);
    let color_rgb = discipline_rgb(&surface.noun);
    let color_rgba = Some(rgb_to_rgba(color_rgb, 1.0));
    let mesh_data = tri_mesh_to_mesh_data(
        &node_name,
        &surface.mesh,
        Some(color_rgb),
        origin_offset_mm,
    )?;
    Some(E3dNodeGeometry {
        refno,
        name: node_name,
        noun: surface.noun.clone(),
        color_rgba,
        payload: E3dGeomPayload::Mesh(vec![mesh_data]),
    })
}

pub fn tri_mesh_to_mesh_data(
    name: &str,
    tri_mesh: &TriMesh,
    color: Option<[f32; 3]>,
    origin_offset_mm: &mut Option<[f64; 3]>,
) -> Option<MeshData> {
    if tri_mesh.vertices.is_empty() || tri_mesh.indices.len() < 3 {
        return None;
    }

    let offset = ensure_offset_from_trimesh(tri_mesh, origin_offset_mm)?;
    let (positions, triangles) = sanitize_and_offset_mesh(tri_mesh, offset);
    if positions.is_empty() || triangles.is_empty() {
        return None;
    }

    let mut mesh_data = MeshData {
        name: name.to_owned(),
        positions: Arc::from(positions),
        triangles: Arc::from(triangles),
        corner_normals: Arc::from([]),
        color,
    };

    if mesh_data.generate_crease_normals(CREASE_ANGLE_DEG).is_err() {
        let flat = compute_flat_corner_normals(&mesh_data.positions, &mesh_data.triangles);
        mesh_data.corner_normals = Arc::from(flat);
    }

    Some(mesh_data)
}

fn sanitize_and_offset_mesh(tri_mesh: &TriMesh, offset: [f64; 3]) -> (Vec<f64>, Vec<u32>) {
    let vert_count = tri_mesh.vertices.len();
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut positions = Vec::with_capacity(vert_count * 3);
    let mut triangles = Vec::with_capacity(tri_mesh.indices.len());

    for tri in tri_mesh.indices.as_chunks::<3>().0 {
        let (ia, ib, ic) = (tri[0], tri[1], tri[2]);
        if ia == ib || ib == ic || ia == ic {
            continue;
        }
        let (Some(&pa), Some(&pb), Some(&pc)) = (
            tri_mesh.vertices.get(ia as usize),
            tri_mesh.vertices.get(ib as usize),
            tri_mesh.vertices.get(ic as usize),
        ) else {
            continue;
        };
        if !is_finite_pt(pa) || !is_finite_pt(pb) || !is_finite_pt(pc) {
            continue;
        }
        let va = DVec3::from_array(pa);
        let vb = DVec3::from_array(pb);
        let vc = DVec3::from_array(pc);
        if (vb - va).cross(vc - va).length_squared() <= 1e-24 {
            continue;
        }

        for old_idx in [ia, ib, ic] {
            let new_idx = *remap.entry(old_idx).or_insert_with(|| {
                let next_id = (positions.len() / 3) as u32;
                let p = tri_mesh.vertices[old_idx as usize];
                positions.push(p[0] - offset[0]);
                positions.push(p[1] - offset[1]);
                positions.push(p[2] - offset[2]);
                next_id
            });
            triangles.push(new_idx);
        }
    }

    (positions, triangles)
}

fn compute_flat_corner_normals(positions: &[f64], triangles: &[u32]) -> Vec<f64> {
    let mut normals = Vec::with_capacity(triangles.len() * 3);
    for tri in triangles.as_chunks::<3>().0 {
        let get_pt = |idx: u32| -> DVec3 {
            let base = idx as usize * 3;
            match (
                positions.get(base),
                positions.get(base + 1),
                positions.get(base + 2),
            ) {
                (Some(&x), Some(&y), Some(&z)) => DVec3::new(x, y, z),
                _ => DVec3::ZERO,
            }
        };
        let a = get_pt(tri[0]);
        let b = get_pt(tri[1]);
        let c = get_pt(tri[2]);
        let n = (b - a).cross(c - a).normalize_or(DVec3::Z);
        for _ in 0..3 {
            normals.extend_from_slice(&[n.x, n.y, n.z]);
        }
    }
    normals
}

fn ensure_offset_from_brep(
    payload: &e3d_model::brep::BrepElementPayload,
    elem: &GeneratedElement,
    origin_offset_mm: &mut Option<[f64; 3]>,
) -> [f64; 3] {
    if let Some(existing) = *origin_offset_mm {
        return existing;
    }
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    let mut any = false;
    for body in &payload.world_bodies {
        if let Ok((bmin, bmax)) = body.bounds()
            && is_finite_pt(bmin)
            && is_finite_pt(bmax)
        {
            lo = lo.min(DVec3::from_array(bmin));
            hi = hi.max(DVec3::from_array(bmax));
            any = true;
        }
    }
    if any {
        let center = ((lo + hi) * 0.5).to_array();
        if is_finite_pt(center) {
            *origin_offset_mm = Some(center);
            return center;
        }
    }
    let tri_mesh = elem.mesh();
    ensure_offset_from_trimesh(&tri_mesh, origin_offset_mm).unwrap_or([0.0, 0.0, 0.0])
}

fn ensure_offset_from_trimesh(
    tri_mesh: &TriMesh,
    origin_offset_mm: &mut Option<[f64; 3]>,
) -> Option<[f64; 3]> {
    if let Some(existing) = *origin_offset_mm {
        return Some(existing);
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut any = false;
    for &p in &tri_mesh.vertices {
        if !is_finite_pt(p) {
            continue;
        }
        any = true;
        for axis in 0..3 {
            lo[axis] = lo[axis].min(p[axis]);
            hi[axis] = hi[axis].max(p[axis]);
        }
    }
    if !any {
        return None;
    }
    let center = [
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5,
    ];
    if !is_finite_pt(center) {
        return None;
    }
    *origin_offset_mm = Some(center);
    Some(center)
}

fn is_finite_pt(p: [f64; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

fn display_label(name: Option<&str>, noun: &str, refno: E3dRefNo) -> String {
    match name.map(str::trim).filter(|n| !n.is_empty()) {
        Some(n) => n.to_owned(),
        None => format!("{noun} {}", refno.format_slash()),
    }
}

fn element_color_rgb(elem: &GeneratedElement) -> [f32; 3] {
    if let Some(payload) = elem.brep.as_ref()
        && let Some(c) = payload.color.as_ref()
    {
        return c.rgb;
    }
    discipline_rgb(&elem.noun)
}

fn element_opacity(elem: &GeneratedElement) -> f32 {
    if let Some(payload) = elem.brep.as_ref()
        && let Some(c) = payload.color.as_ref()
    {
        return c.opacity;
    }
    1.0
}

fn rgb_to_rgba(rgb: [f32; 3], opacity: f32) -> [u8; 4] {
    let ch = |v: f32| -> u8 {
        if v.is_finite() {
            (v.clamp(0.0, 1.0) * 255.0).round() as u8
        } else {
            255
        }
    };
    [ch(rgb[0]), ch(rgb[1]), ch(rgb[2]), ch(opacity)]
}

fn discipline_rgb(noun: &str) -> [f32; 3] {
    match noun.trim().to_ascii_uppercase().as_str() {
        "EQUI" | "SUBE" | "NOZZ" | "ELCONN" | "EQUCOM" | "ABOX" | "ACYLI" | "APYRA" | "ARTOR"
        | "ACTOR" | "ASNOU" | "ACONE" | "ADISH" | "ASLCY" | "AEXTR" | "AREVO" | "APOLYH"
        | "DISH" => [0.27, 0.51, 0.71],
        "PIPE" | "BRAN" | "HANG" | "HVAC" | "TUBI" | "ELBO" | "BEND" | "TEE" | "VALV"
        | "FLAN" | "REDU" | "OLET" | "INST" | "GASK" | "CAP" | "COUP" | "UNION" => {
            [0.18, 0.55, 0.34]
        }
        "STRU" | "FRMW" | "SBFR" | "SUBS" | "CWALL" | "CFLOOR" | "WALL" | "STWALL" | "GWALL"
        | "FLOOR" | "PANE" | "SCREED" | "GENSEC" | "SCTN" | "HANDRA" | "STRFLT" | "PLTFRM"
        | "STRLNG" | "BPANEL" | "CTWALL" | "WLPANE" | "WLJOIN" | "WLPROF" | "CTRAY" => {
            [0.85, 0.65, 0.13]
        }
        _ => [0.65, 0.68, 0.72],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use e3d_model::brep::{BrepElementPayload, PrimitiveSpec, build_primitive_brep};
    use e3d_model::csg::Manifold;
    use e3d_model::elmodl::GeometryId;
    use e3d_model::generation_options::ModelingBackend;
    use e3d_io::refno::RefNo;

    fn sample_box_element(
        refno: RefNo,
        center: [f64; 3],
        brep_body: Option<e3d_model::brep::BrepBody>,
    ) -> GeneratedElement {
        let mut solid = Manifold::cube(100.0, 60.0, 40.0, true);
        solid = solid.translate(center[0], center[1], center[2]);
        let brep = brep_body.map(|world_body| {
            let local_body = build_primitive_brep(PrimitiveSpec::Box {
                xlen: 100.0,
                ylen: 60.0,
                zlen: 40.0,
            })
            .unwrap();
            Arc::new(BrepElementPayload::single(
                "BOX-1".to_owned(),
                local_body,
                world_body,
                "Equipment".to_owned(),
                None,
            ))
        });
        GeneratedElement {
            geometry_id: GeometryId::Element {
                refno: refno.to_string(),
            },
            refno,
            noun: "BOX".to_owned(),
            is_invalid_tubi: false,
            name: Some("/TEST-BOX".to_owned()),
            solid,
            parts: None,
            part_catalogue_nouns: Vec::new(),
            part_record_repeats: Vec::new(),
            degenerate_parts: Vec::new(),
            world: DMat4::from_translation(DVec3::from_array(center)),
            primitive_instance: None,
            analytic_primitive: None,
            negatives_applied: 0,
            own_ngms_cuts: 0,
            negatives_skipped: Vec::new(),
            joint_cuts_explained: Vec::new(),
            notes: Vec::new(),
            backend: if brep.is_some() {
                ModelingBackend::Solidcore
            } else {
                ModelingBackend::Manifold
            },
            brep,
        }
    }

    #[test]
    fn mesh_conversion_recenters_first_geometry_and_sanitizes_nans() {
        let tri_mesh = TriMesh {
            vertices: vec![
                [1000.0, 2000.0, 3000.0],
                [1100.0, 2000.0, 3000.0],
                [1100.0, 2100.0, 3000.0],
                [1000.0, 2100.0, 3000.0],
                [f64::NAN, 0.0, 0.0],
            ],
            indices: vec![
                0, 1, 2,
                0, 2, 3,
                0, 1, 4, // references NaN vertex -> skipped
                0, 0, 1, // degenerate -> skipped
                0, 1, 99, // out of bounds -> skipped
            ],
        };
        let mut offset = None;
        let mesh = tri_mesh_to_mesh_data("test", &tri_mesh, None, &mut offset).unwrap();
        let expected_offset = [1050.0, 2050.0, 3000.0];
        assert_eq!(offset, Some(expected_offset));
        assert_eq!(mesh.triangles.len(), 6);
        assert_eq!(mesh.positions.len(), 12);
        assert!(mesh.positions.iter().all(|v| v.is_finite()));
        assert_eq!(mesh.corner_normals.len(), mesh.triangles.len() * 3);
        assert!(mesh.corner_normals.iter().all(|n| n.is_finite()));

        // Bounding box of recentered mesh is centered at origin.
        let xs = mesh.positions.as_chunks::<3>().0.iter().map(|p| p[0]);
        let min_x = xs.clone().fold(f64::INFINITY, f64::min);
        let max_x = xs.fold(f64::NEG_INFINITY, f64::max);
        assert!((min_x + max_x).abs() < 1e-6);
    }

    #[test]
    fn mesh_and_brep_share_same_origin_offset_and_reset_clears_it() {
        let mut offset = None;
        let elem_mesh = sample_box_element(RefNo::new(10, 1), [5000.0, 6000.0, 7000.0], None);
        let res_mesh = convert_one_element(&elem_mesh, E3dBackendKind::ManifoldMesh, &mut offset);
        assert!(res_mesh.0.is_some());
        let first_offset = offset.unwrap();
        assert!((first_offset[0] - 5000.0).abs() < 1e-3);
        assert!((first_offset[1] - 6000.0).abs() < 1e-3);
        assert!((first_offset[2] - 7000.0).abs() < 1e-3);

        // Second element placed at [5200, 6000, 7000] in SolidcoreBrep mode reuses first_offset,
        // so its recentered B-rep bounds center at [+200, 0, 0].
        let local = build_primitive_brep(PrimitiveSpec::Box {
            xlen: 100.0,
            ylen: 60.0,
            zlen: 40.0,
        })
        .unwrap();
        let world_body = local
            .transformed(DMat4::from_translation(DVec3::new(5200.0, 6000.0, 7000.0)))
            .unwrap();
        let elem_brep =
            sample_box_element(RefNo::new(10, 2), [5200.0, 6000.0, 7000.0], Some(world_body));
        let (geom_brep, warnings) =
            convert_one_element(&elem_brep, E3dBackendKind::SolidcoreBrep, &mut offset);
        assert!(warnings.is_empty());
        let geom_brep = geom_brep.unwrap();
        assert_eq!(offset, Some(first_offset));
        let E3dGeomPayload::Brep(records) = geom_brep.payload else {
            panic!("expected Brep payload");
        };
        assert!(records.native);
        assert_eq!(records.system, "E3D");
        assert_eq!(records.bodies.len(), 1);
        let brep_record = records.bodies[0].brep.as_ref().unwrap();
        let restored = e3d_model::brep::BrepBody::from_record(brep_record).unwrap();
        let (bmin, bmax) = restored.bounds().unwrap();
        let center_x = (bmin[0] + bmax[0]) * 0.5;
        assert!((center_x - 200.0).abs() < 1e-3, "center_x={center_x}");

        // Simulate on_scene_cleared resetting anchor.
        offset = None;
        let elem_mesh2 = sample_box_element(RefNo::new(10, 3), [9000.0, 0.0, 0.0], None);
        let _ = convert_one_element(&elem_mesh2, E3dBackendKind::ManifoldMesh, &mut offset);
        assert!((offset.unwrap()[0] - 9000.0).abs() < 1e-3);
    }
}
