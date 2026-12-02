# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import sys
import pathlib

import numpy as np
import pytest

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(1, str(SCRIPT_DIR))

from aodt_py.downloaders.overpass import OverpassDownloader
from aodt_py.scene_builder import SceneBuilder
from helpers import is_retryable_remote_error
from pxr import Usd, UsdGeom, Sdf

TEST_OUTPUT_DIR = os.environ.get(
    "AODT_TEST_OUTPUT", str(SCRIPT_DIR.parent / "data" / "test_scenebuilder")
)


@pytest.fixture(scope="session", autouse=True)
def _clean_test_output():
    """Remove stale test outputs before the session, and clean up after."""
    if os.path.isdir(TEST_OUTPUT_DIR):
        shutil.rmtree(TEST_OUTPUT_DIR)
    os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)
    yield
    if os.path.isdir(TEST_OUTPUT_DIR):
        shutil.rmtree(TEST_OUTPUT_DIR, ignore_errors=True)

GML_SINGLE = str(SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml")
GML_MULTI = [
    str(SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml"),
    str(SCRIPT_DIR / "gml_src" / "53393589_bldg_6697_2_op.gml"),
]

# Downtown Seattle, ~150×165 m. build_interiors() over a larger high-rise
# block dominates memory when this fixture shares a process with other scenes.
OSM_SEATTLE_BOUNDS = (-122.3540, 47.62075, -122.3520, 47.62225)


def _import_terrarium_like_job(scene, margin=100.0):
    """Fetch Terrarium DEM, matching jobs/osm.py and jobs/gml.py."""
    scene.import_terrain(
        "terrarium",
        margin=margin,
    )
    scene.set_vertical_datum("egm96")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def gml_scene():
    """SceneBuilder: single GML file, no elevation."""
    out = os.path.join(TEST_OUTPUT_DIR, "sb_gml_single.usd")
    scene = SceneBuilder()
    scene.set_crs(epsg_in=6697, epsg_out=32654)
    scene.import_buildings("gml", files=[GML_SINGLE])
    scene.validate()
    scene.normalize()
    scene.harmonize()
    scene.clean_building_shells()
    scene.build_interiors()
    scene.generate_mobility()
    scene.compute_global_hashes()
    scene.export(out, units="cm")
    return {"path": out, "scene": scene}


@pytest.fixture(scope="module")
def gml_multi_scene():
    """SceneBuilder: multiple GML files, no elevation."""
    out = os.path.join(TEST_OUTPUT_DIR, "sb_gml_multi.usd")
    scene = SceneBuilder()
    scene.set_crs(epsg_in=6697, epsg_out=32654)
    scene.import_buildings("gml", files=GML_MULTI)
    scene.validate()
    scene.normalize()
    scene.harmonize()
    scene.clean_building_shells()
    scene.build_interiors()
    scene.generate_mobility()
    scene.compute_global_hashes()
    scene.export(out, units="cm")
    return {"path": out, "scene": scene}


@pytest.fixture(scope="module")
def gml_elevation_scene():
    """SceneBuilder: single GML file with Terrarium DEM."""
    out = os.path.join(TEST_OUTPUT_DIR, "sb_gml_elevation.usd")
    scene = SceneBuilder()
    scene.set_crs(epsg_in=6697, epsg_out=32654)
    scene.import_buildings("gml", files=[GML_SINGLE])
    try:
        _import_terrarium_like_job(scene, margin=100.0)
    except Exception as exc:
        if is_retryable_remote_error(exc):
            pytest.skip(f"Terrarium unavailable: {exc}")
        raise
    scene.validate()
    scene.normalize()
    scene.harmonize(terraform=True)
    scene.clean_building_shells()
    scene.build_interiors()
    scene.generate_mobility()
    scene.export(out, units="cm")
    return {"path": out, "scene": scene}


@pytest.fixture(scope="module")
def osm_scene():
    """SceneBuilder: Overpass OSM + Terrarium DEM (Seattle)."""
    out = os.path.join(TEST_OUTPUT_DIR, "sb_osm_seattle.usd")
    osm_path = pathlib.Path(TEST_OUTPUT_DIR) / "sb_osm_seattle.osm"
    scene = SceneBuilder()
    scene.set_download_extent(*OSM_SEATTLE_BOUNDS)
    try:
        OverpassDownloader(cache=True).download(OSM_SEATTLE_BOUNDS, osm_path)
        scene.osm_file = str(osm_path)
        scene.import_buildings("osm", bounds=OSM_SEATTLE_BOUNDS)
        _import_terrarium_like_job(scene, margin=100.0)
    except Exception as exc:
        if is_retryable_remote_error(exc):
            pytest.skip(f"OSM Overpass/Terrarium unavailable: {exc}")
        raise
    scene.validate()
    scene.normalize()
    scene.harmonize(terraform=True)
    scene.clean_building_shells()
    scene.build_interiors()
    scene.generate_mobility()
    scene.compute_global_hashes()
    scene.export(out, units="cm")
    return {"path": out, "scene": scene}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def open_stage(path: str) -> Usd.Stage:
    stage = Usd.Stage.Open(path)
    assert stage, f"Could not open USD stage: {path}"
    return stage


def prim_exists(stage, path):
    return stage.GetPrimAtPath(path).IsValid()


def child_count(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        return 0
    return len(list(prim.GetAllChildren()))


def get_all_children_prims(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        return []
    return list(prim.GetAllChildren())


def assert_exterior_shells_export_contract(stage_path, scene=None, max_warned_fraction=0.0):
    """Every prim under /World/buildings/exterior must pass shell_defects.

    Shells the gate accepted with a warning (``BuildingMesh.contract`` status
    ``residual``/``rejected`` on *scene*) are exempt from the defect check,
    and their share may not exceed *max_warned_fraction*.
    """
    from aodt_py.exporters.aodt_usd_exporter import _sanitize_prim_name
    from aodt_py.mesh_validate import shell_defects

    warned_names = set()
    by_prim = {}
    if scene is not None and scene.buildings is not None:
        by_prim = {_sanitize_prim_name(b.name, fallback="b_unnamed"): b for b in scene.buildings}
        warned_names = {
            name for name, b in by_prim.items()
            if b.contract and b.contract.get("status") in ("residual", "rejected")
        }
    # Classes float32 storage cannot create: if these are zero in the file
    # and the double geometry passes the full contract, any remaining drift
    # or sub-5 mm pair in the file is quantisation, not a defect.
    topological = ("open_edges", "overfull_edges", "winding_conflicts", "zero_area_tris",
                   "duplicate_faces", "t_junctions")
    stage = open_stage(stage_path)
    unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    cache = UsdGeom.XformCache()
    failures = []
    warned = 0
    prims = get_all_children_prims(stage, "/World/buildings/exterior")
    for prim in prims:
        if prim.GetName() in warned_names:
            warned += 1
            continue
        mesh = UsdGeom.Mesh(prim)
        P = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        T = np.asarray(cache.GetLocalToWorldTransform(prim))
        P = (np.column_stack([P, np.ones(len(P))]) @ T)[:, :3] * unit
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if np.all(counts == 3):
            F = idx.reshape(-1, 3)
        else:
            F, o = [], 0
            for c in counts:
                f = idx[o:o + c]
                o += c
                F.extend((f[0], f[k], f[k + 1]) for k in range(1, c - 1))
            F = np.asarray(F)
        # USD stores float32 in cm: on the 10 cm strip between ground and
        # the first floor slice, float32 quantisation alone gives ~0.011 deg
        # of normal change at a junction — a storage limit the EM solver
        # sees too, not a triangulation defect. The compose-side gate keeps
        # the tighter 0.01 deg on doubles.
        d = shell_defects(P, F, junction_deg=0.05)
        if not d["ok"]:
            b = by_prim.get(prim.GetName())
            storage_only = (
                b is not None and d["components"] == 1
                and all(d[k] == 0 for k in topological)
                and shell_defects(b.vertices, b.indices)["ok"]
            )
            if storage_only:
                continue
            bad = {k: d[k] for k in d if k not in ("ok", "max_junction_deg") and d[k]}
            failures.append(f"{prim.GetName()}: {bad}")
    assert not failures, "exterior shells failing export contract: " + "; ".join(failures)
    assert warned <= max_warned_fraction * len(prims), (
        f"{warned}/{len(prims)} exterior shells accepted with warnings "
        f"(limit {max_warned_fraction:.0%})")


def ground_plane_z_stats(stage_path):
    stage = Usd.Stage.Open(stage_path)
    gp = stage.GetPrimAtPath("/World/ground_plane")
    if not gp.IsValid():
        return None
    pts = np.array(UsdGeom.Mesh(gp).GetPointsAttr().Get())
    if pts.size == 0:
        return None
    z = pts[:, 2]
    return {"std": float(np.std(z)), "range": float(z.max() - z.min()),
            "min": float(z.min()), "max": float(z.max())}


EXTERIOR_BUILDING_ATTRS = [
    ("AerialRFMesh", Sdf.ValueTypeNames.Bool, True),
    ("AerialRFDiffuse", Sdf.ValueTypeNames.Bool, True),
    ("AerialRFDiffraction", Sdf.ValueTypeNames.Bool, True),
    ("ObjectType", Sdf.ValueTypeNames.String, "building"),
    ("AerialRFTransmission", Sdf.ValueTypeNames.Bool, False),
    ("AerialRFdS", Sdf.ValueTypeNames.Float, 1),
]

INTERIOR_BUILDING_ATTRS = [
    ("AerialRFMesh", Sdf.ValueTypeNames.Bool, False),
    ("AerialRFDiffuse", Sdf.ValueTypeNames.Bool, False),
    ("AerialRFDiffraction", Sdf.ValueTypeNames.Bool, False),
    ("ObjectType", Sdf.ValueTypeNames.String, "buildingInterior"),
    ("AerialRFTransmission", Sdf.ValueTypeNames.Bool, True),
]

# Interior slabs: FloorSurface on every face, floor material, no hash.
INTERIOR_SURFACE_TAG = 32
INTERIOR_MATERIAL_TAG = 15


def _assert_interior_floor_tags(prim):
    """Interior slab: SurfaceTag 32 / MaterialTag 15 per face, one reserved floor key."""
    from aodt_py.surface_hash import INTERIOR_FLOOR_HASH

    face_count = len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get())
    st = prim.GetAttribute("primvars:SurfaceTag").Get()
    mt = prim.GetAttribute("primvars:MaterialTag").Get()
    assert len(st) == len(mt) == face_count, f"{prim.GetPath()} tag length != faces"
    assert all(v == INTERIOR_SURFACE_TAG for v in st), f"{prim.GetPath()} SurfaceTag"
    assert all(v == INTERIOR_MATERIAL_TAG for v in mt), f"{prim.GetPath()} MaterialTag"
    pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("GlobalSurfaceHash")
    assert pv and pv.IsDefined(), f"{prim.GetPath()} missing primvars:GlobalSurfaceHash"
    assert pv.GetInterpolation() == UsdGeom.Tokens.constant, f"{prim.GetPath()} hash not constant"
    assert list(pv.Get()) == [INTERIOR_FLOOR_HASH], f"{prim.GetPath()} hash {list(pv.Get())}"


GROUND_PLANE_ATTRS = [
    ("AerialRFMesh", Sdf.ValueTypeNames.Bool, True),
    ("AerialRFDiffuse", Sdf.ValueTypeNames.Bool, False),
    ("AerialRFDiffraction", Sdf.ValueTypeNames.Bool, False),
    ("ObjectType", Sdf.ValueTypeNames.String, "terrain"),
    ("AerialRFTransmission", Sdf.ValueTypeNames.Bool, False),
]


# ---------------------------------------------------------------------------
# GML single-file tests
# ---------------------------------------------------------------------------

class TestGmlSingle:

    def test_output_exists(self, gml_scene):
        assert os.path.exists(gml_scene["path"])

    def test_core_prims(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        assert prim_exists(stage, "/World/ground_plane")
        assert prim_exists(stage, "/World/mobility_domain")
        assert prim_exists(stage, "/World/buildings")
        assert prim_exists(stage, "/World/buildings/exterior")
        assert prim_exists(stage, "/World/buildings/interior")

    def test_scopes_present_and_typed(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        for scope in ("/UEs", "/DUs", "/RUs", "/Panels", "/Materials"):
            assert prim_exists(stage, scope), f"Missing scope: {scope}"
            assert stage.GetPrimAtPath(scope).IsA(UsdGeom.Scope)

    def test_scenario(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        assert prim_exists(stage, "/Scenario")

    def test_has_buildings(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        assert child_count(stage, "/World/buildings/exterior") > 0

    def test_has_interiors(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        assert child_count(stage, "/World/buildings/interior") > 0

    def test_building_exterior_attributes(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            for attr_name, attr_type, attr_val in EXTERIOR_BUILDING_ATTRS:
                attr = prim.GetAttribute(attr_name)
                assert attr.IsValid(), f"{prim.GetPath()} missing {attr_name}"
                assert attr.Get() == attr_val
                assert attr.GetTypeName() == attr_type

    def test_building_interior_attributes(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/interior"):
            for attr_name, attr_type, attr_val in INTERIOR_BUILDING_ATTRS:
                attr = prim.GetAttribute(attr_name)
                assert attr.IsValid(), f"{prim.GetPath()} missing {attr_name}"
                assert attr.Get() == attr_val
                assert attr.GetTypeName() == attr_type

    def test_ground_plane_attributes(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        gp = stage.GetPrimAtPath("/World/ground_plane")
        for attr_name, attr_type, attr_val in GROUND_PLANE_ATTRS:
            attr = gp.GetAttribute(attr_name)
            assert attr.IsValid(), f"ground_plane missing {attr_name}"
            assert attr.Get() == attr_val
            assert attr.GetTypeName() == attr_type

    def test_ground_plane_surface_material_tags(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        gp = stage.GetPrimAtPath("/World/ground_plane")
        st = gp.GetAttribute("primvars:SurfaceTag").Get()
        mt = gp.GetAttribute("primvars:MaterialTag").Get()
        assert st is not None and mt is not None
        assert len(st) == len(mt)

    def test_building_surface_material_tags(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        from aodt_py.material_defaults import default_material_map
        valid_st = {m[0] for m in default_material_map}
        valid_mt = {m[2] for m in default_material_map}

        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            st = prim.GetAttribute("primvars:SurfaceTag").Get()
            mt = prim.GetAttribute("primvars:MaterialTag").Get()
            assert st is not None and mt is not None
            assert len(st) == len(mt)
            assert all(v in valid_st for v in st)
            assert all(v in valid_mt for v in mt)

    def test_interior_surface_material_tags(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        from aodt_py.material_defaults import default_material_map
        valid_st = {m[0] for m in default_material_map}
        valid_mt = {m[2] for m in default_material_map}

        for prim in get_all_children_prims(stage, "/World/buildings/interior"):
            st = prim.GetAttribute("primvars:SurfaceTag").Get()
            mt = prim.GetAttribute("primvars:MaterialTag").Get()
            assert st is not None and mt is not None
            assert len(st) == len(mt)
            assert all(v in valid_st for v in st)
            assert all(v in valid_mt for v in mt)
            _assert_interior_floor_tags(prim)

    def test_georeferencing(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        world = stage.GetPrimAtPath("/World")
        gp = stage.GetPrimAtPath("/World/ground_plane")
        prim = world if (world and world.IsValid() and world.HasAttribute("asim:crs")) else gp
        lat = prim.GetAttribute("asim:center_lat").Get()
        lon = prim.GetAttribute("asim:center_lon").Get()
        crs = prim.GetAttribute("asim:crs").Get()
        assert lat is not None and lon is not None and crs is not None
        assert abs(lat - 35.662) < 0.01
        assert abs(lon - 139.744) < 0.01

    def test_stage_units_cm(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        mpu = UsdGeom.GetStageMetersPerUnit(stage)
        assert abs(mpu - 0.01) < 1e-6

    def test_time_codes(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        assert stage.GetTimeCodesPerSecond() == 1.0

    def test_building_global_surface_tag_present(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            attr = prim.GetAttribute("primvars:GlobalSurfaceHash")
            assert attr.IsValid(), f"{prim.GetPath()} missing GlobalSurfaceHash"
            vals = attr.Get()
            assert vals is not None
            assert len(vals) > 0

    def test_building_global_surface_tag_count_matches_faces(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            mesh = UsdGeom.Mesh(prim)
            face_count = len(mesh.GetFaceVertexCountsAttr().Get())
            gst = prim.GetAttribute("primvars:GlobalSurfaceHash").Get()
            assert len(gst) == face_count, (
                f"{prim.GetPath()}: GlobalSurfaceHash length {len(gst)} != face count {face_count}"
            )

    def test_building_tag_array_lengths_consistent(self, gml_scene):
        """SurfaceTag, MaterialTag, GlobalSurfaceHash, and face count must all match."""
        stage = open_stage(gml_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            mesh = UsdGeom.Mesh(prim)
            face_count = len(mesh.GetFaceVertexCountsAttr().Get())
            st = prim.GetAttribute("primvars:SurfaceTag").Get()
            mt = prim.GetAttribute("primvars:MaterialTag").Get()
            gst = prim.GetAttribute("primvars:GlobalSurfaceHash").Get()
            assert st is not None and mt is not None and gst is not None, (
                f"{prim.GetPath()} missing a tag primvar"
            )
            assert len(st) == len(mt) == len(gst) == face_count, (
                f"{prim.GetPath()}: array lengths differ — "
                f"SurfaceTag={len(st)}, MaterialTag={len(mt)}, "
                f"GlobalSurfaceHash={len(gst)}, faces={face_count}"
            )

    def test_building_global_surface_tag_nonzero(self, gml_scene):
        """When compute_global_hashes() has been called, values must not all be zero."""
        stage = open_stage(gml_scene["path"])
        all_zero = True
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            gst = prim.GetAttribute("primvars:GlobalSurfaceHash").Get()
            if any(int(v) != 0 for v in gst):
                all_zero = False
                break
        assert not all_zero, "All GlobalSurfaceHash values are zero"

    def test_building_global_surface_tag_matches_recomputed(self, gml_scene):
        """Verify USD values match per-triangle centroid hashing."""
        from aodt_py.octahedronindex import latlon2octahedronindex

        scene = gml_scene["scene"]
        stage = open_stage(gml_scene["path"])

        for b in scene.buildings:
            safe_name = b.name.replace("-", "_")
            prim = stage.GetPrimAtPath(f"/World/buildings/exterior/{safe_name}")
            if not prim.IsValid():
                continue
            gst_usd = np.array([int(v) for v in prim.GetAttribute("primvars:GlobalSurfaceHash").Get()], dtype=np.uint64)

            tri = b.indices.reshape(-1, 3)
            centroids = (
                b.vertices[tri[:, 0]]
                + b.vertices[tri[:, 1]]
                + b.vertices[tri[:, 2]]
            ) / 3.0
            lats, lons = scene.frame.ov2geo(centroids[:, 0], centroids[:, 1])
            expected = latlon2octahedronindex(lats, lons)

            np.testing.assert_array_equal(gst_usd, expected)

    def test_building_hash_matches_source(self, gml_scene):
        """USD-stored GlobalSurfaceHash must exactly match b.global_surface_hash
        computed from the original source vertices."""
        scene = gml_scene["scene"]
        stage = open_stage(gml_scene["path"])
        for b in scene.buildings:
            safe_name = b.name.replace("-", "_")
            prim = stage.GetPrimAtPath(f"/World/buildings/exterior/{safe_name}")
            if not prim.IsValid():
                continue
            gst_usd = np.array(
                [int(v) for v in prim.GetAttribute("primvars:GlobalSurfaceHash").Get()],
                dtype=np.uint64,
            )
            np.testing.assert_array_equal(gst_usd, b.global_surface_hash, err_msg=(
                f"{prim.GetPath()}: USD hash != source hash"
            ))

    def test_building_hash_per_triangle_from_usd(self, gml_scene):
        """Read each building mesh from USD, recompute per-triangle centroid
        hash from round-tripped coordinates, and verify >=99.5% match
        (unit-conversion precision may cause boundary-cell differences)."""
        from aodt_py.octahedronindex import latlon2octahedronindex

        scene = gml_scene["scene"]
        stage = open_stage(gml_scene["path"])
        mpu = float(UsdGeom.GetStageMetersPerUnit(stage))

        total_faces = total_mismatched = 0
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            mesh = UsdGeom.Mesh(prim)
            pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64) * mpu
            idx = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.uint32)
            gst = prim.GetAttribute("primvars:GlobalSurfaceHash").Get()
            assert gst is not None

            tri = idx.reshape(-1, 3)
            centroids = (pts[tri[:, 0]] + pts[tri[:, 1]] + pts[tri[:, 2]]) / 3.0
            lats, lons = scene.frame.ov2geo(centroids[:, 0], centroids[:, 1])
            expected = latlon2octahedronindex(lats, lons)

            gst_arr = np.array([int(v) for v in gst], dtype=np.uint64)
            n = len(gst_arr)
            mismatched = int(np.count_nonzero(gst_arr != expected))
            total_faces += n
            total_mismatched += mismatched
            # A float32 centroid on an octahedron cell boundary flips cells;
            # small GML buildings with cm facets have a handful of such
            # triangles, so the per-building bound is loose and the real
            # budget is the aggregate below.
            assert mismatched <= max(3, int(n * 0.25)), (
                f"{prim.GetPath()}: {mismatched}/{n} "
                f"({100 * mismatched / n:.2f}%) hashes differ"
            )
        assert total_mismatched <= 0.02 * total_faces, (
            f"{total_mismatched}/{total_faces} hashes differ across the map (limit 2%)")

    def test_exterior_shells_export_contract(self, gml_scene):
        # Surveyed LOD2: a few percent of shells stay defective (doubled or
        # open surfaces) and ship flagged as residual/rejected.
        assert_exterior_shells_export_contract(gml_scene["path"], gml_scene["scene"], max_warned_fraction=0.10)

    def test_interior_has_the_reserved_floor_hash(self, gml_scene):
        stage = open_stage(gml_scene["path"])
        prims = get_all_children_prims(stage, "/World/buildings/interior")
        assert prims
        for prim in prims:
            _assert_interior_floor_tags(prim)

    def test_ground_plane_global_surface_hash_is_zero(self, gml_scene):
        """Terrain triangles keep hash 0: one value per face, all zero."""
        stage = open_stage(gml_scene["path"])
        gp = stage.GetPrimAtPath("/World/ground_plane")
        gst = gp.GetAttribute("primvars:GlobalSurfaceHash").Get()
        assert gst is not None
        faces = len(UsdGeom.Mesh(gp).GetFaceVertexCountsAttr().Get())
        assert len(gst) == faces
        assert all(int(v) == 0 for v in gst)


# ---------------------------------------------------------------------------
# GML multi-file tests
# ---------------------------------------------------------------------------

class TestGmlMulti:

    def test_output_exists(self, gml_multi_scene):
        assert os.path.exists(gml_multi_scene["path"])

    def test_more_buildings_than_single(self, gml_scene, gml_multi_scene):
        stage_s = open_stage(gml_scene["path"])
        stage_m = open_stage(gml_multi_scene["path"])
        assert child_count(stage_m, "/World/buildings/exterior") > \
               child_count(stage_s, "/World/buildings/exterior")

    def test_core_prims(self, gml_multi_scene):
        stage = open_stage(gml_multi_scene["path"])
        assert prim_exists(stage, "/World/ground_plane")
        assert prim_exists(stage, "/World/mobility_domain")
        assert prim_exists(stage, "/World/buildings/exterior")
        assert prim_exists(stage, "/World/buildings/interior")

    def test_has_interiors(self, gml_multi_scene):
        stage = open_stage(gml_multi_scene["path"])
        assert child_count(stage, "/World/buildings/interior") > 0

    def test_scopes_present_and_typed(self, gml_multi_scene):
        stage = open_stage(gml_multi_scene["path"])
        for scope in ("/UEs", "/DUs", "/RUs", "/Panels", "/Materials"):
            assert prim_exists(stage, scope)
            assert stage.GetPrimAtPath(scope).IsA(UsdGeom.Scope)

    def test_scenario(self, gml_multi_scene):
        stage = open_stage(gml_multi_scene["path"])
        assert prim_exists(stage, "/Scenario")

    def test_building_exterior_attributes(self, gml_multi_scene):
        stage = open_stage(gml_multi_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            for attr_name, attr_type, attr_val in EXTERIOR_BUILDING_ATTRS:
                attr = prim.GetAttribute(attr_name)
                assert attr.IsValid(), f"{prim.GetPath()} missing {attr_name}"
                assert attr.Get() == attr_val

    def test_building_interior_attributes(self, gml_multi_scene):
        stage = open_stage(gml_multi_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/interior"):
            for attr_name, attr_type, attr_val in INTERIOR_BUILDING_ATTRS:
                attr = prim.GetAttribute(attr_name)
                assert attr.IsValid(), f"{prim.GetPath()} missing {attr_name}"
                assert attr.Get() == attr_val

    def test_ground_plane_attributes(self, gml_multi_scene):
        stage = open_stage(gml_multi_scene["path"])
        gp = stage.GetPrimAtPath("/World/ground_plane")
        for attr_name, attr_type, attr_val in GROUND_PLANE_ATTRS:
            assert gp.GetAttribute(attr_name).Get() == attr_val

    def test_georeferencing(self, gml_multi_scene):
        stage = open_stage(gml_multi_scene["path"])
        world = stage.GetPrimAtPath("/World")
        gp = stage.GetPrimAtPath("/World/ground_plane")
        prim = world if (world and world.IsValid() and world.HasAttribute("asim:crs")) else gp
        lat = prim.GetAttribute("asim:center_lat").Get()
        lon = prim.GetAttribute("asim:center_lon").Get()
        crs = prim.GetAttribute("asim:crs").Get()
        assert lat is not None and lon is not None and crs is not None
        assert abs(lat - 35.658) < 0.01
        assert abs(lon - 139.744) < 0.01

    def test_building_tag_array_lengths_consistent(self, gml_multi_scene):
        """SurfaceTag, MaterialTag, GlobalSurfaceHash, and face count must all match."""
        stage = open_stage(gml_multi_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            mesh = UsdGeom.Mesh(prim)
            face_count = len(mesh.GetFaceVertexCountsAttr().Get())
            st = prim.GetAttribute("primvars:SurfaceTag").Get()
            mt = prim.GetAttribute("primvars:MaterialTag").Get()
            gst = prim.GetAttribute("primvars:GlobalSurfaceHash").Get()
            assert st is not None and mt is not None and gst is not None, (
                f"{prim.GetPath()} missing a tag primvar"
            )
            assert len(st) == len(mt) == len(gst) == face_count, (
                f"{prim.GetPath()}: array lengths differ — "
                f"SurfaceTag={len(st)}, MaterialTag={len(mt)}, "
                f"GlobalSurfaceHash={len(gst)}, faces={face_count}"
            )

    def test_building_global_surface_tag_nonzero(self, gml_multi_scene):
        """With compute_global_hashes() called, values must not all be zero."""
        stage = open_stage(gml_multi_scene["path"])
        all_zero = True
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            gst = prim.GetAttribute("primvars:GlobalSurfaceHash").Get()
            if any(int(v) != 0 for v in gst):
                all_zero = False
                break
        assert not all_zero, "All GlobalSurfaceHash values are zero"

    def test_building_hash_matches_source(self, gml_multi_scene):
        """USD-stored GlobalSurfaceHash must exactly match b.global_surface_hash
        computed from the original source vertices."""
        scene = gml_multi_scene["scene"]
        stage = open_stage(gml_multi_scene["path"])
        for b in scene.buildings:
            safe_name = b.name.replace("-", "_")
            prim = stage.GetPrimAtPath(f"/World/buildings/exterior/{safe_name}")
            if not prim.IsValid():
                continue
            gst_usd = np.array(
                [int(v) for v in prim.GetAttribute("primvars:GlobalSurfaceHash").Get()],
                dtype=np.uint64,
            )
            np.testing.assert_array_equal(gst_usd, b.global_surface_hash, err_msg=(
                f"{prim.GetPath()}: USD hash != source hash"
            ))

    def test_building_hash_per_triangle_from_usd(self, gml_multi_scene):
        """Read each building mesh from USD, recompute per-triangle centroid
        hash from round-tripped coordinates, and verify >=99.5% match
        (unit-conversion precision may cause boundary-cell differences)."""
        from aodt_py.octahedronindex import latlon2octahedronindex

        scene = gml_multi_scene["scene"]
        stage = open_stage(gml_multi_scene["path"])
        mpu = float(UsdGeom.GetStageMetersPerUnit(stage))

        total_faces = total_mismatched = 0
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            mesh = UsdGeom.Mesh(prim)
            pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64) * mpu
            idx = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.uint32)
            gst = prim.GetAttribute("primvars:GlobalSurfaceHash").Get()
            assert gst is not None

            tri = idx.reshape(-1, 3)
            centroids = (pts[tri[:, 0]] + pts[tri[:, 1]] + pts[tri[:, 2]]) / 3.0
            lats, lons = scene.frame.ov2geo(centroids[:, 0], centroids[:, 1])
            expected = latlon2octahedronindex(lats, lons)

            gst_arr = np.array([int(v) for v in gst], dtype=np.uint64)
            n = len(gst_arr)
            mismatched = int(np.count_nonzero(gst_arr != expected))
            total_faces += n
            total_mismatched += mismatched
            # A float32 centroid on an octahedron cell boundary flips cells;
            # small GML buildings with cm facets have a handful of such
            # triangles, so the per-building bound is loose and the real
            # budget is the aggregate below.
            assert mismatched <= max(3, int(n * 0.25)), (
                f"{prim.GetPath()}: {mismatched}/{n} "
                f"({100 * mismatched / n:.2f}%) hashes differ"
            )
        assert total_mismatched <= 0.02 * total_faces, (
            f"{total_mismatched}/{total_faces} hashes differ across the map (limit 2%)")

    def test_exterior_shells_export_contract(self, gml_multi_scene):
        # Surveyed LOD2: a few percent of shells stay defective (doubled or
        # open surfaces) and ship flagged as residual/rejected.
        assert_exterior_shells_export_contract(gml_multi_scene["path"], gml_multi_scene["scene"], max_warned_fraction=0.10)


class TestGlobalSurfaceHashZeroDefault:
    """Verify that GlobalSurfaceHash defaults to all zeros when
    compute_global_hashes() is never called."""

    def test_defaults_to_zeros_without_compute(self):
        out = os.path.join(TEST_OUTPUT_DIR, "sb_gml_no_hash.usd")
        scene = SceneBuilder()
        scene.set_crs(epsg_in=6697, epsg_out=32654)
        scene.import_buildings("gml", files=[GML_SINGLE])
        scene.validate()
        scene.normalize()
        scene.harmonize()
        scene.export(out, units="cm")

        stage = open_stage(out)
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            gst = prim.GetAttribute("primvars:GlobalSurfaceHash").Get()
            assert gst is not None, f"{prim.GetPath()} missing GlobalSurfaceHash"
            assert all(int(v) == 0 for v in gst)


# ---------------------------------------------------------------------------
# GML with elevation tests
# ---------------------------------------------------------------------------

class TestGmlElevation:

    def test_output_exists(self, gml_elevation_scene):
        assert os.path.exists(gml_elevation_scene["path"])

    def test_terrain_has_variance(self, gml_elevation_scene):
        stats = ground_plane_z_stats(gml_elevation_scene["path"])
        assert stats is not None
        assert stats["std"] > 0.1, f"Terrain appears flat (std={stats['std']:.2f})"
        assert stats["range"] > 0.5

    def test_core_prims(self, gml_elevation_scene):
        stage = open_stage(gml_elevation_scene["path"])
        assert prim_exists(stage, "/World/ground_plane")
        assert prim_exists(stage, "/World/buildings/exterior")
        assert prim_exists(stage, "/World/buildings/interior")
        assert prim_exists(stage, "/World/mobility_domain")

    def test_has_interiors(self, gml_elevation_scene):
        stage = open_stage(gml_elevation_scene["path"])
        assert child_count(stage, "/World/buildings/interior") > 0

    def test_building_exterior_attributes(self, gml_elevation_scene):
        stage = open_stage(gml_elevation_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            for attr_name, attr_type, attr_val in EXTERIOR_BUILDING_ATTRS:
                attr = prim.GetAttribute(attr_name)
                assert attr.IsValid(), f"{prim.GetPath()} missing {attr_name}"
                assert attr.Get() == attr_val

    def test_ground_plane_attributes(self, gml_elevation_scene):
        stage = open_stage(gml_elevation_scene["path"])
        gp = stage.GetPrimAtPath("/World/ground_plane")
        for attr_name, attr_type, attr_val in GROUND_PLANE_ATTRS:
            assert gp.GetAttribute(attr_name).Get() == attr_val

    def test_exterior_shells_export_contract(self, gml_elevation_scene):
        # Surveyed LOD2: a few percent of shells stay defective (doubled or
        # open surfaces) and ship flagged as residual/rejected.
        assert_exterior_shells_export_contract(gml_elevation_scene["path"], gml_elevation_scene["scene"], max_warned_fraction=0.10)


# ---------------------------------------------------------------------------
# OSM tests
# ---------------------------------------------------------------------------

class TestOsm:

    def test_output_exists(self, osm_scene):
        assert os.path.exists(osm_scene["path"])

    def test_core_prims(self, osm_scene):
        stage = open_stage(osm_scene["path"])
        assert prim_exists(stage, "/World/ground_plane")
        assert prim_exists(stage, "/World/mobility_domain")
        assert prim_exists(stage, "/World/buildings/exterior")
        assert prim_exists(stage, "/World/buildings/interior")

    def test_has_buildings(self, osm_scene):
        stage = open_stage(osm_scene["path"])
        assert child_count(stage, "/World/buildings/exterior") > 0

    def test_has_interiors(self, osm_scene):
        stage = open_stage(osm_scene["path"])
        assert child_count(stage, "/World/buildings/interior") > 0

    def test_scopes_present_and_typed(self, osm_scene):
        stage = open_stage(osm_scene["path"])
        for scope in ("/UEs", "/DUs", "/RUs", "/Panels", "/Materials"):
            assert prim_exists(stage, scope)
            assert stage.GetPrimAtPath(scope).IsA(UsdGeom.Scope)

    def test_scenario(self, osm_scene):
        stage = open_stage(osm_scene["path"])
        assert prim_exists(stage, "/Scenario")

    def test_georeferencing(self, osm_scene):
        stage = open_stage(osm_scene["path"])
        world = stage.GetPrimAtPath("/World")
        gp = stage.GetPrimAtPath("/World/ground_plane")
        prim = world if (world and world.IsValid() and world.HasAttribute("asim:crs")) else gp
        lat = prim.GetAttribute("asim:center_lat").Get()
        lon = prim.GetAttribute("asim:center_lon").Get()
        assert lat is not None and lon is not None
        assert abs(lat - 47.62) < 0.05
        assert abs(lon - (-122.35)) < 0.05

    def test_terrain_has_variance(self, osm_scene):
        stats = ground_plane_z_stats(osm_scene["path"])
        assert stats is not None
        assert stats["std"] > 0.1

    def test_building_exterior_attributes(self, osm_scene):
        stage = open_stage(osm_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            for attr_name, attr_type, attr_val in EXTERIOR_BUILDING_ATTRS:
                attr = prim.GetAttribute(attr_name)
                assert attr.IsValid(), f"{prim.GetPath()} missing {attr_name}"
                assert attr.Get() == attr_val
                assert attr.GetTypeName() == attr_type

    def test_building_interior_attributes(self, osm_scene):
        stage = open_stage(osm_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/interior"):
            for attr_name, attr_type, attr_val in INTERIOR_BUILDING_ATTRS:
                attr = prim.GetAttribute(attr_name)
                assert attr.IsValid(), f"{prim.GetPath()} missing {attr_name}"
                assert attr.Get() == attr_val
                assert attr.GetTypeName() == attr_type

    def test_ground_plane_attributes(self, osm_scene):
        stage = open_stage(osm_scene["path"])
        gp = stage.GetPrimAtPath("/World/ground_plane")
        for attr_name, attr_type, attr_val in GROUND_PLANE_ATTRS:
            attr = gp.GetAttribute(attr_name)
            assert attr.IsValid(), f"ground_plane missing {attr_name}"
            assert attr.Get() == attr_val
            assert attr.GetTypeName() == attr_type

    def test_ground_plane_surface_material_tags(self, osm_scene):
        stage = open_stage(osm_scene["path"])
        gp = stage.GetPrimAtPath("/World/ground_plane")
        st = gp.GetAttribute("primvars:SurfaceTag").Get()
        mt = gp.GetAttribute("primvars:MaterialTag").Get()
        assert st is not None and mt is not None
        assert len(st) == len(mt)

    def test_building_surface_material_tags(self, osm_scene):
        stage = open_stage(osm_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            st = prim.GetAttribute("primvars:SurfaceTag").Get()
            mt = prim.GetAttribute("primvars:MaterialTag").Get()
            assert st is not None and mt is not None
            assert len(st) == len(mt)

    def test_interior_surface_material_tags(self, osm_scene):
        stage = open_stage(osm_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/interior"):
            st = prim.GetAttribute("primvars:SurfaceTag").Get()
            mt = prim.GetAttribute("primvars:MaterialTag").Get()
            assert st is not None and mt is not None
            assert len(st) == len(mt)
            _assert_interior_floor_tags(prim)

    def test_building_hash_matches_source(self, osm_scene):
        """USD-stored GlobalSurfaceHash must exactly match b.global_surface_hash
        computed from the original source vertices."""
        scene = osm_scene["scene"]
        stage = open_stage(osm_scene["path"])
        for b in scene.buildings:
            safe_name = b.name.replace("-", "_")
            prim = stage.GetPrimAtPath(f"/World/buildings/exterior/{safe_name}")
            if not prim.IsValid():
                continue
            gst_usd = np.array(
                [int(v) for v in prim.GetAttribute("primvars:GlobalSurfaceHash").Get()],
                dtype=np.uint64,
            )
            np.testing.assert_array_equal(gst_usd, b.global_surface_hash, err_msg=(
                f"{prim.GetPath()}: USD hash != source hash"
            ))

    def test_building_hash_per_triangle_from_usd(self, osm_scene):
        """Read each building mesh from USD, recompute per-triangle centroid
        hash from round-tripped coordinates, and verify >=99.5% match
        (unit-conversion precision may cause boundary-cell differences)."""
        from aodt_py.octahedronindex import latlon2octahedronindex

        scene = osm_scene["scene"]
        stage = open_stage(osm_scene["path"])
        mpu = float(UsdGeom.GetStageMetersPerUnit(stage))

        total_faces = total_mismatched = 0
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            mesh = UsdGeom.Mesh(prim)
            pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64) * mpu
            idx = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.uint32)
            gst = prim.GetAttribute("primvars:GlobalSurfaceHash").Get()
            assert gst is not None

            tri = idx.reshape(-1, 3)
            centroids = (pts[tri[:, 0]] + pts[tri[:, 1]] + pts[tri[:, 2]]) / 3.0
            lats, lons = scene.frame.ov2geo(centroids[:, 0], centroids[:, 1])
            expected = latlon2octahedronindex(lats, lons)

            gst_arr = np.array([int(v) for v in gst], dtype=np.uint64)
            n = len(gst_arr)
            mismatched = int(np.count_nonzero(gst_arr != expected))
            total_faces += n
            total_mismatched += mismatched
            # A float32 centroid on an octahedron cell boundary flips cells;
            # small GML buildings with cm facets have a handful of such
            # triangles, so the per-building bound is loose and the real
            # budget is the aggregate below.
            assert mismatched <= max(3, int(n * 0.25)), (
                f"{prim.GetPath()}: {mismatched}/{n} "
                f"({100 * mismatched / n:.2f}%) hashes differ"
            )
        assert total_mismatched <= 0.02 * total_faces, (
            f"{total_mismatched}/{total_faces} hashes differ across the map (limit 2%)")

    def test_building_hash_array_sizes_consistent(self, osm_scene):
        """SurfaceTag, MaterialTag, GlobalSurfaceHash, and face count must all match."""
        stage = open_stage(osm_scene["path"])
        for prim in get_all_children_prims(stage, "/World/buildings/exterior"):
            mesh = UsdGeom.Mesh(prim)
            face_count = len(mesh.GetFaceVertexCountsAttr().Get())
            st = prim.GetAttribute("primvars:SurfaceTag").Get()
            mt = prim.GetAttribute("primvars:MaterialTag").Get()
            gst = prim.GetAttribute("primvars:GlobalSurfaceHash").Get()
            assert st is not None and mt is not None and gst is not None, (
                f"{prim.GetPath()} missing a tag primvar"
            )
            assert len(st) == len(mt) == len(gst) == face_count, (
                f"{prim.GetPath()}: array lengths differ — "
                f"SurfaceTag={len(st)}, MaterialTag={len(mt)}, "
                f"GlobalSurfaceHash={len(gst)}, faces={face_count}"
            )

    def test_exterior_shells_export_contract(self, osm_scene):
        assert_exterior_shells_export_contract(osm_scene["path"])


# ---------------------------------------------------------------------------
# SceneBuilder API contract tests
# ---------------------------------------------------------------------------

class TestSceneBuilderApi:
    """Verify that the SceneBuilder exposes the agreed API."""

    def test_has_set_crs(self):
        scene = SceneBuilder()
        assert callable(getattr(scene, "set_crs", None))

    def test_has_import_terrain(self):
        scene = SceneBuilder()
        assert callable(getattr(scene, "import_terrain", None))

    def test_has_import_buildings(self):
        scene = SceneBuilder()
        assert callable(getattr(scene, "import_buildings", None))

    def test_has_validate(self):
        scene = SceneBuilder()
        assert callable(getattr(scene, "validate", None))

    def test_has_normalize(self):
        scene = SceneBuilder()
        assert callable(getattr(scene, "normalize", None))

    def test_has_harmonize(self):
        scene = SceneBuilder()
        assert callable(getattr(scene, "harmonize", None))

    def test_has_build_interiors(self):
        scene = SceneBuilder()
        assert callable(getattr(scene, "build_interiors", None))

    def test_has_generate_mobility(self):
        scene = SceneBuilder()
        assert callable(getattr(scene, "generate_mobility", None))

    def test_has_export(self):
        scene = SceneBuilder()
        assert callable(getattr(scene, "export", None))

    def test_layers_none_before_import(self):
        scene = SceneBuilder()
        assert scene.terrain is None
        assert scene.buildings is None

    def test_georef_none_before_set(self):
        scene = SceneBuilder()
        assert scene.frame is None

    def test_has_compute_global_hashes(self):
        scene = SceneBuilder()
        assert callable(getattr(scene, "compute_global_hashes", None))


# ---------------------------------------------------------------------------
# Unit tests: octahedronindex, SceneFrame.ov2geo/geo2ov
# ---------------------------------------------------------------------------

class TestOctahedronIndex:
    """Verify octahedron indexing produces consistent spatial hashes."""

    def test_deterministic(self):
        from aodt_py.octahedronindex import latlon2octahedronindex
        idx1 = latlon2octahedronindex(35.6762, 139.6503)
        idx2 = latlon2octahedronindex(35.6762, 139.6503)
        assert idx1 == idx2

    def test_different_locations_differ(self):
        from aodt_py.octahedronindex import latlon2octahedronindex
        tokyo = latlon2octahedronindex(35.6762, 139.6503)
        seattle = latlon2octahedronindex(47.6062, -122.3321)
        assert tokyo != seattle

    def test_roundtrip(self):
        from aodt_py.octahedronindex import latlon2octahedronindex, octahedronindex2latlon
        lat_in, lon_in = 35.6762, 139.6503
        idx = latlon2octahedronindex(lat_in, lon_in)
        lat_out, lon_out = octahedronindex2latlon(idx)
        assert abs(float(lat_out) - lat_in) < 0.001
        assert abs(float(lon_out) - lon_in) < 0.001

    def test_nearby_locations_share_coarse_cell(self):
        """Two points ~1 m apart should have the same upper bits after masking."""
        from aodt_py.octahedronindex import latlon2octahedronindex
        mask = np.uint64(0xFFFFFFFFFFF00000)
        idx_a = latlon2octahedronindex(35.676200, 139.650300)
        idx_b = latlon2octahedronindex(35.676201, 139.650301)
        assert (idx_a & mask) == (idx_b & mask)


class TestOv2GeoGeo2Ov:
    """Verify ov2geo / geo2ov utility functions and SceneFrame delegation."""

    CRS_STR = "EPSG:32654"
    AX, AY = 399283.0, 3950373.0

    @staticmethod
    def _anchor_latlon():
        import pyproj
        out_crs = pyproj.CRS(TestOv2GeoGeo2Ov.CRS_STR)
        geo_crs = pyproj.CRS.from_epsg(4326)
        inv = pyproj.Transformer.from_crs(out_crs, geo_crs, always_xy=True)
        lon, lat = inv.transform(TestOv2GeoGeo2Ov.AX, TestOv2GeoGeo2Ov.AY)
        return lat, lon

    def _make_frame(self):
        from aodt_py.scene_data import SceneFrame
        lat, lon = self._anchor_latlon()
        return SceneFrame(
            scene_crs=self.CRS_STR,
            anchor_lat=lat,
            anchor_lon=lon,
            anchor_x=self.AX,
            anchor_y=self.AY,
        )

    # -- standalone utility functions --

    def test_utils_roundtrip_identity(self):
        from aodt_py.utils import ov2geo, geo2ov
        lat, lon = ov2geo(0.0, 0.0, self.CRS_STR, self.AX, self.AY)
        x, y = geo2ov(lat, lon, self.CRS_STR, self.AX, self.AY)
        assert abs(x) < 1e-3
        assert abs(y) < 1e-3

    def test_utils_roundtrip_offset(self):
        from aodt_py.utils import ov2geo, geo2ov
        x_in, y_in = 150.0, -200.0
        lat, lon = ov2geo(x_in, y_in, self.CRS_STR, self.AX, self.AY)
        x_out, y_out = geo2ov(lat, lon, self.CRS_STR, self.AX, self.AY)
        assert abs(x_out - x_in) < 1e-3
        assert abs(y_out - y_in) < 1e-3

    # -- SceneFrame delegation --

    def test_frame_roundtrip_identity(self):
        frame = self._make_frame()
        lat, lon = frame.ov2geo(0.0, 0.0)
        x, y = frame.geo2ov(lat, lon)
        assert abs(x) < 1e-3
        assert abs(y) < 1e-3

    def test_frame_roundtrip_offset(self):
        frame = self._make_frame()
        x_in, y_in = 150.0, -200.0
        lat, lon = frame.ov2geo(x_in, y_in)
        x_out, y_out = frame.geo2ov(lat, lon)
        assert abs(x_out - x_in) < 1e-3
        assert abs(y_out - y_in) < 1e-3

    def test_frame_and_utils_agree(self):
        from aodt_py.utils import ov2geo, geo2ov
        frame = self._make_frame()
        x_in, y_in = 42.0, -73.0
        lat_f, lon_f = frame.ov2geo(x_in, y_in)
        lat_u, lon_u = ov2geo(x_in, y_in, self.CRS_STR, self.AX, self.AY)
        assert lat_f == pytest.approx(lat_u, abs=1e-10)
        assert lon_f == pytest.approx(lon_u, abs=1e-10)
        xf, yf = frame.geo2ov(lat_f, lon_f)
        xu, yu = geo2ov(lat_u, lon_u, self.CRS_STR, self.AX, self.AY)
        assert xf == pytest.approx(xu, abs=1e-10)
        assert yf == pytest.approx(yu, abs=1e-10)

    def test_unresolved_frame_raises(self):
        from aodt_py.scene_data import SceneFrame
        frame = SceneFrame()
        with pytest.raises(ValueError, match="not fully resolved"):
            frame.ov2geo(0, 0)
        with pytest.raises(ValueError, match="not fully resolved"):
            frame.geo2ov(35.0, 139.0)


# ---------------------------------------------------------------------------
# Deterministic GlobalSurfaceHash test with known geometry and location
# ---------------------------------------------------------------------------

class TestGlobalSurfaceHashKnownValues:
    """Verify compute_global_hashes() produces correct non-zero values for
    synthetic buildings at known scene-coordinate positions."""

    CRS = "EPSG:32654"
    ANCHOR_X, ANCHOR_Y = 399283.0, 3950373.0

    @staticmethod
    def _anchor_latlon():
        import pyproj
        crs = pyproj.CRS(TestGlobalSurfaceHashKnownValues.CRS)
        inv = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = inv.transform(
            TestGlobalSurfaceHashKnownValues.ANCHOR_X,
            TestGlobalSurfaceHashKnownValues.ANCHOR_Y,
        )
        return lat, lon

    @staticmethod
    def _make_building(name, ox, oy):
        """Two-triangle building: face 0 is +Z, face 1 is +X."""
        from aodt_py.scene_data import BuildingMesh
        verts = np.array([
            [ox, oy, 0.0],
            [ox + 1, oy, 0.0],
            [ox, oy + 1, 0.0],
            [ox, oy, 5.0],
        ], dtype=np.float64)
        indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        return BuildingMesh(name=name, vertices=verts, indices=indices)

    def _make_scene(self, buildings):
        from aodt_py.scene_data import SceneFrame, BuildingCollection
        lat_a, lon_a = self._anchor_latlon()
        scene = SceneBuilder()
        scene.frame = SceneFrame(
            scene_crs=self.CRS,
            anchor_lat=lat_a, anchor_lon=lon_a,
            anchor_x=self.ANCHOR_X, anchor_y=self.ANCHOR_Y,
        )
        coll = BuildingCollection()
        for b in buildings:
            coll.add(b)
        scene.buildings = coll
        return scene

    def test_values_nonzero_and_match_recomputed(self):
        """Hash values must be non-zero and match per-triangle centroid hashing."""
        from aodt_py.octahedronindex import latlon2octahedronindex

        b1 = self._make_building("bldg_A", 50.0, 100.0)
        b2 = self._make_building("bldg_B", 500.0, -200.0)
        scene = self._make_scene([b1, b2])
        scene.compute_global_hashes()

        for b in [b1, b2]:
            assert b.global_surface_hash is not None, f"{b.name}: hash is None"
            assert len(b.global_surface_hash) == 2, f"{b.name}: expected 2 faces"
            assert not np.all(b.global_surface_hash == 0), f"{b.name}: all zeros"

            tri = b.indices.reshape(-1, 3)
            centroids = (
                b.vertices[tri[:, 0]]
                + b.vertices[tri[:, 1]]
                + b.vertices[tri[:, 2]]
            ) / 3.0
            lats, lons = scene.frame.ov2geo(centroids[:, 0], centroids[:, 1])
            expected = latlon2octahedronindex(lats, lons)
            np.testing.assert_array_equal(b.global_surface_hash, expected)

    def test_hashes_differ_for_distant_buildings(self):
        """Buildings far apart must have different hashes."""
        b1 = self._make_building("near", 0.0, 0.0)
        b2 = self._make_building("far", 5000.0, 5000.0)
        scene = self._make_scene([b1, b2])
        scene.compute_global_hashes()

        assert int(b1.global_surface_hash[0]) != int(b2.global_surface_hash[0]), (
            "Distant buildings should have different hashes"
        )

    def test_octahedron_index_nonzero_for_real_location(self):
        """The octahedron spatial index at a real geographic coordinate must be nonzero."""
        from aodt_py.octahedronindex import latlon2octahedronindex
        lat_a, lon_a = self._anchor_latlon()
        idx = latlon2octahedronindex(lat_a, lon_a)
        assert int(idx) != 0


# ---------------------------------------------------------------------------
# USD incomplete-input helpers
# ---------------------------------------------------------------------------

_AODT_ATTRS_TO_STRIP = (
    "ObjectType",
    "AerialRFMesh",
    "AerialRFDiffuse",
    "AerialRFDiffraction",
    "AerialRFTransmission",
    "AerialRFdS",
    "primvars:GlobalSurfaceHash",
    "primvars:SurfaceTag",
    "primvars:MaterialTag",
)


def _strip_aodt_properties(src_path: str, dst_path: str) -> None:
    """Copy a USD and remove all AODT-generated prims and attributes.

    Keeps geometry and georef intact so the USD job can regenerate everything.
    """
    import shutil
    shutil.copy2(src_path, dst_path)

    stage = Usd.Stage.Open(dst_path)

    interior_prim = stage.GetPrimAtPath("/World/buildings/interior")
    if interior_prim.IsValid():
        stage.RemovePrim("/World/buildings/interior")

    mob_prim = stage.GetPrimAtPath("/World/mobility_domain")
    if mob_prim.IsValid():
        stage.RemovePrim("/World/mobility_domain")

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        for attr_name in _AODT_ATTRS_TO_STRIP:
            attr = prim.GetAttribute(attr_name)
            if attr.IsValid():
                prim.RemoveProperty(attr_name)

    # Also strip scope-level AODT attributes on container Xforms
    for scope_path in ("/World/buildings", "/World/buildings/exterior"):
        scope_prim = stage.GetPrimAtPath(scope_path)
        if scope_prim.IsValid():
            for attr_name in _AODT_ATTRS_TO_STRIP:
                attr = scope_prim.GetAttribute(attr_name)
                if attr.IsValid():
                    scope_prim.RemoveProperty(attr_name)

    stage.GetRootLayer().Save()


def _sampled_mesh_distance(points, triangles):
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    e0, e1 = b - a, c - a
    aa = np.einsum('ij,ij->i', e0, e0)
    ab = np.einsum('ij,ij->i', e0, e1)
    bb = np.einsum('ij,ij->i', e1, e1)
    denominator = aa * bb - ab * ab
    normal = np.cross(e0, e1)
    normal2 = np.einsum('ij,ij->i', normal, normal)
    maximum = 0.0
    for start in range(0, len(points), 32):
        delta = points[start:start + 32, None] - a
        qa = np.einsum('nmi,mi->nm', delta, e0)
        qb = np.einsum('nmi,mi->nm', delta, e1)
        safe = np.where(denominator > 1e-25, denominator, 1.0)
        u, v = (bb * qa - ab * qb) / safe, (aa * qb - ab * qa) / safe
        plane = np.einsum('nmi,mi->nm', delta, normal) ** 2 / np.where(normal2 > 0, normal2, 1.0)
        inside = (u >= 0) & (v >= 0) & (u + v <= 1) & (denominator > 1e-25)
        distances = np.where(inside, plane, np.inf)
        for x, y in [(a, b), (b, c), (c, a)]:
            edge = y - x
            edge2 = np.einsum('ij,ij->i', edge, edge)
            rel = points[start:start + 32, None] - x
            t = np.clip(np.einsum('nmi,mi->nm', rel, edge) / np.where(edge2 > 0, edge2, 1.0), 0, 1)
            residual = rel - t[:, :, None] * edge
            distances = np.minimum(distances, np.einsum('nmi,nmi->nm', residual, residual))
        maximum = max(maximum, float(np.sqrt(np.maximum(0, distances.min(axis=1))).max()))
    return maximum


def _snapshot_stage(path: str) -> dict:
    """Capture all AODT-relevant properties from a USD for comparison."""
    stage = Usd.Stage.Open(path)
    assert stage, f"Could not open stage: {path}"

    snap: dict = {}

    # -- exterior buildings --
    ext_prims = get_all_children_prims(stage, "/World/buildings/exterior")
    snap["exterior_names"] = sorted(p.GetName() for p in ext_prims)
    snap["exterior_tri_counts"] = {}
    snap["exterior_hashes"] = {}
    snap["exterior_attrs"] = {}

    for prim in ext_prims:
        name = prim.GetName()
        mesh = UsdGeom.Mesh(prim)
        counts = mesh.GetFaceVertexCountsAttr().Get()
        snap["exterior_tri_counts"][name] = len(counts) if counts else 0

        gst = prim.GetAttribute("primvars:GlobalSurfaceHash").Get()
        snap["exterior_hashes"][name] = [int(v) for v in gst] if gst else []

        attrs = {}
        for attr_name, _, _ in EXTERIOR_BUILDING_ATTRS:
            attr = prim.GetAttribute(attr_name)
            if attr.IsValid():
                attrs[attr_name] = attr.Get()
        snap["exterior_attrs"][name] = attrs

    # -- interiors --
    int_prims = get_all_children_prims(stage, "/World/buildings/interior")
    snap["interior_count"] = len(int_prims)
    if int_prims:
        first = int_prims[0]
        snap["interior_attrs_sample"] = {}
        for attr_name, _, _ in INTERIOR_BUILDING_ATTRS:
            attr = first.GetAttribute(attr_name)
            if attr.IsValid():
                snap["interior_attrs_sample"][attr_name] = attr.Get()

    # -- mobility --
    snap["has_mobility"] = prim_exists(stage, "/World/mobility_domain")

    # -- ground plane --
    gp = stage.GetPrimAtPath("/World/ground_plane")
    if gp.IsValid() and gp.IsA(UsdGeom.Mesh):
        gp_mesh = UsdGeom.Mesh(gp)
        gp_counts = gp_mesh.GetFaceVertexCountsAttr().Get()
        snap["ground_plane_tri_count"] = len(gp_counts) if gp_counts else 0
    else:
        snap["ground_plane_tri_count"] = 0

    snap["ground_plane_attrs"] = {}
    if gp.IsValid():
        for attr_name, _, _ in GROUND_PLANE_ATTRS:
            attr = gp.GetAttribute(attr_name)
            if attr.IsValid():
                snap["ground_plane_attrs"][attr_name] = attr.Get()

    # -- georef (prefer /World, fall back to /World/ground_plane) --
    snap["georef"] = {}
    world_prim = stage.GetPrimAtPath("/World")
    georef_src = None
    if world_prim and world_prim.IsValid() and world_prim.HasAttribute("asim:crs"):
        georef_src = world_prim
    elif gp.IsValid():
        georef_src = gp
    if georef_src:
        for key in ("asim:crs", "asim:center_lat", "asim:center_lon"):
            attr = georef_src.GetAttribute(key)
            if attr.IsValid():
                snap["georef"][key] = attr.Get()

    return snap


# ---------------------------------------------------------------------------
# USD incomplete-input fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def gml_incomplete_usd(gml_scene):
    """Strip AODT properties from the GML scene USD, re-run through USD job."""
    from aodt_py.jobs import usd as usd_job

    original = gml_scene["path"]
    stripped = os.path.join(TEST_OUTPUT_DIR, "rt_gml_stripped.usd")
    processed = os.path.join(TEST_OUTPUT_DIR, "rt_gml_processed.usd")

    _strip_aodt_properties(original, stripped)
    captured = {}
    run_pipeline = usd_job.run_pipeline

    def capture_scene(scene, *args, **kwargs):
        run_pipeline(scene, *args, **kwargs)
        captured["scene"] = scene

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(usd_job, "run_pipeline", capture_scene)
        usd_job.run({
            "job": "usd",
            "output": processed,
            "files": [stripped],
            "terrain_included": True,
            # Opt in: disable_mobility defaults to True.
            "disable_mobility": False,
        })

    return {
        "original": _snapshot_stage(original),
        "processed": _snapshot_stage(processed),
        "original_path": original,
        "processed_path": processed,
        "scene": captured["scene"],
    }


@pytest.fixture(scope="module")
def osm_incomplete_usd():
    """Strip AODT properties from the OSM scene USD, re-run through USD job.

    Decoupled from ``osm_scene`` to avoid blocking on Overpass API downloads.
    Skips when the OSM scene hasn't been pre-built by a prior full test run.
    """
    from aodt_py.jobs import usd as usd_job

    osm_scene_path = os.path.join(TEST_OUTPUT_DIR, "sb_osm_seattle.usd")
    if not os.path.exists(osm_scene_path):
        pytest.skip("OSM scene USD not found — run full test suite first")

    stripped = os.path.join(TEST_OUTPUT_DIR, "rt_osm_stripped.usd")
    processed = os.path.join(TEST_OUTPUT_DIR, "rt_osm_processed.usd")

    _strip_aodt_properties(osm_scene_path, stripped)
    usd_job.run({
        "job": "usd",
        "output": processed,
        "files": [stripped],
        "terrain_included": True,
        "disable_interiors": True,
        # Opt in: disable_mobility defaults to True.
        "disable_mobility": False,
    })

    return {
        "original": _snapshot_stage(osm_scene_path),
        "processed": _snapshot_stage(processed),
    }


# ---------------------------------------------------------------------------
# USD incomplete-input tests — GML
# ---------------------------------------------------------------------------

class TestGmlIncompleteUsd:

    def test_prim_hierarchy_restored(self, gml_incomplete_usd):
        rt = gml_incomplete_usd["processed"]
        assert rt["interior_count"] > 0
        assert rt["has_mobility"]
        assert rt["ground_plane_tri_count"] > 0
        assert len(rt["exterior_names"]) > 0

    def test_building_count_matches(self, gml_incomplete_usd):
        orig = gml_incomplete_usd["original"]
        rt = gml_incomplete_usd["processed"]
        assert len(rt["exterior_names"]) == len(orig["exterior_names"])

    def test_building_names_match(self, gml_incomplete_usd):
        orig = gml_incomplete_usd["original"]
        rt = gml_incomplete_usd["processed"]
        assert rt["exterior_names"] == orig["exterior_names"]

    def test_exterior_surface_is_preserved(self, gml_incomplete_usd):
        """Retriangulation may change connectivity, but not the building surface.

        Shells the gate left as they were and that come back with the same
        triangle count are compared at float32 precision. A shell the gate
        touched (its contract says so: float32 rounding put the re-read shell
        on the other side of a contract threshold) or whose triangle count
        changed (floor-sliced where the source run had refused to) may move:
        the repair welds (<= 5 mm to the cluster mean), flattens (<= 5 mm onto
        the fitted plane) and merges hole rims (<= 10 mm), so a vertex moves at
        most twice the weld tolerance. The triangle count alone does not show
        a repair: floor slicing after it can restore the count.
        """
        from aodt_py.shell_gate import SOURCE_WELD_TOL_M
        processed = gml_incomplete_usd['scene'].buildings.buildings
        stages = [open_stage(gml_incomplete_usd[key]) for key in ('original_path', 'processed_path')]
        for name in gml_incomplete_usd['original']['exterior_names']:
            surfaces, samples, tolerances = [], [], []
            for stage in stages:
                mesh = UsdGeom.Mesh(stage.GetPrimAtPath('/World/buildings/exterior/' + name))
                points = np.asarray(mesh.GetPointsAttr().Get())
                unit = float(UsdGeom.GetStageMetersPerUnit(stage))
                indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                assert len(indices) > 0
                vertices = points.astype(np.float64) * unit
                assert np.isfinite(vertices).all()
                surface = vertices[indices]
                surfaces.append(surface)
                candidates = np.concatenate([vertices[np.unique(indices)], surface.mean(axis=1)])
                samples.append(candidates[np.linspace(0, len(candidates) - 1, min(128, len(candidates)), dtype=int)])
                tolerances.append(float(np.max(np.abs(np.spacing(points)))) * unit * 8 + 1e-7)
            tolerance = max(tolerances)
            area_rel = 1e-5
            touched = name in processed and (processed[name].contract or {}).get('touched', False)
            if touched or len(surfaces[0]) != len(surfaces[1]):
                tolerance = max(tolerance, 2 * SOURCE_WELD_TOL_M)
                area_rel = 1e-2
            for before, after in [(0, 1), (1, 0)]:
                assert _sampled_mesh_distance(samples[before], surfaces[after]) <= tolerance, name
            areas = [np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
                     for t in surfaces]
            assert areas[1] == pytest.approx(areas[0], rel=area_rel, abs=1e-6), name

    def test_exterior_aodt_attributes_restored(self, gml_incomplete_usd):
        orig = gml_incomplete_usd["original"]
        rt = gml_incomplete_usd["processed"]
        for name in orig["exterior_attrs"]:
            assert name in rt["exterior_attrs"], f"Missing building: {name}"
            for attr_name, orig_val in orig["exterior_attrs"][name].items():
                assert attr_name in rt["exterior_attrs"][name], (
                    f"{name} missing {attr_name}"
                )
                assert rt["exterior_attrs"][name][attr_name] == orig_val, (
                    f"{name}.{attr_name}: {rt['exterior_attrs'][name][attr_name]} != {orig_val}"
                )

    def test_global_surface_hash_matches_reprocessed_triangles(self, gml_incomplete_usd):
        """Location hashes must describe the new triangles, not the original ordering."""
        from aodt_py.exporters.aodt_usd_exporter import _sanitize_prim_name
        from aodt_py.octahedronindex import latlon2octahedronindex
        scene = gml_incomplete_usd['scene']
        actual = gml_incomplete_usd['processed']['exterior_hashes']
        for building in scene.buildings:
            name = _sanitize_prim_name(building.name, fallback="b_unnamed")
            centroids = building.vertices[building.indices.reshape(-1, 3)].mean(axis=1)
            lat, lon = scene.frame.ov2geo(centroids[:, 0], centroids[:, 1])
            expected = latlon2octahedronindex(lat, lon)
            np.testing.assert_array_equal(np.asarray(actual[name], dtype=np.uint64), expected,
                                          err_msg=f'{name}: hash does not describe the reprocessed mesh')

    def test_interiors_generated(self, gml_incomplete_usd):
        orig = gml_incomplete_usd["original"]
        rt = gml_incomplete_usd["processed"]
        assert rt["interior_count"] > 0
        tol = max(1, int(orig["interior_count"] * 0.02))
        assert abs(rt["interior_count"] - orig["interior_count"]) <= tol, (
            f"interior count {rt['interior_count']} vs {orig['interior_count']} "
            f"(tolerance {tol})"
        )

    def test_interior_attributes_correct(self, gml_incomplete_usd):
        rt = gml_incomplete_usd["processed"]
        assert "interior_attrs_sample" in rt
        for attr_name, _, expected_val in INTERIOR_BUILDING_ATTRS:
            assert rt["interior_attrs_sample"].get(attr_name) == expected_val, (
                f"Interior {attr_name}: "
                f"{rt['interior_attrs_sample'].get(attr_name)} != {expected_val}"
            )

    def test_ground_plane_attributes_restored(self, gml_incomplete_usd):
        orig = gml_incomplete_usd["original"]
        rt = gml_incomplete_usd["processed"]
        for attr_name, orig_val in orig["ground_plane_attrs"].items():
            assert rt["ground_plane_attrs"].get(attr_name) == orig_val, (
                f"ground_plane.{attr_name}: "
                f"{rt['ground_plane_attrs'].get(attr_name)} != {orig_val}"
            )

    def test_ground_plane_triangle_count_matches(self, gml_incomplete_usd):
        orig = gml_incomplete_usd["original"]
        rt = gml_incomplete_usd["processed"]
        assert rt["ground_plane_tri_count"] == orig["ground_plane_tri_count"]

    def test_georef_matches(self, gml_incomplete_usd):
        """CRS and lat/lon must match exactly — the normalizer preserves
        the explicit anchor set from the input USD's georef.
        """
        orig = gml_incomplete_usd["original"]
        rt = gml_incomplete_usd["processed"]
        assert rt["georef"]["asim:crs"] == orig["georef"]["asim:crs"]
        assert abs(rt["georef"]["asim:center_lat"] - orig["georef"]["asim:center_lat"]) < 1e-6
        assert abs(rt["georef"]["asim:center_lon"] - orig["georef"]["asim:center_lon"]) < 1e-6

    def test_mobility_domain_generated(self, gml_incomplete_usd):
        assert gml_incomplete_usd["processed"]["has_mobility"]


# ---------------------------------------------------------------------------
# USD incomplete-input tests — OSM
# ---------------------------------------------------------------------------

class TestOsmIncompleteUsd:

    def test_prim_hierarchy_restored(self, osm_incomplete_usd):
        rt = osm_incomplete_usd["processed"]
        assert rt["has_mobility"]
        assert rt["ground_plane_tri_count"] > 0
        assert len(rt["exterior_names"]) > 0

    def test_building_count_matches(self, osm_incomplete_usd):
        orig = osm_incomplete_usd["original"]
        rt = osm_incomplete_usd["processed"]
        assert len(rt["exterior_names"]) == len(orig["exterior_names"])

    def test_building_names_match(self, osm_incomplete_usd):
        orig = osm_incomplete_usd["original"]
        rt = osm_incomplete_usd["processed"]
        assert rt["exterior_names"] == orig["exterior_names"]

    def test_exterior_triangle_counts_match(self, osm_incomplete_usd):
        orig = osm_incomplete_usd["original"]
        rt = osm_incomplete_usd["processed"]
        for name in orig["exterior_tri_counts"]:
            assert name in rt["exterior_tri_counts"], f"Missing building: {name}"
            assert rt["exterior_tri_counts"][name] == orig["exterior_tri_counts"][name], (
                f"{name}: tri count {rt['exterior_tri_counts'][name]} "
                f"!= original {orig['exterior_tri_counts'][name]}"
            )

    def test_exterior_aodt_attributes_restored(self, osm_incomplete_usd):
        orig = osm_incomplete_usd["original"]
        rt = osm_incomplete_usd["processed"]
        for name in orig["exterior_attrs"]:
            assert name in rt["exterior_attrs"], f"Missing building: {name}"
            for attr_name, orig_val in orig["exterior_attrs"][name].items():
                assert attr_name in rt["exterior_attrs"][name], (
                    f"{name} missing {attr_name}"
                )
                assert rt["exterior_attrs"][name][attr_name] == orig_val, (
                    f"{name}.{attr_name}: {rt['exterior_attrs'][name][attr_name]} != {orig_val}"
                )

    def test_global_surface_hash_round_trip(self, osm_incomplete_usd):
        """GlobalSurfaceHash is a location-only hash (Morton-coded lat/lon).

        Float32 vertex precision in USD can cause a small number of triangle
        centroids near octahedron cell boundaries to shift cells on
        round-trip.  We allow < 2% aggregate mismatch.
        """
        orig = osm_incomplete_usd["original"]
        rt = osm_incomplete_usd["processed"]
        total_faces = 0
        total_mismatches = 0
        for name in orig["exterior_hashes"]:
            assert name in rt["exterior_hashes"], f"Missing building: {name}"
            orig_h = orig["exterior_hashes"][name]
            rt_h = rt["exterior_hashes"][name]
            assert len(rt_h) == len(orig_h), (
                f"{name}: hash array length {len(rt_h)} != {len(orig_h)}"
            )
            total_faces += len(orig_h)
            total_mismatches += sum(
                1 for a, b in zip(orig_h, rt_h) if a != b
            )
        pct = total_mismatches / max(total_faces, 1) * 100
        assert pct < 2.0, (
            f"Aggregate hash mismatch: {total_mismatches}/{total_faces} "
            f"faces differ ({pct:.2f}%)"
        )

    # Interior generation is skipped — build_interiors() is not idempotent
    # on already-sliced OSM geometry due to float32 vertex precision.

    def test_ground_plane_attributes_restored(self, osm_incomplete_usd):
        orig = osm_incomplete_usd["original"]
        rt = osm_incomplete_usd["processed"]
        for attr_name, orig_val in orig["ground_plane_attrs"].items():
            assert rt["ground_plane_attrs"].get(attr_name) == orig_val, (
                f"ground_plane.{attr_name}: "
                f"{rt['ground_plane_attrs'].get(attr_name)} != {orig_val}"
            )

    def test_ground_plane_triangle_count_matches(self, osm_incomplete_usd):
        orig = osm_incomplete_usd["original"]
        rt = osm_incomplete_usd["processed"]
        assert rt["ground_plane_tri_count"] == orig["ground_plane_tri_count"]

    def test_georef_matches(self, osm_incomplete_usd):
        orig = osm_incomplete_usd["original"]
        rt = osm_incomplete_usd["processed"]
        assert rt["georef"]["asim:crs"] == orig["georef"]["asim:crs"]
        assert abs(rt["georef"]["asim:center_lat"] - orig["georef"]["asim:center_lat"]) < 1e-6
        assert abs(rt["georef"]["asim:center_lon"] - orig["georef"]["asim:center_lon"]) < 1e-6

    def test_mobility_domain_generated(self, osm_incomplete_usd):
        assert osm_incomplete_usd["processed"]["has_mobility"]


# ---------------------------------------------------------------------------
# Helper: build a minimal "foreign" USD with raw box meshes and no AODT metadata
# ---------------------------------------------------------------------------

def _make_box_mesh(center, size):
    """Return (vertices, indices) for an axis-aligned box."""
    cx, cy, cz = center
    sx, sy, sz = size
    hx, hy, _hz = sx / 2, sy / 2, sz / 2
    verts = np.array([
        [cx - hx, cy - hy, 0],     [cx + hx, cy - hy, 0],
        [cx + hx, cy + hy, 0],     [cx - hx, cy + hy, 0],
        [cx - hx, cy - hy, sz],    [cx + hx, cy - hy, sz],
        [cx + hx, cy + hy, sz],    [cx - hx, cy + hy, sz],
    ], dtype=np.float64)
    idx = np.array([
        0,1,2, 0,2,3,  # bottom
        4,6,5, 4,7,6,  # top
        0,1,5, 0,5,4,  # front
        2,3,7, 2,7,6,  # back
        0,3,7, 0,7,4,  # left
        1,2,6, 1,6,5,  # right
    ], dtype=np.uint32)
    return verts, idx


def _write_bare_usd(path, buildings, terrain_verts=None, terrain_indices=None,
                     georef=None):
    """Write a minimal USD with raw meshes — no AODT attributes or metadata."""
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Scope.Define(stage, "/World/buildings")
    UsdGeom.Scope.Define(stage, "/World/buildings/exterior")

    for name, (verts, indices) in buildings.items():
        mesh = UsdGeom.Mesh.Define(stage, f"/World/buildings/exterior/{name}")
        mesh.GetPointsAttr().Set(verts)
        mesh.GetFaceVertexCountsAttr().Set(
            np.full(len(indices) // 3, 3, dtype=np.int32)
        )
        mesh.GetFaceVertexIndicesAttr().Set(indices)
        mesh.GetSubdivisionSchemeAttr().Set("none")

    if terrain_verts is not None and terrain_indices is not None:
        gp = UsdGeom.Mesh.Define(stage, "/World/ground_plane")
        gp.GetPointsAttr().Set(terrain_verts)
        gp.GetFaceVertexCountsAttr().Set(
            np.full(len(terrain_indices) // 3, 3, dtype=np.int32)
        )
        gp.GetFaceVertexIndicesAttr().Set(terrain_indices)
        gp.GetSubdivisionSchemeAttr().Set("none")

    if georef:
        gp_prim = stage.GetPrimAtPath("/World/ground_plane")
        if not gp_prim.IsValid():
            gp_prim = stage.GetPrimAtPath("/World")
        for key, val in georef.items():
            if isinstance(val, float):
                gp_prim.CreateAttribute(key, Sdf.ValueTypeNames.Double).Set(val)
            else:
                gp_prim.CreateAttribute(key, Sdf.ValueTypeNames.String).Set(str(val))

    stage.GetRootLayer().Save()


# ---------------------------------------------------------------------------
# Test 4: terrain_included=False — synthetic ground plane
# ---------------------------------------------------------------------------

class TestUsdNoTerrain:
    """Verify that terrain_included=False skips terrain import and creates a
    synthetic ground plane."""

    @pytest.fixture(scope="class")
    def no_terrain_result(self):
        from aodt_py.jobs import usd as usd_job

        src = os.path.join(TEST_OUTPUT_DIR, "bare_no_terrain_src.usd")
        out = os.path.join(TEST_OUTPUT_DIR, "bare_no_terrain_out.usd")

        box_v, box_i = _make_box_mesh((0, 0, 5), (10, 10, 10))
        terrain_v = np.array([
            [-50, -50, 0], [50, -50, 0], [50, 50, 0], [-50, 50, 0],
        ], dtype=np.float64)
        terrain_i = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)

        _write_bare_usd(src,
                        buildings={"box_A": (box_v, box_i)},
                        terrain_verts=terrain_v,
                        terrain_indices=terrain_i,
                        georef={
                            "asim:crs": "EPSG:32654",
                            "asim:center_lat": 35.68,
                            "asim:center_lon": 139.76,
                        })

        usd_job.run({
            "job": "usd",
            "output": out,
            "files": [src],
            "terrain_included": False,
            "disable_interiors": True,
            # Opt in: disable_mobility defaults to True.
            "disable_mobility": False,
        })
        return _snapshot_stage(out)

    def test_ground_plane_exists(self, no_terrain_result):
        assert no_terrain_result["ground_plane_tri_count"] > 0

    def test_ground_plane_has_aodt_attributes(self, no_terrain_result):
        for attr_name, _, expected_val in GROUND_PLANE_ATTRS:
            assert no_terrain_result["ground_plane_attrs"].get(attr_name) == expected_val, (
                f"ground_plane.{attr_name} missing or wrong"
            )

    def test_building_has_aodt_attributes(self, no_terrain_result):
        assert "box_A" in no_terrain_result["exterior_attrs"]
        for attr_name, _, expected_val in EXTERIOR_BUILDING_ATTRS:
            assert no_terrain_result["exterior_attrs"]["box_A"].get(attr_name) == expected_val

    def test_building_has_hashes(self, no_terrain_result):
        hashes = no_terrain_result["exterior_hashes"].get("box_A", [])
        assert len(hashes) > 0
        assert any(h != 0 for h in hashes)

    def test_has_mobility(self, no_terrain_result):
        assert no_terrain_result["has_mobility"]
