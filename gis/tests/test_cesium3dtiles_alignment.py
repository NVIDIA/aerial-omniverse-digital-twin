# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Cesium 3D Tiles layer alignment.

Verifies that ground_plane, exterior, and interior layers share the same
coordinate origin and that their bounding boxes overlap correctly — buildings
sit on the ground plane, interiors fall within exteriors, etc.
"""

import json
import os
import shutil
import sys
import pathlib

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(1, str(SCRIPT_DIR))

from aodt_py.cesium3dtiles.helpers import (
    _build_mago_cmd,
    _extract_georef,
    _layer_prims,
    _write_combined_tileset,
)
from aodt_py.cesium3dtiles.usd_to_gltf import export_mesh_to_gltf
from aodt_py.downloaders.overpass import OverpassDownloader
from aodt_py.scene_builder import SceneBuilder
from helpers import is_retryable_remote_error

GML_SINGLE = str(SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml")
# Same downtown Seattle box as test_scenebuilder_e2e.OSM_SEATTLE_BOUNDS.
OSM_SMALL_BOUNDS = (-122.3540, 47.62075, -122.3520, 47.62225)

TEST_OUTPUT_DIR = os.environ.get(
    "AODT_TEST_OUTPUT_ALIGNMENT",
    os.path.join(
        os.environ.get("AODT_TEST_OUTPUT", str(SCRIPT_DIR.parent / "data" / "test_scenebuilder")),
        "alignment",
    ),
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _export_layer_bounds(stage, tmp_dir, layers=("ground_plane", "exterior", "interior")):
    """Export each layer from *stage* to glTF and return {layer: (min, max)}."""
    bounds = {}
    for layer in layers:
        prims = _layer_prims(stage, layer)
        if not prims:
            continue
        gltf_path = tmp_dir / f"{layer}.gltf"
        ok = export_mesh_to_gltf(stage, gltf_path, only_prim=prims)
        if not ok:
            continue
        lo, hi = _read_gltf_position_bounds(gltf_path)
        if lo is not None:
            bounds[layer] = (lo, hi)
    return bounds


def _read_gltf_position_bounds(gltf_path: pathlib.Path):
    """Return (min_xyz, max_xyz) from the POSITION accessor in a glTF."""
    with open(gltf_path) as f:
        gltf = json.load(f)
    for acc in gltf.get("accessors", []):
        if acc.get("type") == "VEC3" and "min" in acc and "max" in acc:
            return acc["min"], acc["max"]
    return None, None


def _make_aodt_stage():
    """Build an in-memory USD with ground plane, exterior, and interior.

    Layout (centimetres, metersPerUnit = 0.01):
        /World/ground_plane   — flat quad at z=0, spanning ±60 in XY
        /World/buildings/exterior/building_A — box from z=0 to z=1000 (10 m)
        /World/buildings/interior/building_A_floor3 — quad at z=300 (3 m)

    Georef attributes on /World/ground_plane:
        asim:crs = EPSG:32654
        asim:center_lat = 35.68
        asim:center_lon = 139.77
    """
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    UsdGeom.Xform.Define(stage, "/World")

    # -- ground plane --
    gp = UsdGeom.Mesh.Define(stage, "/World/ground_plane")
    gp.GetPointsAttr().Set([
        Gf.Vec3f(-6000, -6000, 0), Gf.Vec3f(6000, -6000, 0),
        Gf.Vec3f(6000, 6000, 0), Gf.Vec3f(-6000, 6000, 0),
    ])
    gp.GetFaceVertexCountsAttr().Set([3, 3])
    gp.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
    gp_prim = stage.GetPrimAtPath("/World/ground_plane")
    gp_prim.CreateAttribute("asim:crs", Sdf.ValueTypeNames.String).Set("EPSG:32654")
    gp_prim.CreateAttribute("asim:center_lat", Sdf.ValueTypeNames.Double).Set(35.68)
    gp_prim.CreateAttribute("asim:center_lon", Sdf.ValueTypeNames.Double).Set(139.77)

    # -- exterior building --
    UsdGeom.Scope.Define(stage, "/World/buildings")
    UsdGeom.Scope.Define(stage, "/World/buildings/exterior")
    bld = UsdGeom.Mesh.Define(stage, "/World/buildings/exterior/building_A")
    box_pts = [
        Gf.Vec3f(-500, -500, 0), Gf.Vec3f(500, -500, 0),
        Gf.Vec3f(500, 500, 0), Gf.Vec3f(-500, 500, 0),
        Gf.Vec3f(-500, -500, 1000), Gf.Vec3f(500, -500, 1000),
        Gf.Vec3f(500, 500, 1000), Gf.Vec3f(-500, 500, 1000),
    ]
    box_idx = [
        0, 1, 2, 0, 2, 3,  # bottom
        4, 6, 5, 4, 7, 6,  # top
        0, 1, 5, 0, 5, 4,  # front
        2, 3, 7, 2, 7, 6,  # back
        0, 3, 7, 0, 7, 4,  # left
        1, 2, 6, 1, 6, 5,  # right
    ]
    bld.GetPointsAttr().Set(box_pts)
    bld.GetFaceVertexCountsAttr().Set([3] * 12)
    bld.GetFaceVertexIndicesAttr().Set(box_idx)

    # -- interior floor --
    UsdGeom.Scope.Define(stage, "/World/buildings/interior")
    floor = UsdGeom.Mesh.Define(stage, "/World/buildings/interior/building_A_floor3")
    floor.GetPointsAttr().Set([
        Gf.Vec3f(-500, -500, 300), Gf.Vec3f(500, -500, 300),
        Gf.Vec3f(500, 500, 300), Gf.Vec3f(-500, 500, 300),
    ])
    floor.GetFaceVertexCountsAttr().Set([3, 3])
    floor.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])

    return stage


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def aodt_stage():
    return _make_aodt_stage()


@pytest.fixture(scope="module")
def layer_bounds(aodt_stage, tmp_path_factory):
    """Export each layer to glTF and return {layer: (min, max)} in metres."""
    td = tmp_path_factory.mktemp("synthetic_align")
    bounds = _export_layer_bounds(aodt_stage, td)
    assert len(bounds) == 3, f"Expected 3 layers, got {list(bounds.keys())}"
    return bounds


@pytest.fixture(scope="module")
def gml_stage_and_bounds():
    """Build a real GML scene and export layer bounds."""
    td = pathlib.Path(TEST_OUTPUT_DIR) / "gml"
    td.mkdir(parents=True, exist_ok=True)
    usd_path = str(td / "gml_alignment.usd")

    scene = SceneBuilder()
    scene.set_crs(epsg_in=6697, epsg_out=32654)
    scene.import_buildings("gml", files=[GML_SINGLE])
    scene.validate()
    scene.normalize()
    scene.harmonize()
    scene.build_interiors()
    scene.generate_mobility()
    scene.compute_global_hashes()
    scene.export(usd_path, units="cm")

    stage = Usd.Stage.Open(usd_path)
    bounds = _export_layer_bounds(stage, td)
    return {"stage": stage, "bounds": bounds, "path": usd_path}


@pytest.fixture(scope="module")
def osm_stage_and_bounds():
    """Build a real OSM scene and export layer bounds.

    Skips if the Overpass API is unreachable.
    """
    td = pathlib.Path(TEST_OUTPUT_DIR) / "osm"
    td.mkdir(parents=True, exist_ok=True)
    usd_path = str(td / "osm_alignment.usd")

    scene = SceneBuilder()
    osm_path = td / "osm_alignment.osm"
    try:
        OverpassDownloader(cache=True).download(OSM_SMALL_BOUNDS, osm_path)
        scene.set_download_extent(*OSM_SMALL_BOUNDS)
        scene.osm_file = str(osm_path)
        scene.import_buildings("osm", bounds=OSM_SMALL_BOUNDS)
        scene.import_terrain(
            "terrarium",
            margin=100.0,
        )
        scene.set_vertical_datum("egm96")
    except Exception as exc:
        if is_retryable_remote_error(exc):
            pytest.skip(f"OSM Overpass/Terrarium unavailable: {exc}")
        raise

    scene.validate()
    scene.normalize()
    scene.harmonize(terraform=True)
    scene.build_interiors()
    scene.generate_mobility()
    scene.compute_global_hashes()
    scene.export(usd_path, units="cm")

    stage = Usd.Stage.Open(usd_path)
    bounds = _export_layer_bounds(stage, td)
    return {"stage": stage, "bounds": bounds, "path": usd_path}


# ---------------------------------------------------------------------------
# Test 2: Georef consistency
# ---------------------------------------------------------------------------

class TestGeorefConsistency:
    """Verify that all layers receive identical georef/CRS treatment."""

    def test_mago_cmd_deterministic_across_layers(self):
        """_build_mago_cmd produces the identical proj4 for every layer."""
        kwargs = dict(
            mago_jar="/opt/mago-3d-tiler.jar",
            crs="EPSG:32654",
            lat=35.68,
            lon=139.77,
        )
        cmds = []
        for layer in ("ground_plane", "exterior", "interior"):
            cmd = _build_mago_cmd(
                pathlib.Path(f"/tmp/{layer}"),
                pathlib.Path(f"/tmp/out/{layer}"),
                **kwargs,
            )
            cmds.append(cmd)

        p_indices = [c.index("-p") for c in cmds]
        proj4_strs = [cmds[i][p_indices[i] + 1] for i in range(3)]
        assert proj4_strs[0] == proj4_strs[1] == proj4_strs[2], (
            "proj4 strings differ across layers"
        )

    def test_mago_cmd_geoid_consistent(self):
        """Vertical datum flag is identical for every layer."""
        kwargs = dict(
            mago_jar="/opt/mago-3d-tiler.jar",
            crs="EPSG:32654",
            lat=35.68,
            lon=139.77,
            vertical_datum="egm96",
        )
        cmds = []
        for layer in ("ground_plane", "exterior", "interior"):
            cmd = _build_mago_cmd(
                pathlib.Path(f"/tmp/{layer}"),
                pathlib.Path(f"/tmp/out/{layer}"),
                **kwargs,
            )
            cmds.append(cmd)

        ge_vals = []
        for c in cmds:
            idx = c.index("-ge")
            ge_vals.append(c[idx + 1])
        assert ge_vals[0] == ge_vals[1] == ge_vals[2]

    def test_combined_tileset_references_all_layers(self, tmp_path):
        """_write_combined_tileset inlines every exported layer's root."""
        layers = ["ground_plane", "exterior", "interior"]
        child_ts = json.dumps({
            "asset": {"version": "1.0"},
            "root": {
                "boundingVolume": {"region": [0, 0, 0, 0, 0, 0]},
                "geometricError": 100,
                "content": {"uri": "tile.glb"},
            },
        })
        for name in layers:
            d = tmp_path / name
            d.mkdir()
            (d / "tileset.json").write_text(child_ts)

        _write_combined_tileset(tmp_path, layers)

        combined = json.loads((tmp_path / "tileset.json").read_text())
        children = combined["root"]["children"]
        uris = sorted(c["content"]["uri"] for c in children)
        assert uris == [
            "exterior/tile.glb",
            "ground_plane/tile.glb",
            "interior/tile.glb",
        ]

    def test_combined_tileset_skips_missing_layers(self, tmp_path):
        """Layers without a tileset.json on disk are omitted."""
        (tmp_path / "exterior").mkdir()
        child_ts = json.dumps({
            "asset": {"version": "1.0"},
            "root": {
                "boundingVolume": {"region": [0, 0, 0, 0, 0, 0]},
                "geometricError": 100,
                "content": {"uri": "tile.glb"},
            },
        })
        (tmp_path / "exterior" / "tileset.json").write_text(child_ts)

        _write_combined_tileset(tmp_path, ["ground_plane", "exterior", "interior"])

        combined = json.loads((tmp_path / "tileset.json").read_text())
        uris = [c["content"]["uri"] for c in combined["root"]["children"]]
        assert uris == ["exterior/tile.glb"]

    def test_combined_tileset_version_flag(self, tmp_path):
        (tmp_path / "exterior").mkdir()
        child_ts = json.dumps({
            "asset": {"version": "1.0"},
            "root": {
                "boundingVolume": {"region": [0, 0, 0, 0, 0, 0]},
                "geometricError": 100,
                "content": {"uri": "tile.glb"},
            },
        })
        (tmp_path / "exterior" / "tileset.json").write_text(child_ts)

        _write_combined_tileset(tmp_path, ["exterior"], version="1.1")
        combined = json.loads((tmp_path / "tileset.json").read_text())
        assert combined["asset"]["version"] == "1.1"

    def test_layer_prims_finds_correct_paths(self, aodt_stage):
        """_layer_prims resolves the right prim paths for each layer."""
        gp = _layer_prims(aodt_stage, "ground_plane")
        ext = _layer_prims(aodt_stage, "exterior")
        intr = _layer_prims(aodt_stage, "interior")
        assert gp == ["/World/ground_plane"]
        assert ext == ["/World/buildings/exterior"]
        assert intr == ["/World/buildings/interior"]

    def test_layer_prims_no_overlap(self, aodt_stage):
        """No prim path should appear in more than one layer."""
        all_prims = {}
        for layer in ("ground_plane", "exterior", "interior"):
            prims = _layer_prims(aodt_stage, layer)
            for p in prims:
                assert p not in all_prims, (
                    f"Prim {p} appears in both '{all_prims[p]}' and '{layer}'"
                )
                all_prims[p] = layer


# ---------------------------------------------------------------------------
# Test 3: Vertex alignment across layers
# ---------------------------------------------------------------------------

class TestVertexAlignment:
    """Verify geometric overlap between ground_plane, exterior, and interior
    glTF exports from the same USD stage."""

    def test_all_layers_exported(self, layer_bounds):
        assert "ground_plane" in layer_bounds
        assert "exterior" in layer_bounds
        assert "interior" in layer_bounds

    def test_ground_plane_xy_contains_buildings(self, layer_bounds):
        """Ground plane XY extent must encompass building XY footprint."""
        gp_lo, gp_hi = layer_bounds["ground_plane"]
        ext_lo, ext_hi = layer_bounds["exterior"]

        assert gp_lo[0] <= ext_lo[0], (
            f"Ground X min ({gp_lo[0]}) > exterior X min ({ext_lo[0]})"
        )
        assert gp_hi[0] >= ext_hi[0], (
            f"Ground X max ({gp_hi[0]}) < exterior X max ({ext_hi[0]})"
        )
        assert gp_lo[1] <= ext_lo[1], (
            f"Ground Y min ({gp_lo[1]}) > exterior Y min ({ext_lo[1]})"
        )
        assert gp_hi[1] >= ext_hi[1], (
            f"Ground Y max ({gp_hi[1]}) < exterior Y max ({ext_hi[1]})"
        )

    def test_building_base_touches_ground(self, layer_bounds):
        """Building Z minimum should be at or near the ground plane Z.

        The ground plane is flat at z=0 and the building base is also at z=0,
        so after metersPerUnit scaling they should match exactly.
        """
        gp_lo, gp_hi = layer_bounds["ground_plane"]
        ext_lo, ext_hi = layer_bounds["exterior"]

        ground_z = gp_hi[2]
        building_z_base = ext_lo[2]
        assert abs(building_z_base - ground_z) < 0.5, (
            f"Building base Z ({building_z_base}) is not near "
            f"ground plane Z ({ground_z})"
        )

    def test_interior_z_within_exterior(self, layer_bounds):
        """Interior Z range must fall within exterior Z range."""
        ext_lo, ext_hi = layer_bounds["exterior"]
        int_lo, int_hi = layer_bounds["interior"]

        assert int_lo[2] >= ext_lo[2] - 0.01, (
            f"Interior Z min ({int_lo[2]}) below exterior Z min ({ext_lo[2]})"
        )
        assert int_hi[2] <= ext_hi[2] + 0.01, (
            f"Interior Z max ({int_hi[2]}) above exterior Z max ({ext_hi[2]})"
        )

    def test_interior_xy_within_exterior(self, layer_bounds):
        """Interior XY footprint must fall within exterior XY footprint."""
        ext_lo, ext_hi = layer_bounds["exterior"]
        int_lo, int_hi = layer_bounds["interior"]

        assert int_lo[0] >= ext_lo[0] - 0.01
        assert int_hi[0] <= ext_hi[0] + 0.01
        assert int_lo[1] >= ext_lo[1] - 0.01
        assert int_hi[1] <= ext_hi[1] + 0.01

    def test_shared_coordinate_origin(self, layer_bounds):
        """All layers must use the same coordinate system origin.

        In our synthetic scene the origin is (0,0,0) in the stage.  After
        metersPerUnit scaling (0.01) the ground plane spans ±60 m, the
        building spans ±5 m, and the interior spans ±5 m in XY.  The
        midpoints should all be near the origin.
        """
        for layer, (lo, hi) in layer_bounds.items():
            mid_x = (lo[0] + hi[0]) / 2
            mid_y = (lo[1] + hi[1]) / 2
            assert abs(mid_x) < 1.0, f"{layer} X midpoint ({mid_x}) far from origin"
            assert abs(mid_y) < 1.0, f"{layer} Y midpoint ({mid_y}) far from origin"

    def test_convergence_rotation_preserves_alignment(self, aodt_stage, tmp_path):
        """Layer bounds computed through the glTF export must keep
        their relative positions unchanged."""
        bounds_rotated = {}
        for layer in ("ground_plane", "exterior", "interior"):
            prims = _layer_prims(aodt_stage, layer)
            gltf_path = tmp_path / f"{layer}_rot.gltf"
            ok = export_mesh_to_gltf(
                aodt_stage, gltf_path,
                only_prim=prims,
            )
            assert ok
            lo, hi = _read_gltf_position_bounds(gltf_path)
            bounds_rotated[layer] = (lo, hi)

        gp_lo, gp_hi = bounds_rotated["ground_plane"]
        ext_lo, ext_hi = bounds_rotated["exterior"]
        int_lo, int_hi = bounds_rotated["interior"]

        gp_mid_x = (gp_lo[0] + gp_hi[0]) / 2
        ext_mid_x = (ext_lo[0] + ext_hi[0]) / 2
        int_mid_x = (int_lo[0] + int_hi[0]) / 2

        assert abs(gp_mid_x - ext_mid_x) < 1.0
        assert abs(gp_mid_x - int_mid_x) < 1.0

        assert int_lo[2] >= ext_lo[2] - 0.01
        assert int_hi[2] <= ext_hi[2] + 0.01

    def test_meters_per_unit_applied_consistently(self, layer_bounds):
        """Verify that metersPerUnit (0.01) was applied — the ground plane
        should span ±60 m (from ±6000 cm), not ±6000."""
        gp_lo, gp_hi = layer_bounds["ground_plane"]
        x_extent = gp_hi[0] - gp_lo[0]
        assert 119.0 < x_extent < 121.0, (
            f"Ground plane X extent is {x_extent} m, expected ~120 m"
        )


# ---------------------------------------------------------------------------
# Test: GML real-scene alignment
# ---------------------------------------------------------------------------

class TestGmlAlignment:
    """Layer alignment checks using a real GML scene (Tokyo)."""

    def test_has_exterior_and_ground_plane(self, gml_stage_and_bounds):
        b = gml_stage_and_bounds["bounds"]
        assert "exterior" in b, "No exterior layer"
        assert "ground_plane" in b, "No ground_plane layer"

    def test_has_interiors(self, gml_stage_and_bounds):
        b = gml_stage_and_bounds["bounds"]
        assert "interior" in b, "No interior layer"

    def test_ground_plane_xy_contains_buildings(self, gml_stage_and_bounds):
        b = gml_stage_and_bounds["bounds"]
        gp_lo, gp_hi = b["ground_plane"]
        ext_lo, ext_hi = b["exterior"]
        assert gp_lo[0] <= ext_lo[0] + 1.0, "Ground X min exceeds exterior"
        assert gp_hi[0] >= ext_hi[0] - 1.0, "Ground X max below exterior"
        assert gp_lo[1] <= ext_lo[1] + 1.0, "Ground Y min exceeds exterior"
        assert gp_hi[1] >= ext_hi[1] - 1.0, "Ground Y max below exterior"

    def test_building_base_near_ground(self, gml_stage_and_bounds):
        """Building Z min should be within a few metres of ground plane Z."""
        b = gml_stage_and_bounds["bounds"]
        gp_lo, gp_hi = b["ground_plane"]
        ext_lo, _ = b["exterior"]
        ground_z_range = gp_hi[2] - gp_lo[2]
        gap = abs(ext_lo[2] - gp_lo[2])
        assert gap < max(ground_z_range, 10.0), (
            f"Building base Z ({ext_lo[2]:.1f}) too far from ground "
            f"Z range [{gp_lo[2]:.1f}, {gp_hi[2]:.1f}]"
        )

    def test_interior_z_within_exterior(self, gml_stage_and_bounds):
        b = gml_stage_and_bounds["bounds"]
        if "interior" not in b:
            pytest.skip("No interiors")
        ext_lo, ext_hi = b["exterior"]
        int_lo, int_hi = b["interior"]
        assert int_lo[2] >= ext_lo[2] - 1.0
        assert int_hi[2] <= ext_hi[2] + 1.0

    def test_interior_xy_within_exterior(self, gml_stage_and_bounds):
        b = gml_stage_and_bounds["bounds"]
        if "interior" not in b:
            pytest.skip("No interiors")
        ext_lo, ext_hi = b["exterior"]
        int_lo, int_hi = b["interior"]
        assert int_lo[0] >= ext_lo[0] - 1.0
        assert int_hi[0] <= ext_hi[0] + 1.0
        assert int_lo[1] >= ext_lo[1] - 1.0
        assert int_hi[1] <= ext_hi[1] + 1.0

    def test_georef_present(self, gml_stage_and_bounds):
        path = gml_stage_and_bounds["path"]
        crs, lat, lon, _, _cz = _extract_georef(pathlib.Path(path))
        assert crs is not None, "Missing CRS"
        assert lat is not None, "Missing lat"
        assert lon is not None, "Missing lon"

    def test_layer_midpoints_colocated(self, gml_stage_and_bounds):
        """All layer XY midpoints should be within ~50 m of each other."""
        b = gml_stage_and_bounds["bounds"]
        midpoints = {}
        for layer, (lo, hi) in b.items():
            midpoints[layer] = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
        names = list(midpoints.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                dx = abs(midpoints[names[i]][0] - midpoints[names[j]][0])
                dy = abs(midpoints[names[i]][1] - midpoints[names[j]][1])
                dist = (dx**2 + dy**2) ** 0.5
                assert dist < 50.0, (
                    f"{names[i]} and {names[j]} midpoints {dist:.1f} m apart"
                )


# ---------------------------------------------------------------------------
# Test: OSM real-scene alignment
# ---------------------------------------------------------------------------

class TestOsmAlignment:
    """Layer alignment checks using a real OSM scene (Seattle).

    Skipped automatically if the Overpass API is unreachable.
    """

    def test_has_exterior_and_ground_plane(self, osm_stage_and_bounds):
        b = osm_stage_and_bounds["bounds"]
        assert "exterior" in b, "No exterior layer"
        assert "ground_plane" in b, "No ground_plane layer"

    def test_ground_plane_xy_contains_buildings(self, osm_stage_and_bounds):
        b = osm_stage_and_bounds["bounds"]
        gp_lo, gp_hi = b["ground_plane"]
        ext_lo, ext_hi = b["exterior"]
        assert gp_lo[0] <= ext_lo[0] + 1.0
        assert gp_hi[0] >= ext_hi[0] - 1.0
        assert gp_lo[1] <= ext_lo[1] + 1.0
        assert gp_hi[1] >= ext_hi[1] - 1.0

    def test_building_base_near_ground(self, osm_stage_and_bounds):
        b = osm_stage_and_bounds["bounds"]
        gp_lo, gp_hi = b["ground_plane"]
        ext_lo, _ = b["exterior"]
        ground_z_range = gp_hi[2] - gp_lo[2]
        gap = abs(ext_lo[2] - gp_lo[2])
        assert gap < max(ground_z_range, 10.0), (
            f"Building base Z ({ext_lo[2]:.1f}) too far from ground "
            f"Z range [{gp_lo[2]:.1f}, {gp_hi[2]:.1f}]"
        )

    def test_interior_z_within_exterior(self, osm_stage_and_bounds):
        b = osm_stage_and_bounds["bounds"]
        if "interior" not in b:
            pytest.skip("No interiors")
        ext_lo, ext_hi = b["exterior"]
        int_lo, int_hi = b["interior"]
        assert int_lo[2] >= ext_lo[2] - 1.0
        assert int_hi[2] <= ext_hi[2] + 1.0

    def test_georef_present(self, osm_stage_and_bounds):
        path = osm_stage_and_bounds["path"]
        crs, lat, lon, _, _cz = _extract_georef(pathlib.Path(path))
        assert crs is not None
        assert lat is not None
        assert lon is not None

    def test_layer_midpoints_colocated(self, osm_stage_and_bounds):
        b = osm_stage_and_bounds["bounds"]
        midpoints = {}
        for layer, (lo, hi) in b.items():
            midpoints[layer] = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
        names = list(midpoints.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                dx = abs(midpoints[names[i]][0] - midpoints[names[j]][0])
                dy = abs(midpoints[names[i]][1] - midpoints[names[j]][1])
                dist = (dx**2 + dy**2) ** 0.5
                assert dist < 50.0, (
                    f"{names[i]} and {names[j]} midpoints {dist:.1f} m apart"
                )
