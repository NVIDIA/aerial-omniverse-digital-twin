# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for mixed-source scenes (GML buildings + Terrarium terrain).

Exercises cross-source paths where buildings and terrain come from
different coordinate systems and must be reprojected into a common frame.
Two paths covered: ``import_terrain("terrarium", margin=...)`` (auto-derives
download bounds from the imported buildings) and the explicit-GeoTIFF path
that fetches Terrarium tiles directly and feeds them to the GeoTIFF importer.
"""

import os
import shutil
import sys
import pathlib
import tempfile

import numpy as np
import pytest
from pxr import Usd, UsdGeom

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

from aodt_py.scene_builder import SceneBuilder
from aodt_py.importers.terrarium_geotiff_source import fetch_terrarium_mosaic
from aodt_py.utils import expand_bounds_m

GML_SINGLE = str(SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml")

TEST_OUTPUT_DIR = os.environ.get(
    "AODT_TEST_OUTPUT_MIXED",
    os.path.join(
        os.environ.get("AODT_TEST_OUTPUT", str(SCRIPT_DIR.parent / "data" / "test_scenebuilder")),
        "mixed_sources",
    ),
)


@pytest.fixture(scope="session", autouse=True)
def _clean_test_output():
    if os.path.isdir(TEST_OUTPUT_DIR):
        shutil.rmtree(TEST_OUTPUT_DIR)
    os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)
    yield
    if os.path.isdir(TEST_OUTPUT_DIR):
        shutil.rmtree(TEST_OUTPUT_DIR, ignore_errors=True)


@pytest.fixture(scope="module")
def gml_osm_scene():
    """GML buildings (Tokyo) + Terrarium DEM with auto-margin bounds.

    Skips if the Terrarium tile download fails.
    """
    td = pathlib.Path(TEST_OUTPUT_DIR)
    td.mkdir(parents=True, exist_ok=True)
    usd_path = str(td / "gml_terrarium_terrain_margin.usd")

    scene = SceneBuilder()
    scene.set_crs(epsg_in=6697, epsg_out=32654)
    scene.import_buildings("gml", files=[GML_SINGLE])

    try:
        scene.import_terrain(
            "terrarium",
            margin=100.0,
        )
        scene.set_vertical_datum("egm96")
    except Exception as exc:
        pytest.skip(f"Terrarium terrain download failed: {exc}")

    if scene.terrain is None or scene.terrain.is_empty:
        pytest.skip("Terrarium terrain download returned no data")

    scene.validate()
    scene.normalize()
    scene.harmonize(terraform=True)
    scene.build_interiors()
    scene.generate_mobility()
    scene.compute_global_hashes()
    scene.export(usd_path, units="cm")

    return {"path": usd_path, "scene": scene}


@pytest.fixture(scope="module")
def gml_terrarium_scene():
    """GML buildings (Tokyo) + terrarium terrain.

    Skips if the AWS terrarium tile download fails.
    """
    td = pathlib.Path(TEST_OUTPUT_DIR)
    td.mkdir(parents=True, exist_ok=True)
    usd_path = str(td / "gml_terrarium_terrain.usd")

    scene = SceneBuilder()
    scene.set_crs(epsg_in=6697, epsg_out=32654)
    scene.import_buildings("gml", files=[GML_SINGLE])

    geo_bounds = scene.building_bounds_geographic()
    terrain_bounds = expand_bounds_m(geo_bounds, 100.0)

    try:
        with tempfile.TemporaryDirectory(prefix="test_terrarium_") as tmp:
            mosaic_path = str(
                fetch_terrarium_mosaic(terrain_bounds, 12, pathlib.Path(tmp) / "mosaic.tif")
            )
            scene.import_terrain(
                "geotiff",
                files=[mosaic_path],
            )
    except Exception as exc:
        pytest.skip(f"Terrarium terrain download failed: {exc}")

    if scene.terrain is None or scene.terrain.is_empty:
        pytest.skip("Terrarium terrain produced no data")

    scene.validate()
    scene.normalize()
    scene.harmonize(terraform=True)
    scene.build_interiors()
    scene.generate_mobility()
    scene.compute_global_hashes()
    scene.export(usd_path, units="cm")

    return {"path": usd_path, "scene": scene}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mesh_points(stage, prim_path: str) -> np.ndarray | None:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid() or not prim.IsA(UsdGeom.Mesh):
        return None
    pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
    if not pts:
        return None
    return np.array(pts, dtype=np.float64)


def _all_mesh_points_under(stage, root_path: str) -> np.ndarray | None:
    """Concatenate all mesh points under *root_path*."""
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        return None
    all_pts = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if pts:
            all_pts.append(np.array(pts, dtype=np.float64))
    if not all_pts:
        return None
    return np.concatenate(all_pts, axis=0)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGmlOsmTerrainAlignment:
    """GML buildings + Terrarium terrain (auto-margin) must produce aligned output."""

    def test_ground_plane_has_geometry(self, gml_osm_scene):
        """The ground_plane prim must contain actual mesh data."""
        stage = Usd.Stage.Open(gml_osm_scene["path"])
        pts = _mesh_points(stage, "/World/ground_plane")
        assert pts is not None, "ground_plane prim has no mesh points"
        assert pts.shape[0] > 3, (
            f"ground_plane has only {pts.shape[0]} vertices — expected a real mesh"
        )

    def test_exterior_has_geometry(self, gml_osm_scene):
        stage = Usd.Stage.Open(gml_osm_scene["path"])
        pts = _all_mesh_points_under(stage, "/World/buildings/exterior")
        assert pts is not None and pts.shape[0] > 0, "No exterior building geometry"

    def test_ground_plane_xy_contains_buildings(self, gml_osm_scene):
        """Ground plane XY extent must encompass building XY footprint."""
        stage = Usd.Stage.Open(gml_osm_scene["path"])
        gp_pts = _mesh_points(stage, "/World/ground_plane")
        ext_pts = _all_mesh_points_under(stage, "/World/buildings/exterior")
        assert gp_pts is not None, "No ground plane geometry"
        assert ext_pts is not None, "No exterior geometry"

        gp_lo, gp_hi = gp_pts.min(axis=0), gp_pts.max(axis=0)
        ext_lo, ext_hi = ext_pts.min(axis=0), ext_pts.max(axis=0)

        tol = 1.0  # 1 cm in cm-unit USD
        assert gp_lo[0] <= ext_lo[0] + tol, (
            f"Ground X min ({gp_lo[0]:.1f}) > exterior X min ({ext_lo[0]:.1f})"
        )
        assert gp_hi[0] >= ext_hi[0] - tol, (
            f"Ground X max ({gp_hi[0]:.1f}) < exterior X max ({ext_hi[0]:.1f})"
        )
        assert gp_lo[1] <= ext_lo[1] + tol, (
            f"Ground Y min ({gp_lo[1]:.1f}) > exterior Y min ({ext_lo[1]:.1f})"
        )
        assert gp_hi[1] >= ext_hi[1] - tol, (
            f"Ground Y max ({gp_hi[1]:.1f}) < exterior Y max ({ext_hi[1]:.1f})"
        )

    def test_building_base_near_ground_z(self, gml_osm_scene):
        """Building Z minimum should be within a reasonable range of ground Z."""
        stage = Usd.Stage.Open(gml_osm_scene["path"])
        gp_pts = _mesh_points(stage, "/World/ground_plane")
        ext_pts = _all_mesh_points_under(stage, "/World/buildings/exterior")
        assert gp_pts is not None and ext_pts is not None

        ground_z_range = gp_pts[:, 2].max() - gp_pts[:, 2].min()
        gap = abs(ext_pts[:, 2].min() - gp_pts[:, 2].min())
        assert gap < max(ground_z_range, 1000.0), (
            f"Building base Z ({ext_pts[:, 2].min():.1f}) too far from ground "
            f"Z range [{gp_pts[:, 2].min():.1f}, {gp_pts[:, 2].max():.1f}]"
        )

    def test_layer_midpoints_colocated(self, gml_osm_scene):
        """Ground plane and building XY midpoints should be within 50 m."""
        stage = Usd.Stage.Open(gml_osm_scene["path"])
        gp_pts = _mesh_points(stage, "/World/ground_plane")
        ext_pts = _all_mesh_points_under(stage, "/World/buildings/exterior")
        assert gp_pts is not None and ext_pts is not None

        mpu = 0.01  # metersPerUnit for cm-unit USD

        gp_mid = (gp_pts.min(axis=0)[:2] + gp_pts.max(axis=0)[:2]) / 2 * mpu
        ext_mid = (ext_pts.min(axis=0)[:2] + ext_pts.max(axis=0)[:2]) / 2 * mpu

        dist = np.linalg.norm(gp_mid - ext_mid)
        assert dist < 50.0, (
            f"Ground plane and buildings midpoints are {dist:.1f} m apart"
        )

    def test_ground_plane_not_displaced(self, gml_osm_scene):
        """Ground plane vertices should be near the scene origin (within
        a few km), not displaced by millions of metres."""
        stage = Usd.Stage.Open(gml_osm_scene["path"])
        gp_pts = _mesh_points(stage, "/World/ground_plane")
        assert gp_pts is not None

        mpu = 0.01
        max_coord = np.abs(gp_pts[:, :2]).max() * mpu
        assert max_coord < 5000.0, (
            f"Ground plane max XY coord is {max_coord:.0f} m from origin — "
            f"likely a CRS misalignment"
        )

    def test_terrain_reprojection_logged(self, gml_osm_scene):
        """The terrain's source_crs should differ from the building import CRS,
        confirming separate reprojection was used."""
        scene = gml_osm_scene["scene"]
        assert scene.buildings is not None and scene.buildings.source_crs
        if scene.terrain is not None and getattr(scene.terrain, "source_crs", None):
            assert scene.terrain.source_crs != scene.buildings.source_crs, (
                "Terrain source_crs should differ from building source_crs "
                "in the cross-source scenario"
            )

    def test_georef_metadata_present(self, gml_osm_scene):
        """Output USD should have georef metadata."""
        stage = Usd.Stage.Open(gml_osm_scene["path"])
        root = stage.GetRootLayer()
        custom = root.customLayerData

        assert "asim:crs" in custom or any(
            "crs" in k.lower() for k in custom
        ), f"No CRS in customLayerData: {list(custom.keys())}"

    def test_terrain_source_crs_set(self, gml_osm_scene):
        """After Terrarium import, terrain should carry its own source_crs
        (set by GeoTiffTerrainImporter, typically the target CRS after
        in-importer reprojection)."""
        scene = gml_osm_scene["scene"]
        if scene.terrain is None or scene.terrain.is_empty:
            pytest.skip("No terrain")
        assert hasattr(scene.terrain, "source_crs"), "TerrainMesh missing source_crs"


# ---------------------------------------------------------------------------
# GML buildings + Terrarium terrain
# ---------------------------------------------------------------------------

class TestGmlTerrariumTerrainAlignment:
    """Verify that GML buildings + terrarium DEM terrain produce aligned output."""

    def test_ground_plane_has_geometry(self, gml_terrarium_scene):
        stage = Usd.Stage.Open(gml_terrarium_scene["path"])
        pts = _mesh_points(stage, "/World/ground_plane")
        assert pts is not None, "ground_plane prim has no mesh points"
        assert pts.shape[0] > 3, (
            f"ground_plane has only {pts.shape[0]} vertices — expected a real mesh"
        )

    def test_exterior_has_geometry(self, gml_terrarium_scene):
        stage = Usd.Stage.Open(gml_terrarium_scene["path"])
        pts = _all_mesh_points_under(stage, "/World/buildings/exterior")
        assert pts is not None and pts.shape[0] > 0, "No exterior building geometry"

    def test_ground_plane_xy_contains_buildings(self, gml_terrarium_scene):
        """Ground plane XY extent must encompass building XY footprint."""
        stage = Usd.Stage.Open(gml_terrarium_scene["path"])
        gp_pts = _mesh_points(stage, "/World/ground_plane")
        ext_pts = _all_mesh_points_under(stage, "/World/buildings/exterior")
        assert gp_pts is not None, "No ground plane geometry"
        assert ext_pts is not None, "No exterior geometry"

        gp_lo, gp_hi = gp_pts.min(axis=0), gp_pts.max(axis=0)
        ext_lo, ext_hi = ext_pts.min(axis=0), ext_pts.max(axis=0)

        tol = 1.0
        assert gp_lo[0] <= ext_lo[0] + tol, (
            f"Ground X min ({gp_lo[0]:.1f}) > exterior X min ({ext_lo[0]:.1f})"
        )
        assert gp_hi[0] >= ext_hi[0] - tol, (
            f"Ground X max ({gp_hi[0]:.1f}) < exterior X max ({ext_hi[0]:.1f})"
        )
        assert gp_lo[1] <= ext_lo[1] + tol, (
            f"Ground Y min ({gp_lo[1]:.1f}) > exterior Y min ({ext_lo[1]:.1f})"
        )
        assert gp_hi[1] >= ext_hi[1] - tol, (
            f"Ground Y max ({gp_hi[1]:.1f}) < exterior Y max ({ext_hi[1]:.1f})"
        )

    def test_building_base_near_ground_z(self, gml_terrarium_scene):
        stage = Usd.Stage.Open(gml_terrarium_scene["path"])
        gp_pts = _mesh_points(stage, "/World/ground_plane")
        ext_pts = _all_mesh_points_under(stage, "/World/buildings/exterior")
        assert gp_pts is not None and ext_pts is not None

        ground_z_range = gp_pts[:, 2].max() - gp_pts[:, 2].min()
        gap = abs(ext_pts[:, 2].min() - gp_pts[:, 2].min())
        assert gap < max(ground_z_range, 1000.0), (
            f"Building base Z ({ext_pts[:, 2].min():.1f}) too far from ground "
            f"Z range [{gp_pts[:, 2].min():.1f}, {gp_pts[:, 2].max():.1f}]"
        )

    def test_layer_midpoints_colocated(self, gml_terrarium_scene):
        stage = Usd.Stage.Open(gml_terrarium_scene["path"])
        gp_pts = _mesh_points(stage, "/World/ground_plane")
        ext_pts = _all_mesh_points_under(stage, "/World/buildings/exterior")
        assert gp_pts is not None and ext_pts is not None

        mpu = 0.01
        gp_mid = (gp_pts.min(axis=0)[:2] + gp_pts.max(axis=0)[:2]) / 2 * mpu
        ext_mid = (ext_pts.min(axis=0)[:2] + ext_pts.max(axis=0)[:2]) / 2 * mpu

        dist = np.linalg.norm(gp_mid - ext_mid)
        assert dist < 50.0, (
            f"Ground plane and buildings midpoints are {dist:.1f} m apart"
        )

    def test_ground_plane_not_displaced(self, gml_terrarium_scene):
        stage = Usd.Stage.Open(gml_terrarium_scene["path"])
        gp_pts = _mesh_points(stage, "/World/ground_plane")
        assert gp_pts is not None

        mpu = 0.01
        max_coord = np.abs(gp_pts[:, :2]).max() * mpu
        assert max_coord < 5000.0, (
            f"Ground plane max XY coord is {max_coord:.0f} m from origin — "
            f"likely a CRS misalignment"
        )

    def test_georef_metadata_present(self, gml_terrarium_scene):
        stage = Usd.Stage.Open(gml_terrarium_scene["path"])
        root = stage.GetRootLayer()
        custom = root.customLayerData
        assert "asim:crs" in custom or any(
            "crs" in k.lower() for k in custom
        ), f"No CRS in customLayerData: {list(custom.keys())}"
