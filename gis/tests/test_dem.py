# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
DEM (Digital Elevation Model) Tests

Tests for terrain/elevation functionality including:
- OSM imports with elevation
- GML imports with elevation  
- Multiple GML files with elevation
- Error handling when terrain is unavailable
"""

import os
import sys
import pathlib
import warnings
import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)
from aodt_py.jobs.gml import run as run_gml_job
from aodt_py.jobs.osm import run as run_osm_job

import pytest
from pxr import Usd, UsdGeom

_DATA_DIR = pathlib.Path(
    os.environ.get("AODT_GIS_DATA", str(SCRIPT_DIR.parent / "data"))
)
TEST_OUTPUT_DIR = os.environ.get("AODT_TEST_OUTPUT", str(_DATA_DIR / "test_output"))
os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)


# =============================================================================
# Pytest Fixtures - Job Execution
# =============================================================================

@pytest.fixture(scope="module")
def osm_elevation_job():
    """Run OSM job with elevation (small area in Seattle with varied terrain)."""
    output = os.path.join(TEST_OUTPUT_DIR, "osm_with_elevation.usd")
    config = {
        "job": "osm",
        "coords": [-122.36205, 47.61649, -122.35705, 47.62149],
        "output": output,
        "include_elevation": True,
    }
    
    print("\n[FIXTURE] Running OSM job with elevation...")
    try:
        run_osm_job(config)
        returncode = 0
    except Exception as e:
        err_str = str(e)
        print(f"[FIXTURE] OSM elevation job raised exception: {e}")
        if "Overpass" in err_str or "Gateway" in err_str or "Too Many" in err_str:
            pytest.skip(f"Overpass API unavailable: {e}")
        returncode = -1
    
    return {
        "path": output,
        "returncode": returncode,
        "config": config
    }


@pytest.fixture(scope="module")
def gml_elevation_job():
    """Run GML job with elevation (single file)."""
    output = os.path.join(TEST_OUTPUT_DIR, "gml_with_elevation.usd")
    config = {
        "job": "gml",
        "input_files": [str(SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml")],
        "output": output,
        "epsg_in": "6697",
        "epsg_out": "32654",
        "include_elevation": True,
    }
    
    print("\n[FIXTURE] Running GML job with elevation...")
    try:
        run_gml_job(config)
        returncode = 0
    except Exception as e:
        print(f"[FIXTURE] GML elevation job raised exception: {e}")
        returncode = -1
    
    return {
        "path": output,
        "returncode": returncode,
        "config": config
    }


@pytest.fixture(scope="module")
def gml_multiple_elevation_job():
    """Run GML job with multiple files and elevation."""
    output = os.path.join(TEST_OUTPUT_DIR, "gml_multiple_with_elevation.usd")
    config = {
        "job": "gml",
        "input_files": [
            str(SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml"),
            str(SCRIPT_DIR / "gml_src" / "53393589_bldg_6697_2_op.gml"),
        ],
        "output": output,
        "epsg_in": "6697",
        "epsg_out": "32654",
        "include_elevation": True,
    }
    
    print("\n[FIXTURE] Running multiple GML job with elevation...")
    try:
        run_gml_job(config)
        returncode = 0
    except Exception as e:
        print(f"[FIXTURE] Multiple GML elevation job raised exception: {e}")
        returncode = -1
    
    return {
        "path": output,
        "returncode": returncode,
        "config": config
    }


@pytest.fixture(scope="module")
def osm_ocean_job():
    """Run an OSM job with the DEM fetch forced to fail.

    Terrarium serves global bathymetry, so an ocean bbox is not "no terrain"
    — it returns seafloor relief. Patch the tile fetch so the unavailable-DEM
    case is deterministic (it used to depend on the host being offline).
    """
    from unittest import mock

    output = os.path.join(TEST_OUTPUT_DIR, "osm_ocean_no_terrain.usd")
    if os.path.exists(output):
        os.remove(output)
    config = {
        "job": "osm",
        "coords": [-160.0, 20.0, -159.99, 20.01],
        "output": output,
        "include_elevation": True,
    }

    print("\n[FIXTURE] Running OSM job with DEM fetch disabled...")
    captured = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        error = None
        try:
            with mock.patch(
                "aodt_py.importers.terrarium_geotiff_source.fetch_terrarium_tile",
                side_effect=OSError("simulated: elevation tile service unreachable"),
            ):
                run_osm_job(config)
            returncode = 0
        except SystemExit as e:
            print(f"[FIXTURE] OSM ocean job called exit(): {e}")
            returncode = -1
            error = str(e)
        except Exception as e:
            print(f"[FIXTURE] OSM ocean job raised exception: {e}")
            returncode = -1
            error = str(e)
        captured = list(caught)

    return {
        "path": output,
        "returncode": returncode,
        "config": config,
        "warnings": captured,
        "error": error,
    }


# =============================================================================
# Helper Functions
# =============================================================================

def get_ground_plane_z_variance(stage_path):
    """
    Calculate Z-axis variance of ground plane vertices.
    
    Returns:
        tuple: (z_std_dev, z_range, z_min, z_max)
        Returns None if ground plane doesn't exist or has no vertices
    """
    try:
        stage = Usd.Stage.Open(stage_path)
        ground_plane = stage.GetPrimAtPath('/World/ground_plane')
        
        if not ground_plane.IsValid():
            return None
            
        mesh = UsdGeom.Mesh(ground_plane)
        vertices_attr = mesh.GetPointsAttr()
        
        if not vertices_attr.IsValid():
            return None
            
        vertices = np.array(vertices_attr.Get())
        
        if vertices.size == 0:
            return None
            
        z_values = vertices[:, 2]
        z_std = float(np.std(z_values))
        z_range = float(z_values.max() - z_values.min())
        z_min = float(z_values.min())
        z_max = float(z_values.max())
        
        return (z_std, z_range, z_min, z_max)
    except Exception as e:
        print(f"Error getting Z variance for {stage_path}: {e}")
        return None


def check_prim_exists(prim: Usd.Prim) -> bool:
    """Check if a prim is valid."""
    return prim.IsValid()


# =============================================================================
# Test Classes
# =============================================================================

class TestOSMElevation:
    """Tests for OSM import with elevation."""
    
    def test_osm_elevation_job_succeeded(self, osm_elevation_job):
        """OSM job with elevation should complete successfully or produce valid output despite non-fatal errors."""
        # Note: OSM job may return code 1 due to urban mobility 504 errors, but terrain can still be valid
        # So we check: either success (0) OR output exists with valid terrain (checked by other tests)
        returncode = osm_elevation_job["returncode"]
        path = osm_elevation_job["path"]
        
        if returncode != 0:
            # If job failed, verify that we at least got valid output with terrain
            assert os.path.exists(path), \
                f"OSM elevation job failed (code {returncode}) and produced no output"
            # If output exists, check it has a ground plane (will be verified by subsequent tests)
            stage = Usd.Stage.Open(path)
            assert stage, f"OSM elevation job failed (code {returncode}) and output is invalid"
            ground_plane = stage.GetPrimAtPath("/World/ground_plane")
            assert ground_plane.IsValid(), \
                f"OSM elevation job failed (code {returncode}) and output has no ground plane"
            print(f"Warning: OSM job returned code {returncode} (likely server timeout), but produced valid output")
    
    def test_osm_elevation_output_exists(self, osm_elevation_job):
        """OSM elevation output file should exist."""
        path = osm_elevation_job["path"]
        assert os.path.exists(path), \
            f"Output file not found: {path}"
    
    def test_osm_elevation_ground_plane_exists(self, osm_elevation_job):
        """Ground plane should exist in OSM elevation output."""
        path = osm_elevation_job["path"]
        stage = Usd.Stage.Open(path)
        assert check_prim_exists(stage.GetPrimAtPath("/World/ground_plane")), \
            "Ground plane prim not found"
    
    def test_osm_elevation_has_variance(self, osm_elevation_job):
        """Ground plane should have elevation variance (not flat)."""
        path = osm_elevation_job["path"]
        result = get_ground_plane_z_variance(path)
        assert result is not None, "Could not get Z variance from ground plane"
        
        z_std, z_range, z_min, z_max = result
        print(f"OSM Elevation - Z std dev: {z_std:.2f}, range: {z_range:.2f}, min: {z_min:.2f}, max: {z_max:.2f}")
        
        # With real terrain, expect at least some variation
        # Even small areas typically have > 0.5m std dev
        assert z_std > 0.1, \
            f"Ground plane appears flat (Z std dev: {z_std:.2f}), expected elevation variance"
        assert z_range > 0.5, \
            f"Ground plane has minimal range (Z range: {z_range:.2f}m), expected elevation variance"


class TestGMLElevation:
    """Tests for GML import with elevation."""
    
    def test_gml_elevation_job_succeeded(self, gml_elevation_job):
        """GML job with elevation should complete successfully."""
        returncode = gml_elevation_job["returncode"]
        assert returncode == 0, f"GML elevation job failed with return code {returncode}"
    
    def test_gml_elevation_output_exists(self, gml_elevation_job):
        """GML elevation output file should exist."""
        path = gml_elevation_job["path"]
        assert os.path.exists(path), \
            f"Output file not found: {path}"
    
    def test_gml_elevation_ground_plane_exists(self, gml_elevation_job):
        """Ground plane should exist in GML elevation output."""
        path = gml_elevation_job["path"]
        stage = Usd.Stage.Open(path)
        assert check_prim_exists(stage.GetPrimAtPath("/World/ground_plane")), \
            "Ground plane prim not found"
    
    def test_gml_elevation_has_variance(self, gml_elevation_job):
        """Ground plane should have elevation variance (not flat)."""
        path = gml_elevation_job["path"]
        result = get_ground_plane_z_variance(path)
        assert result is not None, "Could not get Z variance from ground plane"
        
        z_std, z_range, z_min, z_max = result
        print(f"GML Elevation - Z std dev: {z_std:.2f}, range: {z_range:.2f}, min: {z_min:.2f}, max: {z_max:.2f}")
        
        assert z_std > 0.1, \
            f"Ground plane appears flat (Z std dev: {z_std:.2f}), expected elevation variance"
        assert z_range > 0.5, \
            f"Ground plane has minimal range (Z range: {z_range:.2f}m), expected elevation variance"


class TestMultipleGMLElevation:
    """Tests for multiple GML files with elevation."""
    
    def test_gml_multiple_elevation_job_succeeded(self, gml_multiple_elevation_job):
        """Multiple GML job with elevation should complete successfully."""
        returncode = gml_multiple_elevation_job["returncode"]
        assert returncode == 0, \
            f"Multiple GML elevation job failed with return code {returncode}"
    
    def test_gml_multiple_elevation_output_exists(self, gml_multiple_elevation_job):
        """Multiple GML elevation output file should exist."""
        path = gml_multiple_elevation_job["path"]
        assert os.path.exists(path), \
            f"Output file not found: {path}"
    
    def test_gml_multiple_elevation_ground_plane_exists(self, gml_multiple_elevation_job):
        """Ground plane should exist in multiple GML elevation output."""
        path = gml_multiple_elevation_job["path"]
        stage = Usd.Stage.Open(path)
        assert check_prim_exists(stage.GetPrimAtPath("/World/ground_plane")), \
            "Ground plane prim not found"
    
    def test_gml_multiple_elevation_has_variance(self, gml_multiple_elevation_job):
        """Ground plane should have elevation variance for multiple GML files."""
        path = gml_multiple_elevation_job["path"]
        result = get_ground_plane_z_variance(path)
        assert result is not None, "Could not get Z variance from ground plane"
        
        z_std, z_range, z_min, z_max = result
        print(f"Multiple GML Elevation - Z std dev: {z_std:.2f}, range: {z_range:.2f}, min: {z_min:.2f}, max: {z_max:.2f}")
        
        assert z_std > 0.1, \
            f"Ground plane appears flat (Z std dev: {z_std:.2f}), expected elevation variance"
        assert z_range > 0.5, \
            f"Ground plane has minimal range (Z range: {z_range:.2f}m), expected elevation variance"
    
    def test_gml_multiple_elevation_has_more_buildings(self, gml_elevation_job, gml_multiple_elevation_job):
        """Multiple GML files should result in more buildings than single file."""
        single_path = gml_elevation_job["path"]
        multiple_path = gml_multiple_elevation_job["path"]
        
        stage_single = Usd.Stage.Open(single_path)
        stage_multiple = Usd.Stage.Open(multiple_path)
        
        buildings_single = stage_single.GetPrimAtPath('/World/buildings/exterior')
        buildings_multiple = stage_multiple.GetPrimAtPath('/World/buildings/exterior')
        
        count_single = len(list(buildings_single.GetAllChildren()))
        count_multiple = len(list(buildings_multiple.GetAllChildren()))
        
        assert count_multiple > count_single, \
            f"Multiple GML should have more buildings ({count_multiple}) than single ({count_single})"


class TestNoTerrainAvailable:
    """``include_elevation=true`` must fail loudly when the DEM source is down.

    Never silently emit a flat scene that a simulation could treat as real
    terrain. An ocean bbox is not this case: Terrarium has bathymetry.
    """

    def test_job_fails_when_dem_source_unavailable(self, osm_ocean_job):
        assert osm_ocean_job["returncode"] != 0, (
            "Job succeeded although the DEM fetch was unavailable; explicit "
            "include_elevation=true must fail loudly instead of silently "
            "producing a scene without real terrain."
        )

    def test_failure_error_is_actionable(self, osm_ocean_job):
        error = osm_ocean_job["error"] or ""
        assert error, "Expected the job to raise with an error message"
        assert any(
            token in error.lower()
            for token in ("terrain", "elevation", "terrarium", "tile")
        ), f"Error message does not mention the terrain fetch: {error!r}"

    def test_no_partial_output_left_behind(self, osm_ocean_job):
        assert not os.path.exists(osm_ocean_job["path"]), (
            "Failed job left an output USD behind; a partial scene without "
            "real terrain must not be mistaken for a valid result."
        )


# =============================================================================
# Comparison Test
# =============================================================================

@pytest.fixture(scope="module")
def gml_flat_job(tmp_path_factory):
    """Flat GML (no elevation) for comparison against elevation job."""
    tmp = tmp_path_factory.mktemp("gml_flat")
    output = str(tmp / "gml_flat.usd")
    config = {
        "job": "gml",
        "input_files": [str(SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml")],
        "output": output,
        "epsg_in": "6697",
        "epsg_out": "32654",
        "include_elevation": False,
    }
    run_gml_job(config)
    return {"path": output, "config": config}


class TestElevationComparison:
    def test_elevation_adds_variance(self, gml_flat_job, gml_elevation_job):
        result_flat = get_ground_plane_z_variance(gml_flat_job["path"])
        result_elevation = get_ground_plane_z_variance(gml_elevation_job["path"])
        if result_flat is None or result_elevation is None:
            pytest.skip("Could not get Z variance from one or both outputs")
        z_std_flat, z_range_flat, _, _ = result_flat
        z_std_elevation, z_range_elevation, _, _ = result_elevation
        assert z_std_elevation > z_std_flat, (
            f"Elevation (std: {z_std_elevation:.2f}) should exceed flat (std: {z_std_flat:.2f})"
        )
        assert z_range_elevation > z_range_flat, (
            f"Elevation (range: {z_range_elevation:.2f}) should exceed flat (range: {z_range_flat:.2f})"
        )

