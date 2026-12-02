# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for compound-CRS and named-geoid vertical-datum conversion.

  Unit tests cover ``crs.vertical_crs_of`` and ``crs.named_vertical_crs``
  (no PROJ grids, no I/O).

  Integration tests drive ``_convert_to_ellipsoidal`` on a synthetic
  scene whose horizontal CRS is JGD2011 / Japan Plane Rectangular CS IX
  (EPSG:6677) and whose layers carry compound CRS EPSG:6697 (JGD2011 +
  JGD2011 height). At central Tokyo the geoid undulation is ~+36 m,
  which requires the ``jp_gsi_gsigeo2011.tif`` PROJ grid. Skipped if
  that grid is missing.
"""

from __future__ import annotations

import os

import numpy as np
import pyproj
import pytest

from aodt_py.crs import named_vertical_crs, vertical_crs_of
from aodt_py.normalizer import _convert_to_ellipsoidal
from aodt_py.scene_builder import SceneBuilder
from aodt_py.scene_data import BuildingMesh, LayerFrame, SceneFrame


# =============================================================================
# Unit tests for vertical_crs_of
# =============================================================================


class TestVerticalCrsOf:
    """Resolution of vertical sub-CRS from a compound CRS string."""

    def test_jgd2011_compound_returns_jgd2011_height(self) -> None:
        # EPSG:6697 = JGD2011 (geographic 2D) + JGD2011 height (orthometric).
        # The fix this guards is: substring "JGD2011" used to wrongly map to
        # "ellipsoid"; PROJ's compound CRS resolves it to vertical EPSG:6695.
        assert vertical_crs_of("EPSG:6697") == "EPSG:6695"

    def test_navd88_compound_returns_navd88_height(self) -> None:
        # EPSG:6349 = NAD83(2011) + NAVD88 height (US default for modern
        # surveying). Vertical sub-CRS is EPSG:5703 (NAVD88 height).
        assert vertical_crs_of("EPSG:6349") == "EPSG:5703"

    def test_horizontal_only_returns_none(self) -> None:
        assert vertical_crs_of("EPSG:4326") is None

    def test_projected_returns_none(self) -> None:
        # EPSG:32633 = WGS 84 / UTM zone 33N — projected, no vertical part.
        assert vertical_crs_of("EPSG:32633") is None

    def test_jgd2011_japan_plane_rectangular_returns_none(self) -> None:
        # EPSG:6677 = JGD2011 / Japan Plane Rectangular CS IX. Projected,
        # not compound.
        assert vertical_crs_of("EPSG:6677") is None

    @pytest.mark.parametrize("bad", [None, "", "not a CRS", "EPSG:99999999"])
    def test_invalid_inputs_return_none(self, bad: str | None) -> None:
        assert vertical_crs_of(bad) is None


# =============================================================================
# Named geoid aliases (set_vertical_datum egm96 / egm2008)
# =============================================================================


class TestNamedVerticalCrs:
    """Named vertical-datum resolution."""

    def test_egm96_maps_to_5773(self) -> None:
        assert named_vertical_crs("egm96") == "EPSG:5773"

    def test_egm2008_maps_to_3855(self) -> None:
        assert named_vertical_crs("egm2008") == "EPSG:3855"

    def test_ellipsoid_passthrough(self) -> None:
        assert named_vertical_crs("ellipsoid") == "ellipsoid"

    def test_epsg_vertical_passthrough(self) -> None:
        assert named_vertical_crs("EPSG:5773") == "EPSG:5773"

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(ValueError):
            named_vertical_crs("not-a-datum")


# =============================================================================
# Layer 3 — JGD2011 round-trip integration test
# =============================================================================


def _jgd2011_geoid_grid_available() -> bool:
    """Check that PROJ can load the JGD2011 geoid grid.

    Tries every place PROJ searches (system data dir + user data dir),
    so the test runs whether grids were baked in by the container recipe
    or downloaded by the user manually.
    """
    candidate_dirs = [
        pyproj.datadir.get_data_dir(),
        pyproj.datadir.get_user_data_dir(),
    ]
    for d in candidate_dirs:
        if d and os.path.exists(os.path.join(d, "jp_gsi_gsigeo2011.tif")):
            return True
    return False


jgd2011_grid_required = pytest.mark.skipif(
    not _jgd2011_geoid_grid_available(),
    reason="jp_gsi_gsigeo2011.tif not installed; run "
           "container/install_proj_grids.py to fetch it.",
)


def _tokyo_scene() -> tuple[SceneBuilder, BuildingMesh]:
    """Synthetic Tokyo scene: EPSG:6677 horizontal, local frame."""
    lon, lat = 139.767, 35.681
    to_proj = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:6677", always_xy=True)
    anchor_x, anchor_y = to_proj.transform(lon, lat)

    scene = SceneBuilder()
    scene.frame = SceneFrame(
        scene_crs="EPSG:6677",
        anchor_lat=lat,
        anchor_lon=lon,
        anchor_x=anchor_x,
        anchor_y=anchor_y,
        vertical_datum=None,
    )

    bldg = BuildingMesh(
        name="probe",
        vertices=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        indices=np.array([], dtype=np.uint32),
    )
    from aodt_py.scene_data import BuildingCollection
    scene.buildings = BuildingCollection(vertical_crs="EPSG:6695")
    scene.buildings.add(bldg)
    return scene, bldg


@jgd2011_grid_required
def test_convert_to_ellipsoidal_applies_jgd2011_geoid_at_tokyo() -> None:
    # Central Tokyo. JGD2011 geoid N at this lat/lon is ~+36.66 m (verified
    # against pyproj directly during the JGD2011 fix).
    expected_n = 36.66
    tolerance_m = 2.0  # geoid varies slowly; 2 m is generous

    scene, bldg = _tokyo_scene()

    _convert_to_ellipsoidal(scene)

    z_ellip = float(bldg.vertices[0, 2])
    assert abs(z_ellip - expected_n) < tolerance_m, (
        f"JGD2011 height 0 at Tokyo should map to WGS84 ellipsoidal "
        f"~{expected_n:.2f} m (geoid undulation), got {z_ellip:.3f} m. "
        f"Δ={z_ellip - expected_n:+.3f} m exceeds {tolerance_m} m tolerance. "
        "Likely PROJ silently returned an identity vertical transform — "
        "either the geoid grid is missing or the compound-CRS resolution "
        "failed."
    )

    # Frame should now report ellipsoid (downstream consumers gate on this).
    assert scene.frame.vertical_datum == "ellipsoid"


@jgd2011_grid_required
def test_convert_to_ellipsoidal_applies_same_datum_to_terrain_and_buildings() -> None:
    """Regression: buildings + terrain imported together share the same
    vertical datum, so both undergo the same vertical conversion. Without
    this, terrain stays orthometric while buildings become ellipsoidal —
    exactly the floating/sinking-edges symptom we hit in Tokyo."""
    from aodt_py.scene_data import TerrainMesh

    scene, bldg = _tokyo_scene()
    scene.buildings.vertical_crs = "EPSG:6695"
    # Give the building real geometry (triangle-count gates elsewhere in
    # the pipeline require non-empty indices).
    bldg.vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    bldg.indices = np.array([0, 1, 2], dtype=np.uint32)

    scene.terrain = TerrainMesh(
        vertices=np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float64,
        ),
        indices=np.array([0, 1, 2], dtype=np.uint32),
        frame=LayerFrame.LOCAL,
        vertical_crs="EPSG:6695",
    )

    _convert_to_ellipsoidal(scene)

    z_b = float(bldg.vertices[0, 2])
    z_t = float(scene.terrain.vertices[0, 2])
    assert abs(z_b - z_t) < 0.01, (
        f"Building Z ({z_b:.3f} m) and terrain Z ({z_t:.3f} m) should match "
        "after sharing the same vertical datum — drift > 1 cm indicates "
        "inconsistent vertical conversion."
    )
    assert z_b > 30.0, (
        f"Geoid not applied: {z_b:.3f} m at Tokyo should be ~+36 m"
    )
