# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native geometry production and delivery to calibration."""

from numpy.typing import NDArray

import numpy as np
import pytest

from aodt.calibration.adapters.scene import to_antenna_and_geometry_inputs
from aodt.connector.omni_messages import StartSimResult
from aodt.ctx_builder.geometry_builder import (
    BuildGeoInfoResults,
    _tri_hashes_cal,
    _tree_hashes_cal,
    build_geo_info_calibration,
)
from aodt.emsolver import (  # type: ignore[attr-defined]
    AntennaPanel,
    EMDiffuseType,
    GeometryInfo,
    Mesh,
    MeshVec,
    PanelVec,
    PatternVec,
    RTConfig,
    ScattererInfo,
    TXInfo,
    VegetationInfo,
    VegetationInfoVec,
)
from aodt.utils import (  # type: ignore[attr-defined]
    Float3,
    I32Vec,
    StringVec,
    numpy_to_float3_vec,
)
from aodt.utils.return_wrapper import Failure, Success


def _mesh(tags: list[int], diffuse: bool = True, area: float = 0.123456789) -> Mesh:
    mesh = Mesh()
    mesh.triangle_material_ids = I32Vec(tags)
    mesh.is_diffusion = diffuse
    mesh.diffuse_dS_sqm = area
    vertices = np.tile([[0, 0, 0], [1, 0, 0], [0, 1, 0]], (len(tags), 1))
    mesh.mesh_vertices = numpy_to_float3_vec(vertices.astype(np.float32))
    return mesh


def _scene() -> tuple[GeometryInfo, NDArray[np.int64]]:
    geometry = GeometryInfo()
    geometry.building_mesh = MeshVec([_mesh([3, 4])])
    geometry.terrain_mesh = MeshVec([_mesh([5], False)])
    geometry.meters_per_unit = 1.0
    result = build_geo_info_calibration(
        BuildGeoInfoResults(
            geometry_info=geometry,
            bldg_spatial_indices=[np.array([(1 << 64) - 1, 1 << 63], dtype=np.uint64)],
            terrain_spatial_indices=[np.array([7], dtype=np.uint64)],
        )
    )
    assert isinstance(result, Success)
    return geometry, result.value


def test_producer_emits_hashes_in_triangle_order() -> None:
    """Producer emits hashes buildings-first, in mesh then triangle order.

    The solver slices this array by the mesh counts it already holds, so the
    order here IS the binding between a hash and its triangle.
    """
    _, hashes = _scene()
    assert hashes.tolist() == [-1, -(1 << 63), 7]
    assert hashes.dtype == np.int64


def test_empty_triangle_and_tree_producers_return_empty_arrays() -> None:
    """Empty triangle and tree producers return empty arrays."""
    for result in (
        _tri_hashes_cal(MeshVec(), []),
        _tree_hashes_cal(VegetationInfoVec(), []),
    ):
        assert isinstance(result, Success)
        assert result.value.size == 0


def test_tree_producer_preserves_instance_order_and_unsigned_hashes() -> None:
    """Tree producer preserves instance order and unsigned hashes."""
    trees = VegetationInfoVec()
    for mesh_index, tag in [(1, 8), (0, 9)]:
        tree = VegetationInfo()
        tree.mesh_ind = mesh_index
        tree.vegetation_material_id = tag
        trees.append(tree)
    result = _tree_hashes_cal(trees, [(1 << 64) - 1, 1 << 63])
    assert isinstance(result, Success)
    # u64 bit patterns kept as bits, one row per INSTANCE.
    assert result.value.view(np.int64).tolist() == [-1, -(1 << 63)]


@pytest.mark.parametrize("indices", [[], [np.array([1], dtype=np.uint64)]])
def test_triangle_producer_rejects_misaligned_indices(
    indices: list[NDArray[np.uint64]],
) -> None:
    """Triangle producer rejects misaligned indices."""
    assert isinstance(_tri_hashes_cal(MeshVec([_mesh([1, 2])]), indices), Failure)


def test_tree_producer_rejects_missing_indices_or_mesh() -> None:
    """Tree producer rejects missing indices or mesh."""
    trees = VegetationInfoVec([VegetationInfo()])
    assert isinstance(_tree_hashes_cal(trees, []), Failure)


def test_building_and_terrain_index_counts_cannot_cancel_each_other() -> None:
    """Building and terrain index counts cannot cancel each other."""
    geometry = GeometryInfo()
    geometry.building_mesh = MeshVec([_mesh([1])])
    geometry.terrain_mesh = MeshVec([_mesh([2]), _mesh([3])])
    result = build_geo_info_calibration(
        BuildGeoInfoResults(
            geometry_info=geometry,
            bldg_spatial_indices=[np.array([1]), np.array([2])],
            terrain_spatial_indices=[np.array([3])],
        )
    )
    assert isinstance(result, Failure)


@pytest.mark.parametrize(
    "bldg, terrain, trees",
    [([1], [2], [-(1 << 63)])],
)
def test_negative_stage_hash_fails_before_calibration(
    bldg: list[int], terrain: list[int], trees: list[int] | None
) -> None:
    """A negative vegetation stage hash was read through a signed type: hard fail."""
    geometry = GeometryInfo()
    geometry.building_mesh = MeshVec([_mesh([1])])
    geometry.terrain_mesh = MeshVec([_mesh([2])])
    geometry.vegetation_info = VegetationInfoVec(
        [VegetationInfo() for _ in trees or []]
    )
    result = build_geo_info_calibration(
        BuildGeoInfoResults(
            geometry_info=geometry,
            bldg_spatial_indices=[np.array(bldg, dtype=np.int64)],
            terrain_spatial_indices=[np.array(terrain, dtype=np.int64)],
            tree_spatial_indices=trees,
        )
    )
    assert isinstance(result, Failure)


def test_native_scene_reaches_entry_without_repacking_and_preserves_absence() -> None:
    """Native scene reaches entry without repacking and preserves absence."""
    geometry, hashes = _scene()
    ssr = StartSimResult(geometry_info=geometry, list_of_hashes=hashes)
    args = to_antenna_and_geometry_inputs(ssr, PanelVec(), PatternVec())
    assert args is not None
    assert np.array_equal(args.hashes_per_prim.numpy(), hashes)
    ssr.list_of_hashes = None
    args = to_antenna_and_geometry_inputs(ssr, PanelVec(), PatternVec())
    assert args is not None
    assert args.hashes_per_prim.numel() == 0


def test_scatterer_run_passes_timeline_and_needs_one_reference_mesh() -> None:
    """Scatterer run passes the timeline through and demands one car mesh."""
    geometry, hashes = _scene()
    geometry.scatterer_mesh = MeshVec([_mesh([8, 9])])
    ssr = StartSimResult(geometry_info=geometry, list_of_hashes=hashes)
    timeline = [[ScattererInfo(), ScattererInfo()]]
    args = to_antenna_and_geometry_inputs(ssr, PanelVec(), PatternVec(), timeline)
    assert args is not None
    # The seam only carries the poses; it builds no car table.
    assert args.scatterer_timeline == timeline

    geometry.scatterer_mesh = MeshVec([_mesh([8]), _mesh([9])])
    with pytest.raises(ValueError):
        to_antenna_and_geometry_inputs(ssr, PanelVec(), PatternVec(), timeline)


def _ru(tx_id: int, fft_size: int) -> TXInfo:
    ru = TXInfo()
    ru.tx_id = tx_id
    ru.fft_size = fft_size
    ru.subcarrier_spacing_hz = 30e3
    return ru


@pytest.mark.parametrize(
    "fft_sizes", [[1024], [2048, 2048], [1024, 1024, 1024]], ids=str
)
def test_rus_sharing_one_fft_size_pass_through(fft_sizes: list[int]) -> None:
    """A single RU, or RUs that agree on fft_size, reach the entry unchanged."""
    geometry, hashes = _scene()
    rus = [_ru(tx_id, size) for tx_id, size in enumerate(fft_sizes, start=1)]
    ssr = StartSimResult(geometry_info=geometry, list_of_hashes=hashes, ru_infos=rus)
    args = to_antenna_and_geometry_inputs(ssr, PanelVec(), PatternVec())
    assert args is not None
    assert len(args.ru_infos) == len(rus)


def test_rus_with_different_fft_sizes_are_rejected_before_the_core() -> None:
    """The core builds one frequency axis, so mixed fft_size fails up front."""
    geometry, hashes = _scene()
    ssr = StartSimResult(
        geometry_info=geometry,
        list_of_hashes=hashes,
        ru_infos=[_ru(1, 1024), _ru(2, 2048)],
    )
    with pytest.raises(ValueError, match=r"RU 1.*1024.*RU 2.*2048"):
        to_antenna_and_geometry_inputs(ssr, PanelVec(), PatternVec())


@pytest.mark.parametrize("fast_mode", [False, True], ids=["off", "on"])
def test_fast_mode_is_rejected_before_the_core(fast_mode: bool) -> None:
    """Calibration needs every traced path, so fast mode is an input error."""
    geometry, hashes = _scene()
    ssr = StartSimResult(
        geometry_info=geometry,
        list_of_hashes=hashes,
        ru_infos=[_ru(1, 1024)],
        rt_config=RTConfig(fast_mode=fast_mode),
    )
    if fast_mode:
        with pytest.raises(ValueError, match="cannot run in fast mode"):
            to_antenna_and_geometry_inputs(ssr, PanelVec(), PatternVec())
    else:
        assert to_antenna_and_geometry_inputs(ssr, PanelVec(), PatternVec())


@pytest.mark.parametrize(
    "diffuse_type",
    [EMDiffuseType.LAMBERTIAN, EMDiffuseType.DIRECTIONAL],
    ids=["lambertian", "directional"],
)
def test_directional_diffuse_is_rejected_before_the_core(  # type: ignore[misc]
    diffuse_type: EMDiffuseType,
) -> None:
    """Calibration models the Lambertian lobe only, so directional is an error."""
    geometry, hashes = _scene()
    ssr = StartSimResult(
        geometry_info=geometry,
        list_of_hashes=hashes,
        ru_infos=[_ru(1, 1024)],
        rt_config=RTConfig(em_diffuse_type=diffuse_type),
    )
    if diffuse_type == EMDiffuseType.DIRECTIONAL:
        with pytest.raises(ValueError, match="only the Lambertian diffuse lobe"):
            to_antenna_and_geometry_inputs(ssr, PanelVec(), PatternVec())
    else:
        assert to_antenna_and_geometry_inputs(ssr, PanelVec(), PatternVec())


def _panel(names: list[str]) -> AntennaPanel:
    panel = AntennaPanel()
    panel.panel_name = "panel_00"
    panel.antenna_names = StringVec(names)
    return panel


@pytest.mark.parametrize(
    "names", [["Halfwave_dipole"], ["rec-microstrip patch"], ["custom_a"]], ids=str
)
def test_polarized_and_custom_panel_patterns_pass_through(names: list[str]) -> None:
    """A polarized builtin or a custom pattern name reaches the entry unchanged."""
    geometry, hashes = _scene()
    ssr = StartSimResult(
        geometry_info=geometry, list_of_hashes=hashes, ru_infos=[_ru(1, 1024)]
    )
    args = to_antenna_and_geometry_inputs(ssr, PanelVec([_panel(names)]), PatternVec())
    assert args is not None
    assert len(args.panels) == 1


@pytest.mark.parametrize("names", [["isotropic"], ["Isotropic"], []], ids=str)
def test_isotropic_panels_are_rejected_before_the_core(names: list[str]) -> None:
    """Isotropic antennas are out of scope, so the panel fails up front."""
    geometry, hashes = _scene()
    ssr = StartSimResult(
        geometry_info=geometry, list_of_hashes=hashes, ru_infos=[_ru(1, 1024)]
    )
    with pytest.raises(ValueError, match="out of scope for calibration"):
        to_antenna_and_geometry_inputs(ssr, PanelVec([_panel(names)]), PatternVec())


def _panel_ru(
    tx_id: int, first_deg: float, second_deg: float, dual: bool = True
) -> TXInfo:
    """RU whose two port orientations carry the given polarization rolls."""
    ru = _ru(tx_id, 1024)
    ru.dual_polarized_antenna = dual
    for roll_deg in (first_deg, second_deg):
        ru.antenna_rotation_angles.append(Float3(np.deg2rad(roll_deg), 0.1, 0.2))
    return ru


def _inputs_for(rus: list[TXInfo]) -> None:
    geometry, hashes = _scene()
    ssr = StartSimResult(geometry_info=geometry, list_of_hashes=hashes, ru_infos=rus)
    to_antenna_and_geometry_inputs(ssr, PanelVec(), PatternVec())


@pytest.mark.parametrize("rolls", [(0, 90), (45, 135), (350, 80)], ids=str)
def test_dual_pol_rolls_one_quarter_turn_apart_pass_through(
    rolls: tuple[float, float],
) -> None:
    """The second port sits a quarter turn after the first, so the RU passes."""
    _inputs_for([_panel_ru(1, *rolls)])


@pytest.mark.parametrize("rolls", [(0, 45), (0, -90), (0, 180)], ids=str)
def test_dual_pol_rolls_not_a_quarter_turn_apart_are_rejected(
    rolls: tuple[float, float],
) -> None:
    """Any other separation is refused: the export writes a quarter turn."""
    with pytest.raises(ValueError, match=r"RU 1.*second polarization roll"):
        _inputs_for([_panel_ru(1, *rolls)])


def test_single_pol_ru_roll_values_are_not_checked() -> None:
    """A single-polarization RU has no second port, so its rolls are not compared."""
    _inputs_for([_panel_ru(1, 0, 45, dual=False)])


def test_roll_rejection_names_the_offending_ru() -> None:
    """With several RUs the error names the one whose rolls are off."""
    rus = [_panel_ru(1, 0, 90), _panel_ru(2, 0, 45)]
    with pytest.raises(ValueError, match=r"RU 2.*0\.0.*45\.0"):
        _inputs_for(rus)
