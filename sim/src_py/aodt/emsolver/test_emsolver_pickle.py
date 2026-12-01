# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EM solver serialization tests."""

import pickle
from typing import Dict, List, Union
import numpy as np
import pytest

from aodt.utils import (  # type: ignore[attr-defined]
    Float3,
    Float3Vec,
    IntPairVec,
    I32Vec,
    StringVec,
    FloatVec,
    DeviceComplexVec,
    DeviceComplex2DVec,
    DeviceComplex,
)

from aodt.emsolver import (  # type: ignore[attr-defined]
    Matrix4x4,
    RayPath,
    EMMaterial,
    EMInteractType,
    BuildingEdge,
    BuildingEdgeVec,
    AntennaPattern,
    AntennaPanel,
    AntennaType,
    TXInfo,
    AntennaInfo,
    PanelVec,
    PatternVec,
    RTConfig,
    GeometryInfo,
    Mesh,
    RXInfo,
    EMDiffuseType,
    EMDiffractionCoefficient,
    EMTruncationPolicy,
    EMTruncationScope,
    MaterialMap,
    MeshVec,
    RayPathVec,
    TXInfoVec,
    RXInfoVec,
    ScattererInfo,
    ScattererInfoVec,
    ScattererType,
    EMVegetationModel,
    VegetationInfo,
    VegetationInfoVec,
    VegetationType,
)


def create_matrix4x4() -> Matrix4x4:
    """Create a test Matrix4x4 instance."""
    mat = Matrix4x4()
    for i in range(4):
        for j in range(4):
            mat.m[i][j] = float(i + j * 4)
    return mat


def create_raypath() -> RayPath:
    """Create a test RayPath instance."""
    path = RayPath()
    path.tx_id = 1
    path.rx_id = 2
    path.rx_index = 3
    path.num_points = 2

    path.tx_ij[0] = 1
    path.tx_ij[1] = 2
    path.rx_ij[0] = 3
    path.rx_ij[1] = 4

    for i in range(path.num_points):
        path.points[i] = np.array(
            [[float(i), float(i + 1), float(i + 2)]], dtype=np.float32
        )
        path.normals[i] = np.array(
            [[float(i + 3), float(i + 4), float(i + 5)]], dtype=np.float32
        )
        path.object_ids[i] = i
        path.prim_ids[i] = i
        path.point_types[i] = EMInteractType.REFLECTION
        path.vegetation_depths[i] = 0.0

    for i in range(4):
        path.cir_ampl[i] = np.complex64(complex(i, i + 1))

    path.cir_delay = 1.234
    return path


def create_emmaterial() -> EMMaterial:
    """Create a test EMMaterial instance."""
    material = EMMaterial(
        a=1.1,
        b=2.2,
        c=3.3,
        d=4.4,
        roughness_rms=0.1,
        k_xpol=0.2,
        scattering_coeff=0.3,
        exponent_alpha_R=2,
        exponent_alpha_I=3,
        lambda_R=0.5,
        thickness_m=0.01,
    )
    return material


# One value per EMMaterial member, each different from create_emmaterial's.
CHANGED_EMMATERIAL_VALUES: Dict[str, object] = {
    "a": 1.5,
    "b": 2.5,
    "c": 3.5,
    "d": 4.5,
    "roughness_rms": 0.125,
    "k_xpol": 0.25,
    "scattering_coeff": 0.375,
    "exponent_alpha_R": 4,
    "exponent_alpha_I": 5,
    "lambda_R": 0.625,
    "thickness_m": 0.5,
}


def test_emmaterial_changed_values_cover_every_member() -> None:
    """The table of changed values names every bound EMMaterial member."""
    bound = sorted(
        name
        for name, value in vars(EMMaterial).items()
        if isinstance(value, property) and not name.startswith("_")
    )
    assert sorted(CHANGED_EMMATERIAL_VALUES) == bound


@pytest.mark.parametrize("name", sorted(CHANGED_EMMATERIAL_VALUES))
def test_emmaterial_eq_sees_each_member(name: str) -> None:
    """Two materials that differ in one member only are not equal.

    Before, the comparison was a comma expression whose value was the
    thickness comparison alone, so every other member was ignored.
    """
    base = create_emmaterial()
    changed = create_emmaterial()
    setattr(changed, name, CHANGED_EMMATERIAL_VALUES[name])
    assert getattr(changed, name) != getattr(base, name)
    assert changed != base
    assert create_emmaterial() == create_emmaterial()


def create_pattern() -> AntennaPattern:
    """Create a simple AntennaPattern."""
    return AntennaPattern(
        pattern_type=AntennaType.HALFWAVE_DIPOLE,
        ampls_theta=DeviceComplex2DVec(
            [
                DeviceComplexVec([DeviceComplex(1.0, 2.0), DeviceComplex(3.0, 4.0)]),
                DeviceComplexVec(
                    [DeviceComplex(-1.0, -2.0), DeviceComplex(-3.0, -4.0)]
                ),
            ]
        ),
        ampls_phi=DeviceComplex2DVec(
            [
                DeviceComplexVec([DeviceComplex(0.7, 0.3), DeviceComplex(0.2, 0.8)]),
                DeviceComplexVec(
                    [DeviceComplex(-0.7, -0.3), DeviceComplex(-0.2, -0.8)]
                ),
            ]
        ),
    )


def create_panel() -> AntennaPanel:
    """Create an AntennaPanel."""
    return AntennaPanel(
        panel_name="test_panel",
        antenna_names=StringVec(["ant1", "ant2"]),
        antenna_pattern_indices=I32Vec([0, 1]),
        frequencies=FloatVec([2.4e9, 5.0e9]),
        thetas=FloatVec([0.0, np.pi / 4, np.pi / 2]),
        phis=FloatVec([0.0, np.pi / 2, np.pi]),
        reference_freq=2.4e9,
        dual_polarized=True,
        num_loc_antenna_horz=4,
        num_loc_antenna_vert=2,
        antenna_spacing_horz=0.7,
        antenna_spacing_vert=0.7,
        antenna_roll_angle_first_polz=0.0,
        antenna_roll_angle_second_polz=np.pi / 2,
    )


def create_antenna_info() -> AntennaInfo:
    """Create an AntennaInfo with multiple panels and patterns."""
    info = AntennaInfo()
    info.panels = PanelVec([create_panel(), create_panel()])
    info.patterns = PatternVec([create_pattern(), create_pattern(), create_pattern()])
    return info


def create_tx_info() -> TXInfo:
    """Create a TXInfo instance."""
    tx = TXInfo()
    tx.tx_id = 1
    tx.tx_center = Float3(10.0, 20.0, 30.0)
    tx.panel_id = I32Vec([0])
    tx.height = 15.0
    tx.mech_azimuth_deg = 45.0
    tx.mech_tilt_deg = 10.0
    tx.carrier_freq = 2.4e9
    tx.carrier_bandwidth = 20e6
    tx.subcarrier_spacing_hz = 30e3
    tx.fft_size = 1024
    tx.radiated_power_w = 1.0
    tx.antenna_names = StringVec(["ant1", "ant2"])
    tx.antenna_pattern_indices = I32Vec([0, 1])
    tx.dual_polarized_antenna = True
    tx.antenna_rotation_angles = Float3Vec(
        [Float3(0.0, 0.0, 0.0), Float3(np.pi / 2, 0.0, 0.0)]
    )
    tx.num_loc_antenna_horz = 2
    tx.num_loc_antenna_vert = 1
    tx.loc_antenna = Float3Vec([Float3(0.0, 0.0, 0.0), Float3(0.5, 0.0, 0.0)])
    tx.ij_antenna = IntPairVec([(0, 0), (1, 0)])
    return tx


def create_rx_info() -> RXInfo:
    """Create a RXInfo instance."""
    rx = RXInfo()
    rx.rx_id = 1
    rx.rx_center = Float3(1.0, 2.0, 3.0)
    rx.t_rx = Matrix4x4()
    rx.panel_id = I32Vec([0])
    rx.radiated_power_w = 0.1
    rx.antenna_names = StringVec(["ue_ant1", "ue_ant2"])
    rx.antenna_pattern_indices = I32Vec([0, 1])
    rx.dual_polarized_antenna = True
    rx.antenna_rotation_angles = Float3Vec(
        [Float3(0.0, 0.0, 0.0), Float3(np.pi / 2, 0.0, 0.0)]
    )
    rx.num_loc_antenna_horz = 2
    rx.num_loc_antenna_vert = 1
    rx.loc_antenna = Float3Vec([Float3(0.0, 0.0, 0.0), Float3(0.25, 0.0, 0.0)])
    rx.ij_antenna = IntPairVec([(0, 0), (1, 0)])
    return rx


def create_mesh() -> Mesh:
    """Create a Mesh instance."""
    mesh = Mesh()
    mesh.mesh_vertices = Float3Vec(
        [
            Float3(0.0, 0.0, 0.0),
            Float3(1.0, 0.0, 0.0),
            Float3(0.0, 1.0, 0.0),
            Float3(1.0, 1.0, 0.0),
        ]
    )
    mesh.triangle_material_ids = I32Vec([0, 0])
    mesh.is_diffusion = True
    mesh.is_diffraction = True
    mesh.is_transmission = False
    return mesh


def create_building_edge() -> BuildingEdge:
    """Create a BuildingEdge instance."""
    edge = BuildingEdge()
    edge.p1 = Float3(0.0, 0.0, 0.0)
    edge.p2 = Float3(1.0, 0.0, 0.0)
    edge.e = Float3(1.0, 0.0, 0.0)
    edge.e1 = Float3(0.0, 1.0, 0.0)
    edge.e2 = Float3(0.0, -1.0, 0.0)
    edge.n1 = Float3(0.0, 0.0, 1.0)
    edge.n2 = Float3(0.0, 0.0, -1.0)
    edge.triangle_id1 = 3
    edge.triangle_id2 = 4
    edge.material_id1 = 5
    edge.material_id2 = 6
    edge.diffuse_attr_1 = 1
    edge.diffuse_attr_2 = 0
    return edge


def create_building_edge_vec() -> BuildingEdgeVec:
    """Create a vector of BuildingEdge instances."""
    edge_a = create_building_edge()
    edge_b = create_building_edge()
    edge_b.triangle_id2 = 9
    edge_b.diffuse_attr_2 = 1
    return BuildingEdgeVec([edge_a, edge_b])


def create_scatterer_info() -> ScattererInfo:
    """Create a ScattererInfo instance."""
    scatterer_info = ScattererInfo()
    scatterer_info.id = 0
    scatterer_info.type = ScattererType.VEHICLE
    scatterer_info.mesh_ind = 0
    scatterer_info.transform = Matrix4x4()
    return scatterer_info


def create_material_map() -> MaterialMap:
    """Create a MaterialMap instance."""
    material_dict = MaterialMap()
    material_dict["concrete"] = (
        0,
        EMMaterial(
            a=1.1,
            b=2.2,
            c=3.3,
            d=4.4,
            roughness_rms=0.1,
            k_xpol=0.2,
            scattering_coeff=0.3,
            exponent_alpha_R=2,
            exponent_alpha_I=3,
            lambda_R=0.5,
            thickness_m=0.01,
        ),
    )
    material_dict["glass"] = (
        1,
        EMMaterial(
            a=5.5,
            b=6.6,
            c=7.7,
            d=8.8,
            roughness_rms=0.2,
            k_xpol=0.3,
            scattering_coeff=0.4,
            exponent_alpha_R=5,
            exponent_alpha_I=6,
            lambda_R=0.7,
            thickness_m=0.02,
        ),
    )
    return material_dict


def create_geometry_info() -> GeometryInfo:
    """Create a GeometryInfo instance."""
    info = GeometryInfo()
    info.building_mesh = MeshVec([create_mesh()])
    info.terrain_mesh = MeshVec([create_mesh()])
    info.scatterer_mesh = MeshVec([create_mesh()])
    info.scatterer_info = ScattererInfoVec([create_scatterer_info()])
    info.material_dict = create_material_map()
    info.meters_per_unit = 0.01
    return info


def create_rt_config() -> RTConfig:
    """Create a RTConfig instance."""
    return RTConfig(
        num_rays_in_thousands=100,
        max_num_bounces=5,
        max_num_transmissions=7,
        rx_sphere_radius_cm=10.0,
        em_diffuse_type=EMDiffuseType.DIRECTIONAL,
        use_only_first_antenna_pair=True,
        write_cfr_results=True,
        write_tau_mins=True,
        write_delay_moments=True,
        write_truncation_receipts=False,
        max_num_paths_per_ant_pair=500,
        truncation_scope=EMTruncationScope.POOLED,
        em_vegetation_model=EMVegetationModel.ITU_R,
        write_cir_results=True,
        write_cir_angles=False,
        fast_mode=True,
        copy_ray_paths_to_host=True,
        vram_budget_bytes=4096,
    )


def test_rt_config_pickle_preserves_every_field_independently() -> None:
    """Pickle restore preserves each RTConfig field, not only equality."""
    config = create_rt_config()
    restored = pickle.loads(pickle.dumps(config))
    assert restored.num_rays_in_thousands == config.num_rays_in_thousands
    assert restored.max_num_bounces == config.max_num_bounces
    assert restored.max_num_transmissions == config.max_num_transmissions
    assert restored.rx_sphere_radius_cm == config.rx_sphere_radius_cm
    assert restored.em_diffuse_type == config.em_diffuse_type
    assert restored.use_only_first_antenna_pair == config.use_only_first_antenna_pair
    assert restored.write_cfr_results == config.write_cfr_results
    assert restored.write_tau_mins == config.write_tau_mins
    assert restored.write_delay_moments == config.write_delay_moments
    assert restored.write_truncation_receipts == config.write_truncation_receipts
    assert restored.simulate_ran == config.simulate_ran
    assert restored.max_num_paths_per_ant_pair == config.max_num_paths_per_ant_pair
    assert restored.truncation_scope == config.truncation_scope
    assert restored.em_vegetation_model == config.em_vegetation_model
    assert restored.write_cir_results == config.write_cir_results
    assert restored.write_cir_angles == config.write_cir_angles
    assert restored.fast_mode == config.fast_mode
    assert restored.copy_ray_paths_to_host == config.copy_ray_paths_to_host
    assert restored.vram_budget_bytes == config.vram_budget_bytes


def test_rt_config_copy_ray_paths_to_host_roundtrip() -> None:
    """Verify host ray path copy flag survives common Python API operations."""
    config = create_rt_config()
    config.copy_ray_paths_to_host = True
    assert config.simulate_ran is False

    copied = RTConfig(config)
    assert copied.copy_ray_paths_to_host
    assert copied.simulate_ran is False
    assert copied == config
    assert "copy_ray_paths_to_host=true" in repr(config)

    restored = pickle.loads(pickle.dumps(config))
    assert restored.copy_ray_paths_to_host
    assert restored.simulate_ran is False
    assert restored == config


# One value per RTConfig member, each different from the member's default.
# The keys must be exactly RTConfig._fields, so a member added to the header
# (and to the binding's field list) needs a value here too.
NON_DEFAULT_RT_CONFIG_VALUES: Dict[str, object] = {
    "num_rays_in_thousands": 100,
    "max_num_bounces": 5,
    "rx_sphere_radius_cm": 10.5,
    "em_diffuse_type": EMDiffuseType.DIRECTIONAL,
    "use_only_first_antenna_pair": True,
    "write_tau_mins": True,
    "simulate_ran": True,
    "max_num_paths_per_ant_pair": 500,
    # The enum has one member; any other value is still carried as a value.
    "em_vegetation_model": EMVegetationModel(1),
    "fast_mode": True,
    "copy_ray_paths_to_host": True,
    "max_num_transmissions": 7,
    "write_cfr_results": True,
    "write_cir_results": True,
    "write_delay_moments": True,
    "write_truncation_receipts": False,
    "truncation_scope": EMTruncationScope.POOLED,
    "write_cir_angles": False,
    "vram_budget_bytes": 4096,
    "rx_sphere_radius_max_cm": 250.0,
    "truncation_policy": EMTruncationPolicy.WEIGHTED_STABLE,
    "edge_min_dihedral_deg": 12.5,
    "edge_capsule_radius_cm": 150.0,
    "edge_capsule_radius_max_cm": 0.0,
    "keller_exact_children": 0,
    "diffraction_coefficient": EMDiffractionCoefficient.WEIGHT_FREE,
    "diffuse_after_reflections": 2,
    "scatter_first_reflections": 3,
    "aimed_los_rays": 0,
    "relaunch_election": 0,
    "building_contact_tol_cm": 7.5,
    "building_inside_guard": 1,
}


def _bound_properties(cls: type) -> List[str]:
    """Return the public read-write properties a pybind11 class binds."""
    return sorted(
        name
        for name, value in vars(cls).items()
        if isinstance(value, property) and not name.startswith("_")
    )


def _rt_config_with(values: Dict[str, object]) -> RTConfig:
    """Return a default RTConfig with the given members set."""
    config = RTConfig()
    for name, value in values.items():
        setattr(config, name, value)
    return config


def test_rt_config_field_list_is_every_bound_member() -> None:
    """The binding's one field list names every RTConfig member once.

    The list drives the pickle tuple, __eq__ and __repr__; its length is
    checked against the member count of the header struct at compile time,
    and here against the members the binding exposes.
    """
    names = list(RTConfig._fields)
    assert len(names) == len(set(names))
    assert sorted(names) == _bound_properties(RTConfig)
    assert sorted(NON_DEFAULT_RT_CONFIG_VALUES) == sorted(names)
    # The first pickled layout keeps its slots; new members are appended.
    assert names[:19] == [
        "num_rays_in_thousands",
        "max_num_bounces",
        "rx_sphere_radius_cm",
        "em_diffuse_type",
        "use_only_first_antenna_pair",
        "write_tau_mins",
        "simulate_ran",
        "max_num_paths_per_ant_pair",
        "em_vegetation_model",
        "fast_mode",
        "copy_ray_paths_to_host",
        "max_num_transmissions",
        "write_cfr_results",
        "write_cir_results",
        "write_delay_moments",
        "write_truncation_receipts",
        "truncation_scope",
        "write_cir_angles",
        "vram_budget_bytes",
    ]


def test_rt_config_pickle_preserves_every_member() -> None:
    """A round trip keeps every member, the 13 once dropped included."""
    defaults = RTConfig()
    config = _rt_config_with(NON_DEFAULT_RT_CONFIG_VALUES)
    restored = pickle.loads(pickle.dumps(config))
    for name, value in NON_DEFAULT_RT_CONFIG_VALUES.items():
        assert getattr(defaults, name) != value, name
        assert getattr(restored, name) == value, name
    assert restored == config


@pytest.mark.parametrize("name", sorted(NON_DEFAULT_RT_CONFIG_VALUES))
def test_rt_config_eq_and_pickle_see_each_member(name: str) -> None:
    """Changing one member alone makes the configs differ and survives pickle."""
    changed = _rt_config_with({name: NON_DEFAULT_RT_CONFIG_VALUES[name]})
    assert changed != RTConfig()
    assert RTConfig() == RTConfig()
    restored = pickle.loads(pickle.dumps(changed))
    assert restored == changed
    assert getattr(restored, name) == NON_DEFAULT_RT_CONFIG_VALUES[name]


def test_rt_config_repr_names_every_member() -> None:
    """__repr__ prints every member, booleans and enums as before."""
    text = repr(_rt_config_with(NON_DEFAULT_RT_CONFIG_VALUES))
    for name in RTConfig._fields:
        assert f"{name}=" in text, name
    assert text.startswith("<RTConfig(num_rays_in_thousands=100, ")
    assert "copy_ray_paths_to_host=true" in text
    assert "diffraction_coefficient=0" in text
    assert "keller_exact_children=0" in text


def test_rt_config_first_pickle_layout_still_loads() -> None:
    """A tuple of the first pickled layout loads; the appended members default."""
    config = _rt_config_with(NON_DEFAULT_RT_CONFIG_VALUES)
    state = config.__getstate__()
    assert len(state) == len(RTConfig._fields)

    restored = RTConfig.__new__(RTConfig)
    restored.__setstate__(state[:19])
    defaults = RTConfig()
    for index, name in enumerate(RTConfig._fields):
        expected = NON_DEFAULT_RT_CONFIG_VALUES[name]
        if index >= 19:
            expected = getattr(defaults, name)
        assert getattr(restored, name) == expected, name


@pytest.mark.parametrize("size_delta", [-1, 1])
def test_rt_config_pickle_refuses_a_tuple_of_another_layout(size_delta: int) -> None:
    """Shorter than the first layout or longer than the list: refused."""
    state = tuple(RTConfig().__getstate__())
    if size_delta < 0:
        bad_state = state[:18]
    else:
        bad_state = state + (0,)
    restored = RTConfig.__new__(RTConfig)
    with pytest.raises(RuntimeError, match="RTConfig tuple must have between"):
        restored.__setstate__(bad_state)


def create_vegetation_info() -> VegetationInfo:
    """Create a VegetationInfo with every member away from its default."""
    info = VegetationInfo()
    info.id = 4
    info.type = VegetationType(1)
    info.vegetation_material_id = 3
    info.mesh_ind = 2
    info.transform = create_matrix4x4()
    return info


def test_vegetation_info_field_list_is_every_bound_member() -> None:
    """The VegetationInfo field list names every member once."""
    names = list(VegetationInfo._fields)
    assert len(names) == len(set(names))
    assert sorted(names) == _bound_properties(VegetationInfo)
    assert names[:4] == ["id", "type", "mesh_ind", "transform"]


def test_vegetation_info_pickle_keeps_the_material_id() -> None:
    """The vegetation material id survives a round trip, alone and in a list."""
    info = create_vegetation_info()
    restored = pickle.loads(pickle.dumps(info))
    assert restored.vegetation_material_id == 3
    assert restored == info

    vector = VegetationInfoVec([info, VegetationInfo()])
    restored_vector = pickle.loads(pickle.dumps(vector))
    assert [v.vegetation_material_id for v in restored_vector] == [3, 0]


@pytest.mark.parametrize(
    "name, value",
    [
        ("id", 5),
        ("type", VegetationType(2)),
        ("vegetation_material_id", 7),
        ("mesh_ind", 1),
        ("transform", Matrix4x4()),
    ],
)
def test_vegetation_info_eq_sees_each_member(name: str, value: object) -> None:
    """Changing one member alone makes two VegetationInfo differ."""
    changed = create_vegetation_info()
    setattr(changed, name, value)
    assert changed != create_vegetation_info()
    assert create_vegetation_info() == create_vegetation_info()


def test_vegetation_info_repr_names_every_member() -> None:
    """__repr__ prints every VegetationInfo member."""
    text = repr(create_vegetation_info())
    for name in VegetationInfo._fields:
        assert f"{name}=" in text, name
    assert "vegetation_material_id=3" in text


def test_vegetation_info_first_pickle_layout_still_loads() -> None:
    """A tuple of the first pickled layout loads with the default material id."""
    state = create_vegetation_info().__getstate__()
    restored = VegetationInfo.__new__(VegetationInfo)
    restored.__setstate__(state[:4])
    assert restored.id == 4
    assert restored.mesh_ind == 2
    assert restored.vegetation_material_id == 0


EMValueType = Union[
    EMMaterial,
    RayPath,
    Matrix4x4,
    TXInfo,
    AntennaInfo,
    AntennaPanel,
    AntennaPattern,
    RXInfo,
    GeometryInfo,
    Mesh,
    BuildingEdge,
    RTConfig,
]


@pytest.mark.parametrize(
    "create_obj",
    [
        create_matrix4x4,
        create_raypath,
        create_emmaterial,
        create_pattern,
        create_panel,
        create_antenna_info,
        create_tx_info,
        create_rx_info,
        create_geometry_info,
        create_mesh,
        create_building_edge,
        create_rt_config,
    ],
    ids=[
        "Matrix4x4",
        "RayPath",
        "EMMaterial",
        "AntennaPattern",
        "AntennaPanel",
        "AntennaInfo",
        "TXInfo",
        "RXInfo",
        "GeometryInfo",
        "Mesh",
        "BuildingEdge",
        "RTConfig",
    ],
)
def test_em_pickle_roundtrip(create_obj: EMValueType) -> None:  # type: ignore[misc]
    """Parameterized test for pickle roundtrip of EM solver classes."""
    obj = create_obj()
    pickled = pickle.dumps(obj)
    unpickled = pickle.loads(pickled)
    assert type(obj) is type(unpickled)
    assert obj == unpickled


EMVectorType = Union[
    PanelVec,
    PatternVec,
    MeshVec,
    RayPathVec,
    TXInfoVec,
    RXInfoVec,
    ScattererInfoVec,
    BuildingEdgeVec,
]


def create_pattern_vec() -> PatternVec:
    """Create a vector of AntennaPattern instances."""
    return PatternVec([create_pattern(), create_pattern()])


def create_panel_vec() -> PanelVec:
    """Create a vector of AntennaPanel instances."""
    return PanelVec([create_panel(), create_panel()])


def create_mesh_vec() -> MeshVec:
    """Create a vector of Mesh instances."""
    return MeshVec([create_mesh(), create_mesh()])


def create_raypath_vec() -> RayPathVec:
    """Create a vector of RayPath instances."""
    return RayPathVec([create_raypath(), create_raypath()])


def create_txinfo_vec() -> TXInfoVec:
    """Create a vector of TXInfo instances."""
    return TXInfoVec([create_tx_info(), create_tx_info()])


def create_rxinfo_vec() -> RXInfoVec:
    """Create a vector of RXInfo instances."""
    return RXInfoVec([create_rx_info(), create_rx_info()])


def create_scattererinfo_vec() -> ScattererInfoVec:
    """Create a vector of ScattererInfo instances."""
    return ScattererInfoVec([create_scatterer_info(), create_scatterer_info()])


@pytest.mark.parametrize(
    "create_vector",
    [
        create_panel_vec,
        create_pattern_vec,
        create_mesh_vec,
        create_raypath_vec,
        create_txinfo_vec,
        create_rxinfo_vec,
        create_scattererinfo_vec,
        create_building_edge_vec,
    ],
    ids=[
        "PanelVec",
        "PatternVec",
        "MeshVec",
        "RayPathVec",
        "TXInfoVec",
        "RXInfoVec",
        "ScattererInfoVec",
        "BuildingEdgeVec",
    ],
)
def test_em_vector_pickle_roundtrip(create_vector: EMVectorType) -> None:  # type: ignore[misc]
    """Test pickle roundtrip for vector types."""
    vector = create_vector()
    pickled = pickle.dumps(vector)
    unpickled = pickle.loads(pickled)
    assert len(vector) == len(unpickled)
    for orig, new in zip(vector, unpickled):
        assert orig == new


@pytest.mark.parametrize("create_map", [create_material_map], ids=["MaterialMap"])
def test_material_map_pickle_roundtrip(create_map: MaterialMap) -> None:  # type: ignore[misc]
    """Test pickle roundtrip for material map."""
    material_map = create_map()
    pickled = pickle.dumps(material_map)
    unpickled = pickle.loads(pickled)
    assert len(material_map) == len(unpickled)
    for key in material_map:
        assert key in unpickled
        assert material_map[key] == unpickled[key]
