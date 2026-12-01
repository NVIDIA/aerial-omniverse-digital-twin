# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for aodt.calibration.export.calibrated_export.

The export behaviours are module functions taking the result views and the
seam's own boundary inputs as explicit arguments.

Validates:
1. Angle export (get_calibrated_angle_export_rows) — base + learned offset,
   the ON/OFF passthrough gating, the None-without-angles contract.
2. Calibrated prim container (build_calibrated_sim_prim_container) — ids,
   panel refs, angle wrapping, polarization roll fan-out, input-metadata
   preservation.

The old local-staging tests are not carried over: ``create_calibration_
local_staging_dir`` died with the class, and the staging directory is now
seam-owned end to end (``cal_manager._make_run_output_dir`` mints it,
``cal_manager`` refuses to run without it).
"""

import math
from types import SimpleNamespace
from typing import Optional, cast

import pytest  # pyright: ignore[reportMissingImports]
import torch  # pyright: ignore[reportMissingImports]

from aodt.calibration.cal_records import CalibrationParams
from aodt.calibration.adapters.prims import FetcherPrimContainer
from aodt.fetcher.antenna_prim import PanelPrim
from aodt.fetcher.node_prim import RUPrim, UEPrim
from aodt.calibration.export.time_axis import select_active_timesteps
from aodt.calibration.export.calibrated_export import (
    _mhz_from_frequency,
    _refuse_ue_panel_roll_spread,
    _watts_to_dbm,
    build_calibrated_sim_prim_container,
    get_calibrated_angle_export_rows,
)
from aodt.calibration.sim_config_merge import build_calibrated_sim_config
from aodt.calibration.tests.calibration_test_utils import (
    make_start_sim_result,
    make_submitted_config,
)
from aodt.fetcher.sim_config_parser import (
    AddNode,
    AddPanel,
    Position,
    UpdateAttrGroup,
)
from aodt.utils.return_wrapper import Success


def _watts_from_dbm(dbm: float) -> float:
    """Convert dBm to watts for input payload doubles."""
    return 10 ** ((dbm - 30.0) / 10.0)


def _result(
    *,
    ru_ids: Optional[list[int]] = None,
    ue_ids: Optional[list[int]] = None,
    ru_panel_ids: Optional[list[int]] = None,
    ue_panel_ids: Optional[list[int]] = None,
    ru_angles: Optional[torch.Tensor] = None,
    ue_angles: Optional[torch.Tensor] = None,
    ue_num_polz: Optional[list[int]] = None,
    indoor_ue_ids: Optional[list[int]] = None,
    active_groups: Optional[list[str]] = None,
) -> SimpleNamespace:
    """Build a minimal CalibrationResultProtocol double.

    Only the attributes get_calibrated_angle_export_rows /
    build_calibrated_sim_prim_container actually read.
    """
    return SimpleNamespace(
        active_groups=active_groups or [],
        radio=SimpleNamespace(
            ru_ids=ru_ids or [],
            ue_ids=ue_ids or [],
            ru_panel_ids=ru_panel_ids or [],
            ue_panel_ids=ue_panel_ids or [],
            ru_angles=ru_angles,
            ue_angles=ue_angles,
            ue_num_polz=ue_num_polz or [],
            time_axis=None,
            indoor_ue_ids=indoor_ue_ids or [],
        ),
        codebook=SimpleNamespace(panels={}),
    )


def _calib_params(rus: bool, ues: bool, **extra: bool) -> CalibrationParams:
    """calibration_target double with the two angle flags."""
    return cast(
        CalibrationParams,
        SimpleNamespace(
            native=SimpleNamespace(targets=SimpleNamespace(RUs=rus, UEs=ues, **extra))
        ),
    )


def _panel_record(
    panel_id: int,
    *,
    dual_polarized: bool = True,
    reference_freq_mhz: float = 3700.0,
    frequencies: Optional[list[float]] = None,
) -> SimpleNamespace:
    """Build a seam-converted (emsolver-shaped) input panel record.

    Mirrors aodt.sim.antenna_converter.to_emsolver_panel output units:
    frequencies/reference_freq in Hz, spacings in cm, radian rolls.
    """
    frequencies_mhz = frequencies if frequencies is not None else [reference_freq_mhz]
    return SimpleNamespace(
        panel_name=f"panel_{panel_id}",
        antenna_names=[f"panel_{panel_id}_element"],
        frequencies=[freq_mhz * 1.0e6 for freq_mhz in frequencies_mhz],
        thetas=[0.1, 0.2],
        phis=[0.3],
        reference_freq=reference_freq_mhz * 1.0e6,
        dual_polarized=dual_polarized,
        num_loc_antenna_horz=2,
        num_loc_antenna_vert=2,
        antenna_spacing_horz=5.2,
        antenna_spacing_vert=5.3,
    )


def _ru_info_record(
    entity_id: int,
    *,
    radiated_power_dbm: float = 41.0,
    carrier_freq_hz: float = 3.7e9,
    height: float = 1.5,
    tx_center: Optional[SimpleNamespace] = None,
    base_angles_deg: Optional[tuple[float, float, float]] = None,
    panel_id: int = 0,
) -> SimpleNamespace:
    """Build a complete boundary TXInfo double.

    ``base_angles_deg`` is (roll, tilt, azimuth): roll lands on
    ``antenna_rotation_angles[0].x`` in RADIANS, tilt/azimuth on the
    ``mech_*_deg`` fields — the exact split _base_angles_deg_by_ru_id reads.
    ``panel_id`` is the scene input panel index (``panel_id[0]``), the one
    the core clones a per-RU panel from.
    """
    roll_deg, tilt_deg, az_deg = base_angles_deg or (0.0, 0.0, 0.0)
    return SimpleNamespace(
        tx_id=entity_id,
        panel_id=[panel_id],
        tx_center=tx_center or SimpleNamespace(x=10.0, y=20.0, z=30.0),
        radiated_power_w=_watts_from_dbm(radiated_power_dbm),
        carrier_freq=carrier_freq_hz,
        height=height,
        mech_tilt_deg=tilt_deg,
        mech_azimuth_deg=az_deg,
        antenna_rotation_angles=[
            SimpleNamespace(x=math.radians(roll_deg), y=0.0, z=0.0)
        ],
    )


def _ue_info_record(
    entity_id: int,
    *,
    radiated_power_dbm: float = 24.0,
    base_angles_deg: Optional[tuple[float, float]] = None,
    panel_id: int = 1,
) -> SimpleNamespace:
    """Build a complete boundary RXInfo double.

    ``base_angles_deg`` is (roll, tilt): UEs carry every base angle on
    ``antenna_rotation_angles[0]`` (x/y/z, RADIANS) — no mech_*_deg fields.
    ``panel_id`` is the scene input panel index (``panel_id[0]``), the one
    the core clones a per-UE panel from.
    """
    roll_deg, tilt_deg = base_angles_deg or (0.0, 0.0)
    return SimpleNamespace(
        rx_id=entity_id,
        rx_center=SimpleNamespace(x=1.0, y=2.0, z=3.0),
        panel_id=[panel_id],
        radiated_power_w=_watts_from_dbm(radiated_power_dbm),
        antenna_rotation_angles=[
            SimpleNamespace(x=math.radians(roll_deg), y=math.radians(tilt_deg), z=0.0)
        ],
    )


def test_select_active_timesteps_rejects_out_of_range_axis() -> None:
    """A time_axis past the last row is a contract break, never a silent no-op."""
    series = torch.arange(6.0)
    with pytest.raises(ValueError, match="out of range"):
        select_active_timesteps(series, torch.tensor([2, 7]))
    # An axis as long as the series is still bounds-checked before the
    # covers-every-row no-op.
    with pytest.raises(ValueError, match="out of range"):
        select_active_timesteps(torch.arange(2.0), torch.tensor([1, 2]))
    assert select_active_timesteps(series, torch.tensor([2, 4])).tolist() == [2.0, 4.0]


def test_watts_to_dbm_trims_float_conversion_noise() -> None:
    """Power exported back to prim attrs should not include float noise."""
    watts = _watts_from_dbm(43.0)

    assert _watts_to_dbm(watts) == 43.0


@pytest.mark.parametrize("mhz", [3619.0, 3500.0, 3619.5, 28000.0])
def test_mhz_from_float32_hz_is_the_configured_value(mhz: float) -> None:
    """A float32 Hz frequency exports as the exact MHz it was configured with."""
    float32_hz = float(torch.tensor(mhz * 1.0e6, dtype=torch.float32).item())

    assert _mhz_from_frequency(float32_hz) == mhz


def test_refuse_ue_panel_roll_spread() -> None:
    """Two UEs sharing a panel with different learned rolls are refused, not averaged."""
    with pytest.raises(ValueError, match=r"UE panel 7.*UE 0 10\.0.*UE 1 20\.0"):
        _refuse_ue_panel_roll_spread([(0, 7, 10.0, 0.0, 0.0), (1, 7, 20.0, 0.0, 0.0)])

    # Identical rolls pass, 0 and 360 are the same roll, and UEs on
    # different panels are never compared.
    _refuse_ue_panel_roll_spread([(0, 7, 12.0, 1.0, 2.0), (1, 7, 12.0, 3.0, 4.0)])
    _refuse_ue_panel_roll_spread([(0, 7, 0.0, 0.0, 0.0), (1, 7, 360.0, 0.0, 0.0)])
    _refuse_ue_panel_roll_spread([(0, 7, 10.0, 0.0, 0.0), (1, 8, 20.0, 0.0, 0.0)])


class TestAngleExport:
    """Verify get_calibrated_angle_export_rows output shape and values."""

    def _both_on_result(self) -> SimpleNamespace:
        return _result(
            ru_ids=[0],
            ue_ids=[0],
            ru_panel_ids=[0],
            ue_panel_ids=[0],
            ru_angles=torch.tensor([[[0.1, 0.2, 0.3]]]),
            ue_angles=torch.tensor([[[0.4, 0.5, 0.6]]]),
        )

    def test_returns_none_without_angle_tensors(self) -> None:
        """Verify None return when a required angle tensor is absent."""
        result = _result(ru_ids=[0], ue_ids=[0])
        rows = get_calibrated_angle_export_rows(
            result,
            _calib_params(rus=True, ues=True),
            [_ru_info_record(0)],
            [_ue_info_record(0)],
        )
        assert rows is None

    def test_returns_dict_with_rows(self) -> None:
        """Verify dict with ru/ue rows when angle tensors exist."""
        rows = get_calibrated_angle_export_rows(
            self._both_on_result(),
            _calib_params(rus=True, ues=True),
            [_ru_info_record(0)],
            [_ue_info_record(0)],
            ue_input_mech_tilt_deg={0: 0.0},
        )
        assert rows is not None
        assert len(rows["ru"]) == 1
        assert len(rows["ue"]) == 1

        ru_row = rows["ru"][0]
        assert ru_row[0] == 0
        assert ru_row[1] == 0
        assert abs(ru_row[2] - math.degrees(0.1)) < 1e-4
        assert abs(ru_row[3] - math.degrees(0.2)) < 1e-4
        assert abs(ru_row[4] - math.degrees(0.3)) < 1e-4

        ue_row = rows["ue"][0]
        assert ue_row[0] == 0
        assert abs(ue_row[2] - math.degrees(0.4)) < 1e-4

    def test_ue_export_tilt_is_the_input_roll_adds_base(self) -> None:
        """UE rows: roll = base + learned offset, tilt = the input, azimuth 0.

        The learned UE tilt is a per-sample correction that the GPX export
        carries on the trained samples, so the prim keeps the input
        ``aerial_ue_mech_tilt``: a trackpoint outside the trained window then
        reads back as exactly the input. The RXInfo tilt (input minus the
        route elevation) is not the value to export either.
        """
        rows = get_calibrated_angle_export_rows(
            self._both_on_result(),
            _calib_params(rus=True, ues=True),
            [_ru_info_record(0)],
            [_ue_info_record(0, base_angles_deg=(5.0, 7.0))],
            ue_input_mech_tilt_deg={0: 10.0},
        )
        assert rows is not None
        ue_row = rows["ue"][0]
        assert abs(ue_row[2] - (5.0 + math.degrees(0.4))) < 1e-4
        assert ue_row[3] == pytest.approx(10.0)
        assert ue_row[4] == 0.0

    def test_ru_export_adds_base_orientation(self) -> None:
        """RU rows are absolute: entity base + learned offset, all angles.

        Same regression as the UE case: the raw offset used to be written
        into the absolute aerial_gnb_* fields, dropping the YAML base.
        """
        rows = get_calibrated_angle_export_rows(
            self._both_on_result(),
            _calib_params(rus=True, ues=True),
            [_ru_info_record(0, base_angles_deg=(5.0, 3.0, 280.0))],
            [_ue_info_record(0)],
            ue_input_mech_tilt_deg={0: 0.0},
        )
        assert rows is not None
        ru_row = rows["ru"][0]
        assert abs(ru_row[2] - (5.0 + math.degrees(0.1))) < 1e-4
        assert abs(ru_row[3] - (3.0 + math.degrees(0.2))) < 1e-4
        assert abs(ru_row[4] - (280.0 + math.degrees(0.3))) < 1e-4


class TestBuildCalibratedPrims:
    """Verify build_calibrated_sim_prim_container ids, wraps and metadata."""

    def test_sets_ids_and_panel_refs(self) -> None:
        """Verify calibrated prim IDs and panel pointers match the result."""
        result = _result(
            ru_ids=[7],
            ue_ids=[9],
            ru_panel_ids=[17],
            ue_panel_ids=[19],
            ru_angles=torch.tensor([[[0.1, 0.2, 0.3]]]),
            ue_angles=torch.tensor([[[0.4, 0.5, 0.6]]]),
            ue_num_polz=[2],
        )
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=True, ues=True),
            [_ru_info_record(7)],
            [_ue_info_record(9)],
            [_panel_record(17), _panel_record(19)],
            1.0,
            ue_input_mech_tilt_deg={9: 0.0},
        )

        assert container is not None
        assert isinstance(container, FetcherPrimContainer)
        assert isinstance(container.ru_prims[7], RUPrim)
        assert isinstance(container.ue_prims[9], UEPrim)
        assert isinstance(container.panel_prims[17], PanelPrim)
        assert set(container.ru_prims) == {7}
        assert set(container.ue_prims) == {9}
        assert set(container.panel_prims) == {17, 19}
        assert container.ru_prims[7].id == 7
        assert container.ru_prims[7].aerial_gnb_panel_type == 17
        assert container.ue_prims[9].id == 9
        assert container.ue_prims[9].aerial_ue_panel_type == 19
        # Run-relative, with no folder key: naming the publish location is
        # the seam's job (adapters.prims applies it).
        assert (
            container.ue_prims[9].gpx_config.src
            == "Calibrated/UE_gpx/ue_9_trajectory.gpx"
        )
        assert container.panel_prims[17].id == 17
        assert container.panel_prims[19].id == 19

    def test_calibrated_ru_panel_is_dual_polarized(self) -> None:
        """The learned RU roll adds onto the first port's roll.

        The second port sits a quarter turn on.
        """
        result = _result(
            ru_ids=[7],
            ru_panel_ids=[17],
            ru_angles=torch.tensor([[[math.radians(22.0), 0.0, 0.0]]]),
        )
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=True, ues=False),
            [_ru_info_record(7)],
            [],
            [_panel_record(17, dual_polarized=True)],
            1.0,
        )

        assert container is not None
        panel = container.panel_prims[17]
        assert panel.dual_polarized is True
        assert panel.antenna_roll_angle_first_polz_degree == pytest.approx(22.0)
        assert panel.antenna_roll_angle_second_polz_degree == pytest.approx(112.0)

    def test_passthrough_ru_keeps_the_input_panel(self) -> None:
        """A run that learned no RU value keeps the submitted RU panel.

        The RU prim points at the input panel (scene index 0 is panel 17)
        and no panel is minted: the clone id the core assigned (4) never
        reaches the export.
        """
        result = _result(ru_ids=[7], ru_panel_ids=[4])
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=False, ues=False),
            [_ru_info_record(7, base_angles_deg=(30.0, 0.0, 0.0), panel_id=0)],
            [],
            [_panel_record(17, dual_polarized=False)],
            1.0,
        )

        assert container is not None
        assert container.ru_prims[7].aerial_gnb_panel_type == 17
        assert container.panel_prims == {}

    def test_dual_pol_ru_panel_keeps_its_own_port_separation(self) -> None:
        """A dual-polarized RU whose ports sit 60 degrees apart keeps that spacing.

        The learned roll moves both ports; an uncalibrated RU keeps the
        submitted panel, which carries the two rolls it was simulated with.
        """
        ru_info = _ru_info_record(7, base_angles_deg=(0.0, 0.0, 0.0))
        ru_info.dual_polarized_antenna = True
        ru_info.antenna_rotation_angles.append(
            SimpleNamespace(x=math.radians(60.0), y=0.0, z=0.0)
        )
        panels = [_panel_record(17, dual_polarized=True)]

        calibrated = build_calibrated_sim_prim_container(
            _result(
                ru_ids=[7],
                ru_panel_ids=[17],
                ru_angles=torch.tensor([[[math.radians(22.0), 0.0, 0.0]]]),
            ),
            _calib_params(rus=True, ues=False),
            [ru_info],
            [],
            panels,
            1.0,
        )
        passthrough = build_calibrated_sim_prim_container(
            _result(ru_ids=[7], ru_panel_ids=[17]),
            _calib_params(rus=False, ues=False),
            [ru_info],
            [],
            panels,
            1.0,
        )

        assert calibrated is not None and passthrough is not None
        panel = calibrated.panel_prims[17]
        assert panel.antenna_roll_angle_first_polz_degree == pytest.approx(22.0)
        assert panel.antenna_roll_angle_second_polz_degree == pytest.approx(82.0)
        assert passthrough.ru_prims[7].aerial_gnb_panel_type == 17
        assert passthrough.panel_prims == {}

    def test_calibrated_ru_prim_wraps_mechanical_angles_for_output(self) -> None:
        """Output RU prims wrap tilt and azimuth into the schema's [0, 360).

        A negative tilt is an uptilt: it wraps to the same orientation, it is
        never folded onto a downtilt of the same size.
        """
        result = _result(
            ru_ids=[7],
            ru_panel_ids=[17],
            ru_angles=torch.tensor([[[0.0, math.radians(-1.0), math.radians(-0.25)]]]),
        )
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=True, ues=False),
            [_ru_info_record(7)],
            [],
            [_panel_record(17)],
            1.0,
        )

        assert container is not None
        ru = container.ru_prims[7]
        assert ru.aerial_gnb_mech_tilt == pytest.approx(359.0)
        assert ru.aerial_gnb_mech_azimuth == pytest.approx(359.75)

    def test_passthrough_ru_keeps_an_uptilt(self) -> None:
        """An uncalibrated RU configured at 350 degrees tilt exports 350."""
        result = _result(ru_ids=[7], ru_panel_ids=[17])
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=False, ues=False),
            [_ru_info_record(7, base_angles_deg=(0.0, 350.0, 0.0))],
            [],
            [_panel_record(17)],
            1.0,
        )

        assert container is not None
        assert container.ru_prims[7].aerial_gnb_mech_tilt == pytest.approx(350.0)

    def test_single_pol_ue_panel_roll_does_not_emit_second_pol_offset(self) -> None:
        """Single-pol UE panel roll should not synthesize an orthogonal roll."""
        result = _result(
            ue_ids=[9],
            ue_panel_ids=[19],
            ue_angles=torch.tensor([[[math.radians(45.0), 0.0, 0.0]]]),
            ue_num_polz=[1],
        )
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=False, ues=True),
            [],
            [_ue_info_record(9)],
            [_panel_record(19, dual_polarized=False)],
            1.0,
            ue_input_mech_tilt_deg={9: 0.0},
        )

        assert container is not None
        panel = container.panel_prims[19]
        assert panel.dual_polarized is False
        assert panel.antenna_roll_angle_first_polz_degree == pytest.approx(45.0)
        assert panel.antenna_roll_angle_second_polz_degree == pytest.approx(45.0)

    def test_passthrough_inactive_ru_target(self) -> None:
        """An inactive RUs target still exports RU prims as passthrough, alongside calibrated UEs.

        get_calibrated_angle_export_rows returns original YAML values for an
        inactive target (pure passthrough) rather than omitting it, and
        build_calibrated_sim_prim_container emits every row it receives
        unconditionally -- so an inactive RU target still contributes its
        base (uncalibrated) angles and its input panel id, not an empty
        dict. Only the calibrated UE mints a panel.
        """
        result = _result(
            ru_ids=[7],
            ue_ids=[9],
            ru_panel_ids=[17],
            ue_panel_ids=[19],
            ue_angles=torch.tensor([[[0.4, 0.5, 0.6]]]),
            ue_num_polz=[2],
            active_groups=["ue_angles"],
        )
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=False, ues=True),
            [_ru_info_record(7, panel_id=0)],
            [_ue_info_record(9)],
            [_panel_record(17), _panel_record(19)],
            1.0,
            ue_input_mech_tilt_deg={9: 0.0},
        )

        assert container is not None
        assert set(container.ru_prims) == {7}
        assert container.ru_prims[7].aerial_gnb_panel_type == 17
        assert set(container.ue_prims) == {9}
        assert set(container.panel_prims) == {19}

    def test_passthrough_inactive_ue_target(self) -> None:
        """An inactive UEs target still exports UE prims as passthrough, alongside calibrated RUs.

        Mirrors test_passthrough_inactive_ru_target for the UE side.
        """
        result = _result(
            ru_ids=[7],
            ue_ids=[9],
            ru_panel_ids=[17],
            ue_panel_ids=[19],
            ru_angles=torch.tensor([[[0.1, 0.2, 0.3]]]),
        )
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=True, ues=False),
            [_ru_info_record(7)],
            [_ue_info_record(9)],
            [_panel_record(17), _panel_record(19)],
            1.0,
            ue_input_mech_tilt_deg={9: 0.0},
        )

        assert container is not None
        assert set(container.ru_prims) == {7}
        assert set(container.ue_prims) == {9}
        # A passthrough UE keeps its input panel, which the submitted scene
        # already carries, so no UE panel is minted. Scene index 1 is 19.
        assert set(container.panel_prims) == {17}
        assert container.ue_prims[9].aerial_ue_panel_type == 19
        # No GPX is exported for an inactive UEs target, so the prim carries
        # no calibrated trajectory path and the merge keeps the input one.
        assert container.ue_prims[9].gpx_config.src == ""

    def test_passthrough_ue_exports_the_input_mech_tilt(self) -> None:
        """An uncalibrated UE exports its input tilt, not the runtime tilt.

        The RXInfo tilt is the input tilt minus the trajectory elevation;
        writing it back makes a re-run subtract the elevation a second time.
        """
        result = _result(ue_ids=[9], ue_panel_ids=[19])
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=False, ues=False),
            [],
            [_ue_info_record(9, base_angles_deg=(0.0, -1.5), panel_id=0)],
            [_panel_record(19)],
            1.0,
            ue_input_mech_tilt_deg={9: 2.0},
        )

        assert container is not None
        assert container.ue_prims[9].aerial_ue_mech_tilt == 2.0

    @pytest.mark.parametrize(
        ("input_tilt_deg", "exported_tilt_deg"),
        [(350.0, 350.0), (-10.0, 350.0), (200.0, 200.0)],
    )
    def test_ue_prim_tilt_wraps_the_input_into_0_360(
        self, input_tilt_deg: float, exported_tilt_deg: float
    ) -> None:
        """The UE prim tilt is the input wrapped into [0, 360), never folded.

        A 350 degree (or -10 degree) uptilt stays an uptilt; a fold onto
        [0, 180] would export it as a 10 degree downtilt.
        """
        result = _result(ue_ids=[9], ue_panel_ids=[19])
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=False, ues=False),
            [],
            [_ue_info_record(9, panel_id=0)],
            [_panel_record(19)],
            1.0,
            ue_input_mech_tilt_deg={9: input_tilt_deg},
        )

        assert container is not None
        assert container.ue_prims[9].aerial_ue_mech_tilt == pytest.approx(
            exported_tilt_deg
        )

    def test_passthrough_ue_exports_the_input_panel_id(self) -> None:
        """An uncalibrated UE exports the id of its input panel.

        RXInfo.panel_id is the panel's index in the scene panel list (sorted
        by id, named panel_<id>), not the id the SimConfig field takes.
        """
        result = _result(ue_ids=[9], ue_panel_ids=[3])
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=False, ues=False),
            [],
            [_ue_info_record(9, panel_id=0)],
            [_panel_record(1), _panel_record(2)],
            1.0,
            ue_input_mech_tilt_deg={9: 0.0},
        )

        assert container is not None
        assert container.ue_prims[9].aerial_ue_panel_type == 1

    def test_materials_only_keeps_one_input_panel_for_all_ues(self) -> None:
        """Inactive UEs target: every UE keeps the shared input panel id.

        The simulation refuses a scene whose UEs carry different panel
        types, so the per-UE clone ids minted by the core must not leak
        into a passthrough export.
        """
        result = _result(
            ue_ids=[1, 2],
            ue_panel_ids=[3, 4],
            ue_num_polz=[1, 1],
        )
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=False, ues=False, Materials=True),
            [],
            [_ue_info_record(1, panel_id=0), _ue_info_record(2, panel_id=0)],
            [_panel_record(1)],
            1.0,
            ue_input_mech_tilt_deg={1: 0.0, 2: 0.0},
        )

        assert container is not None
        assert container.ue_prims[1].aerial_ue_panel_type == 1
        assert container.ue_prims[2].aerial_ue_panel_type == 1
        assert container.panel_prims == {}

    def test_indoor_dropped_ue_is_exported_as_its_input(self) -> None:
        """Active UEs target, one UE in indoor_ue_ids: that UE is passthrough.

        UE 2 lost every link to the indoor filter: its prim keeps the input
        roll, tilt and panel (the scene panel at its input index) and mints
        no clone, while UE 1 exports its learned roll on its clone panel.
        """
        result = _result(
            ue_ids=[1, 2],
            ue_panel_ids=[3, 4],
            ue_angles=torch.tensor(
                [
                    [[math.radians(10.0), math.radians(1.0), 0.0]],
                    [[math.radians(20.0), math.radians(2.0), 0.0]],
                ]
            ),
            ue_num_polz=[1, 1],
            indoor_ue_ids=[2],
        )
        ue_infos = [
            _ue_info_record(1, base_angles_deg=(2.0, 0.0), panel_id=1),
            _ue_info_record(2, base_angles_deg=(3.0, 0.0), panel_id=1),
        ]
        rows = get_calibrated_angle_export_rows(
            result,
            _calib_params(rus=False, ues=True),
            [],
            ue_infos,
            ue_input_mech_tilt_deg={1: 5.0, 2: 7.0},
        )
        assert rows is not None
        assert rows["ue"][0] == pytest.approx((1, 3, 12.0, 5.0, 0.0))
        assert rows["ue"][1] == pytest.approx((2, 1, 3.0, 7.0, 0.0))

        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=False, ues=True),
            [],
            ue_infos,
            [
                _panel_record(1),
                _panel_record(9, dual_polarized=False),
                _panel_record(3, dual_polarized=False),
            ],
            1.0,
            ue_input_mech_tilt_deg={1: 5.0, 2: 7.0},
        )
        assert container is not None
        assert container.ue_prims[1].aerial_ue_panel_type == 3
        assert container.ue_prims[1].aerial_ue_mech_tilt == pytest.approx(5.0)
        assert container.ue_prims[2].aerial_ue_panel_type == 9
        assert container.ue_prims[2].aerial_ue_mech_tilt == pytest.approx(7.0)
        assert set(container.panel_prims) == {3}
        assert container.panel_prims[
            3
        ].antenna_roll_angle_first_polz_degree == pytest.approx(12.0)

    def test_ue_trained_ues_sharing_input_panel_share_one_calibrated_panel(
        self,
    ) -> None:
        """Active UEs target: one calibrated panel per input panel, not per UE.

        Both UEs get the first clone id minted for their input panel and the
        shared panel carries the one roll the forward learned for that panel.
        """

        def _build(
            roll_1_deg: float, roll_2_deg: float
        ) -> Optional[FetcherPrimContainer]:
            result = _result(
                ue_ids=[1, 2],
                ue_panel_ids=[3, 4],
                ue_angles=torch.tensor(
                    [
                        [[math.radians(roll_1_deg), 0.0, 0.0]],
                        [[math.radians(roll_2_deg), 0.0, 0.0]],
                    ]
                ),
                ue_num_polz=[1, 1],
            )
            return build_calibrated_sim_prim_container(
                result,
                _calib_params(rus=False, ues=True),
                [],
                [_ue_info_record(1, panel_id=1), _ue_info_record(2, panel_id=1)],
                [_panel_record(1), _panel_record(3, dual_polarized=False)],
                1.0,
                ue_input_mech_tilt_deg={1: 0.0, 2: 0.0},
            )

        container = _build(10.0, 10.0)
        assert container is not None
        assert container.ue_prims[1].aerial_ue_panel_type == 3
        assert container.ue_prims[2].aerial_ue_panel_type == 3
        assert set(container.panel_prims) == {3}
        panel = container.panel_prims[3]
        assert panel.antenna_roll_angle_first_polz_degree == pytest.approx(10.0)

        # Two rolls on one input panel cannot come out of the forward: refused.
        with pytest.raises(ValueError, match="UE panel 3"):
            _build(10.0, 20.0)

    def test_ru_beams_only_still_exports_passthrough_angles(self) -> None:
        """A lone RUsBeams target leaves RU/UE angles uncalibrated but still exported.

        Neither RUs nor UEs is active, so both sides are passthrough --
        the same unconditional-export contract as the two tests above,
        just with both targets off at once instead of one. The beams are an
        RU value, so the RU panel is minted.
        """
        result = _result(
            ru_ids=[7],
            ue_ids=[9],
            ru_panel_ids=[17],
            ue_panel_ids=[19],
            active_groups=["ru_beams"],
        )
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=False, ues=False, RUsBeams=True),
            [_ru_info_record(7)],
            [_ue_info_record(9)],
            [_panel_record(17), _panel_record(19)],
            1.0,
            ue_input_mech_tilt_deg={9: 0.0},
        )

        assert container is not None
        assert set(container.ru_prims) == {7}
        assert set(container.ue_prims) == {9}
        assert set(container.panel_prims) == {17}
        assert container.ue_prims[9].aerial_ue_panel_type == 19

    def test_preserves_input_ru_and_panel_fields(self) -> None:
        """Learned RU angles must overlay input RU and panel metadata."""
        result = _result(
            ru_ids=[7],
            ru_panel_ids=[17],
            ru_angles=torch.tensor(
                [[[math.radians(22.0), math.radians(5.0), math.radians(195.0)]]]
            ),
        )
        input_panel = SimpleNamespace(
            panel_name="panel_17",
            antenna_names=["custom_ru_element"],
            frequencies=[3.7e9],
            thetas=[0.1, 0.2],
            phis=[0.3],
            reference_freq=3.7e9,
            dual_polarized=False,
            num_loc_antenna_horz=4,
            num_loc_antenna_vert=2,
            antenna_spacing_horz=5.2,
            antenna_spacing_vert=5.3,
            antenna_roll_angle_first_polz=math.radians(11.0),
            antenna_roll_angle_second_polz=math.radians(22.0),
        )
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=True, ues=False),
            [_ru_info_record(7, height=3.25)],
            [],
            [input_panel],
            1.0,
        )

        assert container is not None
        ru = container.ru_prims[7]
        assert ru.positions_cartesian[0] is not None
        assert ru.positions_cartesian[0].x == pytest.approx(10.0)
        assert ru.positions_cartesian[0].y == pytest.approx(20.0)
        assert ru.positions_cartesian[0].z == pytest.approx(28.375)
        assert ru.aerial_gnb_radiated_power == pytest.approx(41.0)
        assert ru.aerial_gnb_carrier_freq == pytest.approx(3700.0)
        # Calibration models the height once; the prim schema's three height
        # fields are the adapter's concern.
        assert ru.height_m == pytest.approx(3.25)
        assert ru.aerial_gnb_mech_tilt == pytest.approx(5.0)
        assert ru.aerial_gnb_mech_azimuth == pytest.approx(195.0)

        panel = container.panel_prims[17]
        assert panel.antenna_names == ["custom_ru_element"]
        assert panel.dual_polarized is False
        assert panel.reference_freq_mhz == pytest.approx(3700.0)
        assert panel.frequencies == [3700.0]
        assert panel.antenna_spacing_horz_mm == pytest.approx(52.0)
        assert panel.antenna_spacing_vert_mm == pytest.approx(53.0)
        assert panel.num_loc_antenna_horz == 4
        assert panel.num_loc_antenna_vert == 2
        assert panel.thetas == [0.1, 0.2]
        assert panel.phis == [0.3]
        assert panel.antenna_roll_angle_first_polz_degree == pytest.approx(22.0)
        assert panel.antenna_roll_angle_second_polz_degree == pytest.approx(112.0)

    def test_calibrated_ru_position_uses_base_not_antenna_center(self) -> None:
        """RU output position subtracts half gNB height from TX center."""
        result = _result(
            ru_ids=[7],
            ru_panel_ids=[17],
            ru_angles=torch.tensor([[[0.0, 0.0, 0.0]]]),
        )
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=True, ues=False),
            [
                _ru_info_record(
                    7,
                    height=1.5,
                    tx_center=SimpleNamespace(x=10.0, y=20.0, z=3350.0),
                )
            ],
            [],
            [_panel_record(17)],
            0.009999999776482582,
        )

        assert container is not None
        position = container.ru_prims[7].positions_cartesian[0]
        assert position is not None
        assert position.z == 3275.0

    def test_preserves_input_ue_and_panel_fields(self) -> None:
        """Learned UE angles must overlay input UE and panel metadata."""
        result = _result(
            ue_ids=[9],
            ue_panel_ids=[19],
            ue_angles=torch.tensor([[[math.radians(12.0), math.radians(33.0), 0.0]]]),
            ue_num_polz=[2],
        )
        input_panel = SimpleNamespace(
            panel_name="panel_19",
            antenna_names=["custom_ue_element"],
            frequencies=[3.65e9],
            thetas=[0.4],
            phis=[0.5, 0.6],
            reference_freq=3.65e9,
            dual_polarized=True,
            num_loc_antenna_horz=2,
            num_loc_antenna_vert=3,
            antenna_spacing_horz=4.2,
            antenna_spacing_vert=4.3,
            antenna_roll_angle_first_polz=math.radians(7.0),
            antenna_roll_angle_second_polz=math.radians(97.0),
        )
        container = build_calibrated_sim_prim_container(
            result,
            _calib_params(rus=False, ues=True),
            [],
            [_ue_info_record(9)],
            [input_panel],
            1.0,
            ue_input_mech_tilt_deg={9: 33.0},
        )

        assert container is not None
        ue = container.ue_prims[9]
        assert ue.aerial_ue_panel_type == 19
        assert ue.aerial_ue_initial_mech_azimuth == pytest.approx(0.0)
        assert ue.aerial_ue_mech_tilt == pytest.approx(33.0)

        panel = container.panel_prims[19]
        assert panel.antenna_names == ["custom_ue_element"]
        assert panel.dual_polarized is True
        assert panel.reference_freq_mhz == pytest.approx(3650.0)
        assert panel.frequencies == [3650.0]
        assert panel.antenna_spacing_horz_mm == pytest.approx(42.0)
        assert panel.antenna_spacing_vert_mm == pytest.approx(43.0)
        assert panel.num_loc_antenna_horz == 2
        assert panel.num_loc_antenna_vert == 3
        assert panel.thetas == [0.4]
        assert panel.phis == [0.5, 0.6]
        assert panel.antenna_roll_angle_first_polz_degree == pytest.approx(12.0)
        assert panel.antenna_roll_angle_second_polz_degree == pytest.approx(102.0)


def test_materials_only_run_keeps_the_submitted_ru_panels() -> None:
    """A Materials-only run leaves the RU panels of the calibrated config as submitted.

    Two RUs on panel 2 get the clone ids 4 and 5 from the core. No RU value
    was learned, so no panel is minted and the calibrated config keeps
    Panels.add [1, 2] and the submitted RU panel types.
    """
    result = _result(
        ru_ids=[1, 2],
        ru_panel_ids=[4, 5],
        active_groups=["material_lambertian"],
    )
    container = build_calibrated_sim_prim_container(
        result,
        _calib_params(rus=False, ues=False, Materials=True, RUsBeams=False),
        [_ru_info_record(1, panel_id=1), _ru_info_record(2, panel_id=1)],
        [],
        [_panel_record(1), _panel_record(2)],
        1.0,
    )
    assert container is not None
    assert container.panel_prims == {}

    submitted = make_submitted_config()
    submitted.sim.RUs.add = [
        AddNode(id=ru_id, position=Position(pos={"lat": 35.0, "lon": 139.0}))
        for ru_id in (1, 2)
    ]
    submitted.sim.RUs.update = [
        UpdateAttrGroup(ids=[ru_id], attributes={"aerial_gnb_panel_type": 2})
        for ru_id in (1, 2)
    ]
    submitted.sim.Panels.add = [AddPanel(id=1), AddPanel(id=2)]

    merged = build_calibrated_sim_config(make_start_sim_result(), submitted, container)

    assert isinstance(merged, Success)
    assert [panel.id for panel in merged.value.sim.Panels.add] == [1, 2]
    assert [g.ids for g in merged.value.sim.RUs.update] == [[1], [2]]
    for group in merged.value.sim.RUs.update:
        assert group.attributes["aerial_gnb_panel_type"] == 2
