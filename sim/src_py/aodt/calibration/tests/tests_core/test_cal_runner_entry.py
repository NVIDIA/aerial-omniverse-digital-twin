# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cal_runner around the native entry: input assembly and failure mapping.

The entry (``run_calibration_pipeline``) owns tracing and the native
pipeline; cal_runner parses the measurement CSVs, validates the launch
context, seeds the RNGs and resolves the device. These tests pin what stays
on the cal_runner side: the pre-entry checks and the mapping of the two
seam-side failures onto the progress events those stages always reported.
The entry itself is replaced by a stub; nothing native runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, NoReturn, Tuple, cast

import numpy as np
import pytest
import torch

from aodt.calibration import cal_manager, cal_runner
from aodt.calibration import (  # type: ignore[attr-defined]
    CalibrationTraceError,
    ControlOutput,
    DebugOutput,
    Diagnostics,
    RsrpSeries,
    UeBaselineAngles,
)
from aodt.calibration.adapters.output_debug import build_debug_output_writer
from aodt.calibration.cal_runner import CalibrationProgressEvent
from aodt.calibration.cal_records import CalibrationParams
from aodt.calibration.models import MeasurementLink
from aodt.utils.return_wrapper import Success

Entry = Callable[..., object]  # type: ignore[explicit-any]


def _soc(
    rays_k: int | None = 500,
    geometry_info: object = SimpleNamespace(meters_per_unit=1.0),
) -> SimpleNamespace:
    rt_config = SimpleNamespace(num_rays_in_thousands=rays_k)
    ssr = SimpleNamespace(
        list_of_hashes=np.array([1], dtype=np.int64),
        geometry_info=geometry_info,
        rt_config=rt_config,
        ru_infos=[object()],
        ue_infos=[object()],
    )
    return SimpleNamespace(
        start_sim_result=ssr,
        mobility_state=SimpleNamespace(mobility_users=[]),
        simulation_state=object(),
        cal_config=SimpleNamespace(
            coordinate_transformer=None, measurements=[], ue_gpx_times={}
        ),
    )


def _install_input_stubs(monkeypatch: pytest.MonkeyPatch) -> CalibrationParams:
    calib_params = CalibrationParams(
        time_axis=range(2, 8, 2),
        num_gpus=1,
    )
    monkeypatch.setattr(
        cal_runner,
        "get_params_for_calibration",
        lambda **_: (calib_params, [], [], object()),
    )
    monkeypatch.setattr(cal_runner, "build_scatterer_steps", lambda *_: [])
    monkeypatch.setattr(cal_runner, "car_grid_error", lambda *_: "")
    monkeypatch.setattr(cal_runner, "check_scene_config", lambda *_: None)
    # Runtime setup touches the process and the GPUs; these tests run on hosts
    # with neither, so the seam's four calls are stubbed out.
    monkeypatch.setattr(cal_runner, "validate_gpu_launch", lambda _: True)
    monkeypatch.setattr(cal_runner, "set_deterministic_seeds", lambda _: None)
    monkeypatch.setattr(cal_runner, "device_selection", lambda _: "cuda:0")
    monkeypatch.setattr(cal_runner, "log_calibration_recap", lambda *_: None)
    monkeypatch.setattr(
        cal_runner,
        "to_antenna_and_geometry_inputs",
        lambda *_: SimpleNamespace(
            panels=[],
            patterns=[],
            ru_infos=[],
            ue_infos=[],
            hashes_per_prim=object(),
            scatterer_timeline=[],
        ),
    )
    return calib_params


def _two_sample_gpx() -> UeBaselineAngles:
    """Return a two-sample GPX trajectory for UE 1."""
    return UeBaselineAngles(angles={1: [[0.0, 0.0, 0.0]] * 2})


def _events(soc: SimpleNamespace) -> List[CalibrationProgressEvent]:
    return list(cal_runner.run_calibration_progress_steps(soc))  # type: ignore[arg-type]


def _install_entry(monkeypatch: pytest.MonkeyPatch, entry: Entry) -> None:
    monkeypatch.setattr(cal_runner, "run_calibration_pipeline", entry)


def test_missing_launch_ray_count_stops_before_the_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launch-ray check is cal_runner's; the entry is never reached."""
    _install_input_stubs(monkeypatch)
    calls: List[int] = []
    _install_entry(monkeypatch, lambda *a, **k: calls.append(1))

    events = _events(_soc(rays_k=None))

    assert events[-1].stage == "error"
    assert events[-1].percent_complete == 10.0
    assert events[-1].message == "Missing sim launch-ray count (Scenario sim:em:rays)"
    assert not calls


def test_an_early_error_removes_the_minted_staging_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that stops before publishing leaves no mkdtemp folder behind."""
    calib_params = _install_input_stubs(monkeypatch)
    minted: List[str] = []

    def mint(
        **_: object,
    ) -> Tuple[CalibrationParams, List[object], List[object], object]:
        s3_params = SimpleNamespace(
            export=SimpleNamespace(
                calibration_s3_config=object(), local_staging_dir=""
            ),
        )
        minted.append(
            cal_manager._make_run_output_dir(  # pylint: disable=protected-access
                cast(CalibrationParams, s3_params)
            )
        )
        return calib_params, [], [], object()

    monkeypatch.setattr(cal_runner, "get_params_for_calibration", mint)

    # Stop consuming at the error event, as the DT server does.
    steps = cal_runner.run_calibration_progress_steps(
        _soc(rays_k=None)  # type: ignore[arg-type]
    )
    for event in steps:
        if event.stage == "error":
            break
    steps.close()

    assert minted
    assert not Path(minted[0]).exists()


def test_trace_error_maps_to_the_trace_stage_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Map CalibrationTraceError onto the 15% 'Failed to trace raypaths' event."""
    _install_input_stubs(monkeypatch)

    def entry(*_a: object, **_k: object) -> NoReturn:
        raise CalibrationTraceError("traceRayBulk failed with -1")

    _install_entry(monkeypatch, entry)
    events = _events(_soc())

    assert [e.stage for e in events][-2:] == ["running", "error"]
    assert events[-1].percent_complete == 15.0
    assert events[-1].message == "Failed to trace raypaths / build the ray bulk"


def test_launch_error_maps_to_the_launch_stage_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Map a refused launch context onto the 20% event, before the entry."""
    _install_input_stubs(monkeypatch)
    monkeypatch.setattr(cal_runner, "validate_gpu_launch", lambda _: False)
    calls: List[int] = []
    _install_entry(monkeypatch, lambda *a, **k: calls.append(1))
    events = _events(_soc())
    assert not calls

    assert events[-1].stage == "error"
    assert events[-1].percent_complete == 20.0
    assert events[-1].message == "Invalid GPU launch context for calibration"


@pytest.mark.parametrize("refusal", ["gpu", "scene", "rays"])
def test_config_refusals_run_before_car_generation(
    monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    """A refused launch context, scene config or ray count generates no cars."""
    _install_input_stubs(monkeypatch)
    cars: List[int] = []

    def generate_cars(*_: object) -> List[int]:
        cars.append(1)
        return []

    monkeypatch.setattr(cal_runner, "build_scatterer_steps", generate_cars)
    if refusal == "gpu":
        monkeypatch.setattr(cal_runner, "validate_gpu_launch", lambda _: False)

    def refuse(*_: object) -> None:
        raise ValueError("cal: fast mode")

    if refusal == "scene":
        monkeypatch.setattr(cal_runner, "check_scene_config", refuse)
    _install_entry(monkeypatch, lambda *a, **k: None)

    events = _events(_soc(rays_k=0 if refusal == "rays" else 500))

    assert events[-1].stage == "error"
    assert not cars


def test_other_entry_exceptions_propagate_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measurement-parsing and ValueError failures are not swallowed."""
    _install_input_stubs(monkeypatch)

    def entry(*_a: object, **_k: object) -> NoReturn:
        raise ValueError("measurement csv malformed")

    _install_entry(monkeypatch, entry)
    with pytest.raises(ValueError, match="measurement csv malformed"):
        _events(_soc())


def test_entry_receives_the_pre_trace_inputs_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No ray object crosses: the entry gets GeometryInfo / RTConfig, not rays."""
    calib_params = _install_input_stubs(monkeypatch)
    seen: Dict[str, Tuple[object, ...] | Dict[str, object]] = {}

    def entry(*args: object, **kwargs: object) -> NoReturn:
        seen["args"] = args
        seen["kwargs"] = kwargs
        raise CalibrationTraceError("stop here")

    _install_entry(monkeypatch, entry)
    soc = _soc(rays_k=500)
    _events(soc)

    args, kwargs = seen["args"], seen["kwargs"]
    assert isinstance(args, tuple) and isinstance(kwargs, dict)
    # facts, measurements, panels, patterns, ru_infos, ue_infos, hashes_per_prim,
    # scatterer_timeline, geometry_info, antenna_info, rt_config
    assert len(args) == 11
    assert args[0] is calib_params.native
    assert args[8] is soc.start_sim_result.geometry_info
    rt_config = soc.start_sim_result.rt_config
    assert args[10] is rt_config
    assert isinstance(rt_config, SimpleNamespace)
    assert rt_config.num_rays_in_thousands == 500
    assert set(kwargs) == {"time_start", "time_stop", "time_step", "device"}
    assert kwargs["device"] == "cuda:0"
    assert (kwargs["time_start"], kwargs["time_stop"], kwargs["time_step"]) == (2, 7, 2)
    assert all(type(a).__name__ != "RayBulk" for a in args)


def test_entry_receives_measurements_mapped_to_codebook_slots(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With an ingested codebook the entry gets slots, not campaign beam ids."""
    calib_params = _install_input_stubs(monkeypatch)
    calib_params.native.locked_codebook = torch.ones((2, 4), dtype=torch.complex64)
    calib_params.locked_beam_id_to_slot = {7: 0, 3: 1}
    calib_params.native.ue_baseline_angles = _two_sample_gpx()
    calib_params.time_axis = range(2)
    measurement_file = tmp_path / "ru1.csv"
    measurement_file.write_text(
        "time,Power_PCI_1,beam_idx_PCI_1\n0,-70.0,3\n1,-71.0,7\n", encoding="utf-8"
    )
    seen: Dict[str, object] = {}

    def entry(*args: object, **_kwargs: object) -> NoReturn:
        seen["measurements"] = args[1]
        raise CalibrationTraceError("stop here")

    _install_entry(monkeypatch, entry)
    soc = _soc()
    soc.cal_config.measurements = [
        MeasurementLink(ru_id=1, ue_id=1, measurement_file=str(measurement_file))
    ]
    _events(soc)

    measured = cast(Any, seen["measurements"])  # type: ignore[explicit-any]
    assert list(measured.links[0].beam_idx) == [1, 0]
    assert measured.num_beam_slots == 2


def test_measured_ue_without_gpx_stops_before_the_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No GPX trajectories while measurements exist is a [STATIC_UE] error."""
    _install_input_stubs(monkeypatch)
    calls: List[int] = []
    _install_entry(monkeypatch, lambda *a, **k: calls.append(1))
    measurement_file = tmp_path / "ru1.csv"
    measurement_file.write_text("time,Power_PCI_1\n0,-70.0\n", encoding="utf-8")
    soc = _soc()
    soc.cal_config.measurements = [
        MeasurementLink(ru_id=1, ue_id=1, measurement_file=str(measurement_file))
    ]

    events = _events(soc)

    assert events[-1].stage == "error"
    assert "[STATIC_UE] UE=1 has no trajectory samples" in events[-1].message
    assert not calls


@pytest.mark.parametrize(
    "locked,csv_ids,slots",
    [(False, [30, 50], [0, 1]), (True, [3, 7], [1, 0])],
    ids=["learned", "ingested"],
)
def test_debug_rsrp_json_names_beams_by_campaign_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    locked: bool,
    csv_ids: List[int],
    slots: List[int],
) -> None:
    """The core reports slots, the debug JSON carries the measurement files' ids."""
    calib_params = _install_input_stubs(monkeypatch)
    calib_params.export.local_staging_dir = str(tmp_path)
    calib_params.export.debug_output_writer = build_debug_output_writer(calib_params)
    if locked:
        calib_params.native.locked_codebook = torch.ones((2, 4), dtype=torch.complex64)
        calib_params.locked_beam_id_to_slot = {7: 0, 3: 1}
    calib_params.native.ue_baseline_angles = _two_sample_gpx()
    calib_params.time_axis = range(2)
    measurement_file = tmp_path / "ru1.csv"
    measurement_file.write_text(
        "time,Power_PCI_1,beam_idx_PCI_1\n"
        f"0,-70.0,{csv_ids[0]}\n1,-71.0,{csv_ids[1]}\n",
        encoding="utf-8",
    )
    series = RsrpSeries(1, 1, 0, [0, 1], [-70.0, -71.0], [-70.5, -71.5], slots)
    record = SimpleNamespace(
        debug=DebugOutput(Diagnostics([series])),
        control=ControlOutput(0, None, [], True, 1),
    )
    _install_entry(
        monkeypatch,
        lambda *_a, **_kw: SimpleNamespace(
            status=1, loss=None, forward_seconds=0.0, result=None, records=[record]
        ),
    )
    soc = _soc()
    soc.cal_config.measurements = [
        MeasurementLink(ru_id=1, ue_id=1, measurement_file=str(measurement_file))
    ]
    _events(soc)

    document = json.loads(
        (tmp_path / "timeseries" / "rsrp_vs_time_data.json").read_text(encoding="utf-8")
    )
    (entry,) = document["rsrp_data"].values()
    assert entry["beam_indices"] == csv_ids


def test_success_reports_native_loss_and_forward_time(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Expose native loss and timing in the completion log and progress event."""
    _install_input_stubs(monkeypatch)
    _install_entry(
        monkeypatch,
        lambda *_a, **_kw: SimpleNamespace(
            status=0,
            loss=0.125,
            forward_seconds=0.25,
            result=SimpleNamespace(active_groups=()),
            records=[],
        ),
    )
    # The subject is the completion log, not output assembly: the result is
    # always present now, so stub what it feeds instead of passing None.
    monkeypatch.setattr(
        cal_runner, "collect_calibration_outputs", lambda *_, **__: None
    )
    monkeypatch.setattr(
        cal_runner, "build_calibrated_sim_prim_container", lambda *_: object()
    )
    monkeypatch.setattr(cal_runner, "write_calibration_outputs", lambda *_: None)
    monkeypatch.setattr(cal_runner, "finalize_calibration", lambda *_: Success(None))
    with caplog.at_level("INFO"):
        events = _events(_soc())
    assert [e.stage for e in events] == ["started", "running", "completed"]
    assert events[-1].success
    assert "forward=0.2500s" in events[-1].message
    assert "Forward: 0.250000s | Loss: 0.125000000000" in caplog.text


def test_db_section_warns_it_is_not_a_calibration_input(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Validation tells the user result-table export settings are ignored."""
    with caplog.at_level("WARNING"):
        # pylint: disable-next=protected-access
        result = cal_runner._validate_calibration_container(_soc())  # type: ignore[arg-type]

    assert result == 0
    assert "No simulation result tables are exported to S3 in this run" in caplog.text
