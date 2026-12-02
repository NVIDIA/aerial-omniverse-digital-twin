# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the ``cal:`` YAML → calibration config record adapters."""

from copy import deepcopy
from operator import eq

import pytest
from omegaconf import MISSING, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from aodt.calibration.adapters.export import to_s3_access
from aodt.database.parquet_config import IcebergConfig, ParquetExportConfig, S3Config
from aodt.calibration.adapters.config import (
    to_cal_output_target,
    to_cal_targets,
    to_cal_timeline,
    to_time_axis,
)
from aodt.calibration.models import (
    MeasurementLink,
    SimConfigCalibration,
    _SimConfigCalibrationYaml,
    _calibration_from_yaml,
)
from aodt.calibration import (  # type: ignore[attr-defined]
    CalOutputTarget,
    CalTargets,
    CalTimeline,
)
from aodt.calibration import CalibrationParamFacts  # type: ignore[attr-defined]
from aodt.calibration.cal_records import CalibrationParams, CalibrationExportSettings


def _native_object(config: object) -> SimConfigCalibration:
    return _calibration_from_yaml(OmegaConf.to_object(config))


def test_yaml_round_trip_keeps_native_facts_out_of_the_yaml() -> None:
    """The native facts record is not a YAML field and survives a round trip."""
    config = {"output": {"folder_key": "runs/test"}}
    cfg = _native_object(
        OmegaConf.merge(OmegaConf.structured(_SimConfigCalibrationYaml), config)
    )
    assert isinstance(cfg.native, CalibrationParamFacts)
    serialized = cfg.to_yaml_dict()
    assert "native" not in serialized
    assert "epochs" not in serialized
    restored = _native_object(
        OmegaConf.merge(OmegaConf.structured(_SimConfigCalibrationYaml), serialized)
    )
    assert isinstance(restored.native, CalibrationParamFacts)


@pytest.mark.parametrize(
    "values",
    [
        {"epochs": 3},
        {"epochs": "bad"},
        {"epochs_override": 3},
        {"native": {"epochs_override": 3}},
    ],
)
def test_scalar_yaml_fields_reject_invalid_values(values: dict[str, object]) -> None:
    """Scalar yaml fields reject invalid values."""
    config: dict[str, object] = {"output": {"folder_key": "runs/test"}}
    config.update(values)
    with pytest.raises(OmegaConfBaseException):
        _native_object(
            OmegaConf.merge(
                OmegaConf.structured(_SimConfigCalibrationYaml),
                config,
            )
        )


@pytest.mark.parametrize("native_type", [CalTimeline, CalOutputTarget, CalTargets])
def test_native_config_equality_with_missing(native_type: type) -> None:
    """Native config records retain dataclass equality against YAML sentinels."""
    value = native_type()
    assert not value == MISSING
    assert value != MISSING
    assert not MISSING == value
    assert eq(value, None) is False
    assert eq(None, value) is False


def test_yaml_configuration_uses_native_types() -> None:
    """Validation schemas disappear after parsing, including native defaults."""
    cfg = _native_object(
        OmegaConf.merge(
            OmegaConf.structured(_SimConfigCalibrationYaml),
            {
                "output": {"folder_key": "runs/test"},
                "measurements": [
                    {"ru_id": "1", "ue_id": 2, "measurement_file": "data.csv"}
                ],
            },
        )
    )
    assert isinstance(cfg.timeline, CalTimeline)
    assert cfg.timeline == CalTimeline()
    assert isinstance(cfg.targets, CalTargets)
    assert cfg.targets == CalTargets()
    assert to_cal_targets(cfg.targets) is cfg.targets
    assert isinstance(cfg.output, CalOutputTarget)
    assert isinstance(cfg.measurements[0], MeasurementLink)
    assert cfg.measurements[0].ru_id == 1
    assert to_cal_output_target(cfg.output) is cfg.output
    cfg.timeline.campaign_extent = 100
    serialized = cfg.to_yaml_dict()
    assert isinstance(serialized["timeline"], dict)
    assert isinstance(serialized["measurements"], list)
    assert "campaign_extent" not in serialized["timeline"]
    assert serialized["measurements"][0]["ru_id"] == 1
    assert serialized["output"] == {"folder_key": "runs/test"}
    assert isinstance(
        _native_object(
            OmegaConf.merge(
                OmegaConf.structured(_SimConfigCalibrationYaml),
                serialized,
            )
        ).timeline,
        CalTimeline,
    )
    copied = deepcopy(cfg)
    assert cfg.targets is not None
    assert cfg.output is not None
    copied.targets.Materials = not cfg.targets.Materials
    copied.timeline.start = 9
    copied.output.folder_key = "other"
    copied.measurements[0].ru_id = 8
    assert cfg.timeline.start == CalTimeline().start
    assert cfg.targets == CalTargets()
    assert cfg.output.folder_key == "runs/test"
    assert cfg.measurements[0].ru_id == 1


@pytest.mark.parametrize(
    "values",
    [
        {"output": {}},
        {"output": {"folder_key": "ok", "unknown": 1}},
        {"output": {"folder_key": "ok"}, "measurements": [{"ru_id": 1}]},
        {"output": {"folder_key": "ok"}, "timeline": {"start": "invalid"}},
        {"output": {"folder_key": "ok"}, "timeline": {"campaign_extent": 10}},
        {"output": {"folder_key": "ok"}, "targets": {"unknown": True}},
        {"output": {"folder_key": "ok"}, "targets": {"Materials": "invalid"}},
    ],
)
def test_native_yaml_preserves_validation(values: dict[str, object]) -> None:
    """Required keys, numeric types, and runtime-only fields remain checked."""
    with pytest.raises(OmegaConfBaseException):
        _native_object(
            OmegaConf.merge(
                OmegaConf.structured(_SimConfigCalibrationYaml),
                values,
            )
        )


def _make_cal_cfg() -> SimConfigCalibration:
    """Build a fully populated ``cal:`` section with no default-valued field."""
    return SimConfigCalibration(
        targets=CalTargets(
            Materials=False,
            VegMaterials=True,
            RUs=True,
            RUsBeams=True,
            UEs=True,
        ),
        measurements=[
            MeasurementLink(ru_id=1, ue_id=2, measurement_file="meas_ru1_ue2.csv"),
            MeasurementLink(ru_id=3, ue_id=4, measurement_file="meas_ru3_ue4.csv"),
        ],
        timeline=CalTimeline(start=7, step=3, end=42),
        output=CalOutputTarget(folder_key="runs/calibration_e2e"),
    )


def test_timeline_converts_every_field() -> None:
    """Start, step, and end travel across unchanged."""
    timeline = to_cal_timeline(_make_cal_cfg().timeline)

    assert isinstance(timeline, CalTimeline)
    assert (timeline.start, timeline.step, timeline.end) == (7, 3, 42)


def test_to_time_axis_resolves_the_window() -> None:
    """The seam resolves cal.timeline into the run's TimeAxis.

    End absent/negative covers the shortest measured route; an invalid window
    stops the run instead of being clamped.
    """
    axis = to_time_axis(CalTimeline(start=7, step=3, end=42), [60])
    assert axis == range(7, 43, 3)
    assert axis.stop - 1 == 42

    default_end = to_time_axis(CalTimeline(), [60, 45])
    assert default_end == range(0, 45)

    negative_end = to_time_axis(CalTimeline(start=0, step=1, end=-1), [60])
    assert negative_end == range(0, 60)

    with pytest.raises(ValueError, match=r"\[TIMELINE_INVALID\].*start=5 is past"):
        to_time_axis(CalTimeline(start=5, step=1, end=2), [60])


def test_time_axis_end_below_minus_one_is_invalid() -> None:
    """end: -10 is not "missing": it stops the run instead of taking the route."""
    with pytest.raises(ValueError, match=r"\[TIMELINE_INVALID\] cal.timeline.end=-10"):
        to_time_axis(CalTimeline(start=0, step=1, end=-10), [60])


@pytest.mark.parametrize(
    "timeline,routes,reason",
    [
        (CalTimeline(start=0, step=0, end=5), [60], "step=0 must be > 0"),
        (CalTimeline(start=-1, step=1, end=5), [60], "start=-1 must be >= 0"),
        (
            CalTimeline(start=50, step=1),
            [60, 40],
            "start=50 is past cal.timeline.end=39",
        ),
        (CalTimeline(), [], "no measured UE has a GPX route"),
    ],
)
def test_to_time_axis_rejects_invalid_windows(
    timeline: object, routes: list[int], reason: str
) -> None:
    """Stop with [TIMELINE_INVALID] on step <= 0, start < 0, start > end, no route."""
    with pytest.raises(ValueError, match=r"\[TIMELINE_INVALID\]") as excinfo:
        to_time_axis(timeline, routes)
    assert reason in str(excinfo.value)


def test_timeline_open_ended_keeps_none_end() -> None:
    """An absent ``end`` stays ``None`` rather than becoming a timestep index."""
    timeline = to_cal_timeline(CalTimeline(start=2, step=5))

    assert timeline.end is None


def test_timeline_none_yields_defaults() -> None:
    """A missing ``cal.timeline`` maps onto the default record, not ``None``."""
    assert to_cal_timeline(None) == CalTimeline()


def test_targets_convert_every_flag() -> None:
    """Every target flag keeps its YAML value, including the non-default ones."""
    targets = to_cal_targets(_make_cal_cfg().targets)

    assert targets == CalTargets(
        Materials=False,
        VegMaterials=True,
        RUs=True,
        RUsBeams=True,
        UEs=True,
    )


def test_targets_none_stays_none() -> None:
    """A missing ``cal.targets`` stays ``None`` so the core can fall back."""
    assert to_cal_targets(None) is None


def test_target_yaml_overrides_roundtrip_as_native() -> None:
    """Explicit flags retain YAML coercion and native defaults for omitted flags."""
    cfg = _native_object(
        OmegaConf.merge(
            OmegaConf.structured(_SimConfigCalibrationYaml),
            {
                "output": {"folder_key": "runs/test"},
                "targets": {"Materials": "false", "UEs": True},
            },
        )
    )
    assert cfg.targets == CalTargets(Materials=False, UEs=True)
    restored = _native_object(
        OmegaConf.merge(
            OmegaConf.structured(_SimConfigCalibrationYaml),
            cfg.to_yaml_dict(),
        )
    )
    assert isinstance(restored.targets, CalTargets)
    assert restored.targets == cfg.targets


def test_output_target_converts_folder_key() -> None:
    """The upload folder key travels across unchanged."""
    output = to_cal_output_target(_make_cal_cfg().output)

    assert output == CalOutputTarget(folder_key="runs/calibration_e2e")


def test_output_target_none_stays_none() -> None:
    """A missing ``cal.output`` stays ``None`` so the core skips the upload."""
    assert to_cal_output_target(None) is None


def test_calibration_params_accept_converted_records() -> None:
    """Params assembled as ``get_params_for_calibration`` does carry the records.

    ``CalibrationParams`` validates assignment, so handing it the asim_em YAML
    objects instead of the converted records would fail here.
    """
    cal_cfg = _make_cal_cfg()

    params = CalibrationParams(
        native=CalibrationParamFacts(
            targets=to_cal_targets(cal_cfg.targets),
        ),
        export=CalibrationExportSettings(
            calibration_s3_config=to_cal_output_target(cal_cfg.output),
        ),
    )

    assert isinstance(params.time_axis, range)
    assert isinstance(params.native.targets, CalTargets)
    assert isinstance(params.export.calibration_s3_config, CalOutputTarget)


def test_s3_access_does_not_resolve_iceberg_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S3 access does not resolve iceberg catalog."""

    def unexpected_catalog(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Calibration upload must not resolve an Iceberg catalog")

    monkeypatch.setattr(IcebergConfig, "to_catalog_properties", unexpected_catalog)
    storage = S3Config(endpoint_url="http://storage.invalid", bucket="test-bucket")
    config = ParquetExportConfig(
        node_id="test", s3_config=storage, iceberg=IcebergConfig()
    )
    access = to_s3_access(config)
    assert access is not None
    assert access.bucket == storage.bucket
    assert access.endpoint_url == storage.endpoint_url
    assert not hasattr(access, "iceberg")
    assert config.iceberg is not None
    assert to_s3_access(None) is None
