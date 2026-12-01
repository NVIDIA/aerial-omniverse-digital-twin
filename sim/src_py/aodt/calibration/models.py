# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AODT fetcher submodule for calibration."""

from __future__ import annotations

from dataclasses import (
    asdict,
    dataclass,
    field,
    fields,
    is_dataclass,
    make_dataclass,
    replace,
)
from types import GenericAlias
from datetime import datetime
from typing import Dict, List, Optional, get_type_hints

from omegaconf import MISSING
from mobility_model.utils import CoordinateTransformer
from aodt.calibration import (  # type: ignore[attr-defined]
    CalOutputTarget,
    CalTargets,
    CalTimeline,
)
from aodt.calibration import CalibrationParamFacts  # type: ignore[attr-defined]


def _native_yaml_schema(
    native_type: type,
    *,
    required: tuple[str, ...] = (),
    optional_ints: tuple[str, ...] = (),
    excluded: tuple[str, ...] = (),
) -> type:
    """Derive OmegaConf validation from native properties and defaults.

    OmegaConf cannot structure pybind classes. These private schemas exist
    only during parsing and are replaced by native objects in __post_init__.
    Required YAML keys and runtime-only exclusions are parsing policy.
    """
    defaults = native_type()
    schema_fields = []
    for name, prop in vars(native_type).items():
        if not isinstance(prop, property) or name in excluded:
            continue
        default = getattr(defaults, name)
        annotation = Optional[int] if name in optional_ints else type(default)
        schema_fields.append(
            (name, annotation, MISSING if name in required else default)
        )
    return make_dataclass(f"_{native_type.__name__}Yaml", schema_fields)


@dataclass
class MeasurementLink:
    """One entry of ``cal.measurements``: a measured RU-UE link and its CSV.

    Python-only: the file is parsed at the seam, so the native API takes the
    parsed ``MeasuredLinkSet`` and never sees a path.
    """

    ru_id: int = MISSING
    ue_id: int = MISSING
    measurement_file: str = MISSING


_OutputYaml = _native_yaml_schema(CalOutputTarget, required=("folder_key",))
_MeasurementYaml = MeasurementLink
_TimelineYaml = _native_yaml_schema(
    CalTimeline, optional_ints=("end",), excluded=("campaign_extent",)
)
_TargetsYaml = _native_yaml_schema(CalTargets)


def require_codebook_path(path: object) -> str:
    """Return a declared codebook's path, refusing a missing, empty or blank one."""
    if not isinstance(path, str) or not path.strip() or path == MISSING:
        raise ValueError(
            "[CODEBOOK_PATH_EMPTY] cal.beams.codebook is declared but its path "
            "is missing, empty or blank: give a local file or an S3 key, or "
            "remove the codebook block."
        )
    return path


@dataclass
class CalBeamsCodebook:
    """'cal.beams.codebook': one RU codebook CSV, local path or S3 key."""

    path: str = MISSING

    def __post_init__(self) -> None:
        """Refuse a declared codebook that names no file."""
        require_codebook_path(self.path)


@dataclass
class CalBeams:
    """Optional 'cal.beams' section.

    A declared codebook is applied to every RU verbatim; RU beams are then
    frozen inputs, not calibration targets. RU angle training is unaffected.
    """

    codebook: Optional[CalBeamsCodebook] = None


@dataclass
class SimConfigCalibration:  # pylint: disable=too-many-instance-attributes
    """Container for parsing the 'calibration' section of SimConfig YAML file."""

    targets: CalTargets = field(default_factory=_TargetsYaml)
    measurements: List[MeasurementLink] = field(default_factory=list)
    timeline: CalTimeline = field(default_factory=_TimelineYaml)
    output: CalOutputTarget = MISSING
    beams: Optional[CalBeams] = None
    native: CalibrationParamFacts = field(
        default_factory=CalibrationParamFacts,
        metadata={"omegaconf_ignore": True},
    )

    # Runtime-only transformer injected from the loaded map; not a YAML field, so omegaconf_ignore.
    coordinate_transformer: Optional[CoordinateTransformer] = field(
        default=None,
        metadata={"omegaconf_ignore": True},
    )
    # Runtime-only input GPX timestamps per measured UE, read from the local
    # GPX files; not a YAML field, so omegaconf_ignore.
    ue_gpx_times: Dict[int, List[datetime]] = field(
        default_factory=dict,
        metadata={"omegaconf_ignore": True},
    )

    def __post_init__(self) -> None:
        """Keep runtime configuration native after OmegaConf validation."""
        if is_dataclass(self.targets) and not isinstance(self.targets, type):
            self.targets = CalTargets(**asdict(self.targets))
        if is_dataclass(self.timeline) and not isinstance(self.timeline, type):
            self.timeline = CalTimeline(**asdict(self.timeline))
        if is_dataclass(self.output) and not isinstance(self.output, type):
            self.output = CalOutputTarget(**asdict(self.output))
        if self.beams is not None and not isinstance(self.beams, CalBeams):
            beams = asdict(self.beams) if is_dataclass(self.beams) else dict(self.beams)
            codebook = beams.get("codebook")
            self.beams = CalBeams(
                codebook=(
                    CalBeamsCodebook(**dict(codebook)) if codebook is not None else None
                )
            )

    def to_yaml_dict(self) -> dict[str, object]:
        """Serialize bound values using the same public YAML schema."""
        data = asdict(
            replace(
                self,
                targets=None,
                timeline=None,
                measurements=[],
                output=None,
                beams=None,
                native=None,
                coordinate_transformer=None,
                ue_gpx_times={},
            )
        )
        data.pop("coordinate_transformer")
        data.pop("ue_gpx_times")
        data.pop("native")
        if self.beams is None:
            data.pop("beams")
        else:
            data["beams"] = asdict(self.beams)
        data["targets"] = {
            item.name: getattr(self.targets, item.name) for item in fields(_TargetsYaml)
        }
        data["timeline"] = {
            item.name: getattr(self.timeline, item.name)
            for item in fields(_TimelineYaml)
        }
        data["measurements"] = [
            {item.name: getattr(link, item.name) for item in fields(_MeasurementYaml)}
            for link in self.measurements
        ]
        data["output"] = (
            {item.name: getattr(self.output, item.name) for item in fields(_OutputYaml)}
            if isinstance(self.output, CalOutputTarget)
            else self.output
        )
        return data


def _calibration_yaml_fields() -> list[tuple[str, object, object]]:
    """List the YAML-visible fields of SimConfigCalibration with their schemas."""
    annotations = get_type_hints(SimConfigCalibration)
    annotations.update(
        targets=_TargetsYaml,
        measurements=GenericAlias(list, _MeasurementYaml),
        timeline=_TimelineYaml,
        output=_OutputYaml,
    )
    return [
        (item.name, annotations[item.name], item)
        for item in fields(SimConfigCalibration)
        if not item.metadata.get("omegaconf_ignore")
    ]


def _calibration_from_yaml(self: object) -> SimConfigCalibration:
    """Build the runtime record from the parsed YAML fields."""
    return SimConfigCalibration(**vars(self))


_SimConfigCalibrationYaml = make_dataclass(
    "_SimConfigCalibrationYaml",
    _calibration_yaml_fields(),
    namespace={"to_native": _calibration_from_yaml},
)
