# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python-owned calibration integration and export settings."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

from aodt.database.parquet_config import resolve_credentials
from aodt.calibration import (  # type: ignore[attr-defined]
    CalibrationParamFacts,
    CalOutputTarget,
    DebugOutput,
    ControlOutput,
)

#: Devices a calibration run uses when the request does not say. Single-device
#: is the only launch shape the entry validates, so this is 1 by construction.
DEFAULT_NUM_GPUS = 1

#: Anything json-serializable, for the diagnostic timeseries payloads.
JsonValue: TypeAlias = (
    str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
)

#: The asim_em-side writer for the run's live diagnostic artifacts (RSRP
#: timeseries per checkpoint, interrupt records). Built by
#: ``aodt.calibration.adapters.output_debug.build_debug_output_writer``.
#: The third argument maps a slot to the campaign's beam id (None: identity).
DebugOutputWriter: TypeAlias = Callable[
    [DebugOutput, ControlOutput, Optional[Sequence[int]]], Optional[List[str]]
]

__all__ = [
    "S3Access",
    "CalibrationParams",
    "CalibrationExportSettings",
]


@dataclass(repr=False)
class S3Access:
    """S3 endpoint and credentials for reading simulation output.

    Field-for-field what the calibration readers use; no export/writer knobs
    (worker counts, compression, timesteps-per-file) are carried because
    calibration never writes simulation output.
    """

    bucket: str = ""
    endpoint_url: Optional[str] = None
    region: str = ""
    access_key: Optional[str] = None
    secret_key: Optional[str] = None

    def __repr__(self) -> str:
        """Mask the credentials so logging a record that holds one cannot leak them.

        Masking here rather than at each log site covers every caller that
        formats a record holding an ``S3Access`` -- ``pprint``/f-string/``%s``
        all route through this. ``repr=False`` on the decorator keeps the
        generated field-by-field repr from ever competing with this one.
        """
        access_key = None if self.access_key is None else "***"
        secret_key = None if self.secret_key is None else "***"
        return (
            f"S3Access(bucket={self.bucket!r}, "
            f"endpoint_url={self.endpoint_url!r}, "
            f"region={self.region!r}, "
            f"access_key={access_key!r}, "
            f"secret_key={secret_key!r})"
        )

    def get_credentials(self) -> Tuple[Optional[str], Optional[str]]:
        """Resolve credentials: direct values, then AWS env vars, then none.

        Resolution is deliberately deferred to call time (not done once at the
        seam) so ``${VAR}`` placeholders and ``AWS_*`` env vars are read in the
        process that actually opens the connection -- which under DDP is a
        worker, not the process that built this record.
        """
        return resolve_credentials(
            self._substitute_env_vars(self.access_key),
            self._substitute_env_vars(self.secret_key),
        )

    @staticmethod
    def _substitute_env_vars(value: Optional[str]) -> Optional[str]:
        """Replace ``${VAR}`` patterns with environment variable values.

        Returns ``None`` if any placeholder's variable is unset, rather than
        the literal unresolved text -- callers (``get_credentials()``) rely
        on a falsy result to fall through to the next resolution step.
        """
        if value is None:
            return None
        unresolved = False

        def _replace(match: "re.Match[str]") -> str:
            nonlocal unresolved
            env_value = os.environ.get(match.group(1))
            if env_value is None:
                unresolved = True
                return match.group(0)
            return env_value

        result = re.sub(r"\$\{(\w+)\}", _replace, value)
        return None if unresolved else result


class CalibrationExportSettings(BaseModel):  # type: ignore[explicit-any]
    """asim_em-owned publication settings and diagnostic callback."""

    model_config = ConfigDict(
        validate_assignment=True, arbitrary_types_allowed=True, extra="forbid"
    )

    calibration_s3_config: Optional[CalOutputTarget] = None
    output_display_root: str = ""
    local_staging_dir: str = ""
    s3_access: Optional[S3Access] = None
    debug_output_writer: Optional[DebugOutputWriter] = None


class CalibrationParams(BaseModel):  # type: ignore[explicit-any]
    """Run envelope holding native API inputs and Python integration settings."""

    model_config = ConfigDict(
        validate_assignment=True, arbitrary_types_allowed=True, extra="forbid"
    )

    native: CalibrationParamFacts = Field(default_factory=CalibrationParamFacts)
    export: CalibrationExportSettings = Field(default_factory=CalibrationExportSettings)
    time_axis: range = Field(default_factory=lambda: range(0, 2))
    num_gpus: int = DEFAULT_NUM_GPUS
    # Ingested-codebook beam-id map (campaign id -> codebook row slot), applied
    # at measurement parse time. None when no codebook locks the run.
    locked_beam_id_to_slot: Optional[Dict[int, int]] = None
