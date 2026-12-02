# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Utility functions for AODT fetcher."""

from dataclasses import dataclass
import os
from typing import Optional, Tuple

from pydantic import BaseModel, ConfigDict


@dataclass(frozen=True)
class SimConfigYamlKeyNames:
    """Root filenames for uploaded sim config YAML sidecars.

    submitted: The user-submitted sim config YAML file.
    """

    submitted: str = "sim_config_submitted.yml"


SIM_CONFIG_YAML_KEY_NAMES = SimConfigYamlKeyNames()


def parse_clickhouse_url(url: Optional[str] = None) -> Tuple[str, int]:
    """Parse a ClickHouse URL of the form 'host:port' into (host, port).

    If *url* is None the value is read from the CLICKHOUSE_URL environment
    variable, defaulting to 'localhost:9000'.

    Raises:
        ValueError: If the port portion of the URL cannot be converted to int.
    """
    raw = url if url is not None else os.environ.get("CLICKHOUSE_URL", "localhost:9000")
    parts = raw.split(":")
    host = parts[0]
    if len(parts) > 1:
        try:
            port = int(parts[1])
        except ValueError as exc:
            raise ValueError(f"Invalid port in CLICKHOUSE_URL={raw!r}: {exc}") from exc
    else:
        port = 9000
    return host, port


class Float3(BaseModel):  # type: ignore[explicit-any]
    """A float3 vector with Pydantic validation."""

    model_config = ConfigDict(
        populate_by_name=True,
        validate_assignment=True,
    )

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def to_tuple(self) -> Tuple[float, float, float]:
        """Convert to tuple for C++ interop."""
        return (self.x, self.y, self.z)


def read_file_content(file_path: str) -> list[str]:
    """Read the content of a file."""
    with open(file_path, mode="r", encoding="utf-8") as file:
        return file.read().splitlines()
