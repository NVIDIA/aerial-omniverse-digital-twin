# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SUMO command line must carry the full-precision output options."""

from __future__ import annotations

from pathlib import Path

from mobility_model.engines.sumo.sumo_model import build_sumo_cmd


def _option_value(cmd: list[str], option: str) -> str:
    """Return the value that follows an option in the command line."""
    assert option in cmd, f"{option} missing from sumo command: {cmd}"
    return cmd[cmd.index(option) + 1]


def test_sumo_cmd_writes_full_precision_geo_positions() -> None:
    """The command asks for fine geographic and metric output precision."""
    cmd = build_sumo_cmd(Path("/tmp/job/config.sumocfg"), seed=7, num_vehicles=3)
    assert cmd[0] == "sumo"
    assert "--fcd-output.geo" in cmd
    # 6 decimals (SUMO default) snaps positions to a ~10 cm lat/lon grid
    assert int(_option_value(cmd, "--precision.geo")) >= 8
    assert int(_option_value(cmd, "--precision")) >= 3


def test_sumo_cmd_keeps_seed_and_vehicle_cap() -> None:
    """The command keeps the seed, the vehicle cap and the configuration path."""
    cmd = build_sumo_cmd(Path("/tmp/job/config.sumocfg"), seed=42, num_vehicles=11)
    assert _option_value(cmd, "--seed") == "42"
    assert _option_value(cmd, "--max-num-vehicles") == "11"
    assert _option_value(cmd, "-c") == "/tmp/job/config.sumocfg"
