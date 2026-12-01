# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SUMO trajectories come from one window that every kept actor spans whole.

With ``--max-num-vehicles`` SUMO replaces a vehicle that leaves the road
network by a new one under another ID. Each ID is a different vehicle, so it
must neither be stitched into another's trajectory nor exported as an extra
scatterer, and no more actors than requested may come out.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mobility_model.engines.sumo.sumo_engine import (
    SumoEngine,
    _best_window_start,
    _stack_batches,
    _window_trajectories,
)
from mobility_model.engines.sumo.sumo_model import simulation_timesteps


class _IdentityCT:  # pylint: disable=too-few-public-methods
    """Coordinate transformer stand-in that keeps (lat, lon) as (x, y)."""

    @staticmethod
    def geo2ov_batch(lat, lon):
        """Return the inputs unchanged."""
        return np.asarray(lat), np.asarray(lon)


def _step(vehicles: list[str] = (), persons: list[str] = (), t: float = 0.0):
    """One FCD step with every actor at a position derived from its ID."""
    return {
        "vehicle": {v: [t, 1.0, float(len(v)), 0.0, 10.0] for v in vehicles},
        "person": {p: [t, 2.0, float(len(p)), 0.0, 1.0] for p in persons},
    }


def _write_fcd(path: Path, steps: list[list[str]]) -> Path:
    """Write a geo FCD file whose i-th timestep holds the vehicles in ``steps[i]``."""
    lines = ["<fcd-export>"]
    for i, vehicles in enumerate(steps):
        lines.append(f'  <timestep time="{float(i):.2f}">')
        for v in vehicles:
            lines.append(
                f'    <vehicle id="{v}" x="139.{i}" y="35.{i}" angle="90" speed="12.5"/>'
            )
        lines.append("  </timestep>")
    lines.append("</fcd-export>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_simulation_timesteps_counts_both_ends() -> None:
    """A 1 s trajectory sampled every 1 s has two samples; 0.3 / 0.1 is not cut to 3."""
    assert simulation_timesteps(1.0, 1.0)[0] == 2
    assert simulation_timesteps(10.0, 1.0)[0] == 11
    assert simulation_timesteps(0.3, 0.1)[0] == 4


def test_replaced_vehicle_is_not_a_second_scatterer(tmp_path: Path) -> None:
    """vehicle_0 leaves and vehicle_1 replaces it: neither spans 2 samples, so none is kept."""
    fcd = _write_fcd(tmp_path / "fcd.xml", [["vehicle_0"], ["vehicle_1"]])
    peds, vehs = SumoEngine._parse_traj(fcd, 1.0, 1.0, 1, 0, _IdentityCT())
    assert vehs.shape == (0, 2, 5)
    assert peds.shape == (0, 2, 5)


def test_window_moves_to_a_vehicle_that_stays(tmp_path: Path) -> None:
    """Short-lived vehicles are skipped for the later window one vehicle spans whole."""
    fcd = _write_fcd(
        tmp_path / "fcd.xml",
        [["vehicle_0"], ["vehicle_1"], ["vehicle_2"], ["vehicle_2"], ["vehicle_2"], ["vehicle_3"]],
    )
    _, vehs = SumoEngine._parse_traj(fcd, 2.0, 1.0, 1, 0, _IdentityCT())
    assert vehs.shape == (1, 3, 5)
    np.testing.assert_allclose(vehs[0, :, 0], [2.0, 3.0, 4.0])
    np.testing.assert_allclose(vehs[0, :, 1], [35.2, 35.3, 35.4])  # lat
    np.testing.assert_allclose(vehs[0, :, 2], [139.2, 139.3, 139.4])  # lon


def test_no_more_vehicles_than_requested(tmp_path: Path) -> None:
    """Even when more vehicles span the window, only the requested count comes out."""
    fcd = _write_fcd(tmp_path / "fcd.xml", [["vehicle_0", "vehicle_1"]] * 3)
    _, vehs = SumoEngine._parse_traj(fcd, 2.0, 1.0, 1, 0, _IdentityCT())
    assert vehs.shape == (1, 3, 5)


def test_run_shorter_than_window_keeps_nothing(tmp_path: Path) -> None:
    """A run with fewer steps than samples yields no actors instead of short trajectories."""
    fcd = _write_fcd(tmp_path / "fcd.xml", [["vehicle_0"]] * 2)
    _, vehs = SumoEngine._parse_traj(fcd, 5.0, 1.0, 1, 0, _IdentityCT())
    assert vehs.shape == (0, 6, 5)


def test_best_window_counts_vehicles_and_pedestrians() -> None:
    """The window with the most actors spanning it wins; the earliest one on a tie."""
    steps = [
        _step(["v0"], []),
        _step(["v0"], ["p0"]),
        _step(["v1"], ["p0"]),
        _step(["v1"], ["p0"]),
        _step(["v1"], ["p0"]),
    ]
    # starts 0..3 over a 2-step window: 1, 1, 2, 2 actors span them
    assert _best_window_start(steps, 2) == 2
    assert _best_window_start(steps, 6) is None


def test_actor_leaving_and_returning_is_two_runs() -> None:
    """An ID missing for one step does not span a window across that gap."""
    steps = [_step(["v0"]), _step([]), _step(["v0"])]
    assert _best_window_start(steps, 3) == 0
    assert _window_trajectories(steps, "vehicle", 1, 3).shape == (0, 3, 5)


def test_stack_batches_cuts_to_smallest_batch() -> None:
    """Batches with different actor counts stack instead of making a ragged array."""
    stacked = _stack_batches([np.zeros((2, 3, 5)), np.zeros((1, 3, 5))])
    assert stacked.shape == (2, 1, 3, 5)
