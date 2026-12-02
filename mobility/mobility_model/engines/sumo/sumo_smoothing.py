# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smoothing of SUMO pedestrian repositioning jumps.

SUMO's ``striping`` pedestrian model tracks a pedestrian as a position along a
reference polyline plus a lateral offset, and only converts to x/y on output.
Whenever the reference frame changes (sidewalk to junction walking area and
back, or a kink between the 1-3 linear segments of a walking-area path) the
lateral offset is re-expressed in the new frame within a single step, so the
reported x/y moves 0.3-2 m while SUMO's own speed stays at walking pace. The
functions here detect those steps and spread the excess displacement over the
preceding steps, so that the implied speed stays close to the reported speed.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def find_repositioning_jumps(
    positions: NDArray[np.float64],
    speeds: NDArray[np.float64],
    timestamps: NDArray[np.float64],
    scale: float,
    ratio: float = 2.0,
    min_jump_m: float = 0.25,
) -> NDArray[np.int64]:
    """Return the indices ``j`` of steps ``j -> j+1`` that are repositioning jumps.

    A step is a jump when its length exceeds ``ratio`` times the distance the
    actor could have walked at the larger of the two SUMO-reported speeds, and
    also exceeds ``min_jump_m`` (so noise at zero speed is not flagged).

    Args:
        positions: (N, 2) or (N, 3) SUMO positions in scene units.
        speeds: (N,) SUMO-reported speeds in m/s.
        timestamps: (N,) sample times in seconds.
        scale: scene units per metre (100 for a centimetre stage).
        ratio: tolerance factor on the plausible step length.
        min_jump_m: absolute floor for the jump threshold, in metres.
    """
    if len(positions) < 2:
        return np.empty(0, dtype=np.int64)
    step_len = np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1) / scale
    dt = np.diff(timestamps)
    plausible = np.maximum(speeds[:-1], speeds[1:]) * dt
    threshold = np.maximum(ratio * plausible, min_jump_m)
    return np.flatnonzero(step_len > threshold).astype(np.int64)


def smooth_repositioning_jumps(
    positions: NDArray[np.float64],
    speeds: NDArray[np.float64],
    timestamps: NDArray[np.float64],
    scale: float,
    ratio: float = 2.0,
    min_jump_m: float = 0.25,
    lateral_fraction: float = 0.5,
    min_speed_mps: float = 0.5,
    max_ramp_steps: int = 30,
) -> tuple[NDArray[np.float64], int]:
    """Spread each repositioning jump over the steps leading up to it.

    For a jump ``p[j] -> p[j+1]`` the step is shrunk to the plausible walking
    distance and the remainder ``E`` is distributed as linear ramps over the
    ``n`` neighbouring points: preferably the points before the jump (so the
    points after it, which sit on the new reference lane, stay exact), and over
    the points after it for whatever part of the ramp does not fit before the
    jump (tracks that start close to a junction). ``n`` is chosen so the extra
    per-step motion is at most ``lateral_fraction`` of the walking distance.

    Args:
        positions: (N, 2) or (N, 3) SUMO positions in scene units.
        speeds: (N,) SUMO-reported speeds in m/s.
        timestamps: (N,) sample times in seconds.
        scale: scene units per metre.
        ratio: see :func:`find_repositioning_jumps`.
        min_jump_m: see :func:`find_repositioning_jumps`.
        lateral_fraction: max extra displacement per ramp step, as a fraction
            of the walking distance per step.
        min_speed_mps: speed floor used to size the ramp when SUMO reports a
            (near) zero speed around the jump.
        max_ramp_steps: cap on the ramp length in steps.

    Returns:
        A smoothed copy of ``positions`` and the number of jumps smoothed.
    """
    out = np.array(positions, dtype=np.float64, copy=True)
    jumps = find_repositioning_jumps(out, speeds, timestamps, scale, ratio, min_jump_m)
    n_points = len(out)
    for j in jumps:
        dt = float(timestamps[j + 1] - timestamps[j])
        v_ref = float(max(speeds[j], speeds[j + 1]))
        step = out[j + 1, :2] - out[j, :2]
        length = float(np.linalg.norm(step))
        if length == 0.0:
            continue
        plausible = v_ref * dt * scale
        excess = step * (1.0 - min(1.0, plausible / length))
        excess_len = float(np.linalg.norm(excess))
        if excess_len == 0.0:
            continue
        per_step = lateral_fraction * max(v_ref, min_speed_mps) * dt * scale
        n_ramp = int(min(max_ramp_steps, max(1, int(np.ceil(excess_len / per_step)))))
        n_back = min(n_ramp, int(j))
        n_fwd = min(n_ramp - n_back, n_points - 2 - int(j))
        if n_back + n_fwd < 1:
            continue
        # backward ramp: p[j-n+k] += E_b * k/n for k = 1..n, so p[j] moves by E_b
        if n_back:
            e_back = excess * (n_back / n_ramp)
            weights = np.arange(1, n_back + 1, dtype=np.float64) / n_back
            out[j - n_back + 1 : j + 1, :2] += weights[:, None] * e_back
        # forward ramp: p[j+1+k] -= E_f * (1 - k/n) for k = 0..n-1, so p[j+1] moves by -E_f
        if n_fwd:
            e_fwd = excess * (n_fwd / n_ramp)
            weights = 1.0 - np.arange(0, n_fwd, dtype=np.float64) / n_fwd
            out[j + 1 : j + 1 + n_fwd, :2] -= weights[:, None] * e_fwd
    return out, int(len(jumps))
