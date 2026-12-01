# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Converts asim_em's ``cal:`` YAML schema into calibration's config records."""

# The seam logs with %-style arguments; the shared .pylintrc checks {}-style.

import logging
from typing import Collection, Optional

from aodt.calibration import (  # type: ignore[attr-defined]
    CalOutputTarget,
    CalTargets,
    CalTimeline,
    UeBaselineAngles,
)


def to_cal_timeline(timeline: Optional[CalTimeline]) -> CalTimeline:
    """Return the parsed native ``cal.timeline`` record.

    Returns a default when absent, meaning "every timestep".
    """
    if timeline is None:
        return CalTimeline()

    return timeline


def resolve_campaign_extent(
    config_extent: Optional[int],
    ue_baseline_angles: UeBaselineAngles,
) -> Optional[int]:
    """Return the final campaign extent: mobility trajectories win over config arithmetic.

    Falls back to the config-derived count for static-UE runs, which have
    no trajectories. ``None`` when neither source is known.
    """
    angles = ue_baseline_angles.angles
    from_mobility: Optional[int] = None
    if angles:
        lengths = [len(rows) for rows in angles.values() if rows]
        if lengths:
            from_mobility = max(lengths)

    if from_mobility is not None:
        if config_extent is not None and int(config_extent) != from_mobility:
            logging.debug(
                "[TIMELINE_ALIGNMENT] campaign extent: using the %d sample(s) "
                "per UE the trajectories carry, not the %d the mobility "
                "config computes. Expected whenever UEs are GPX-pinned -- "
                "their trackpoints do not come from duration/interval.",
                from_mobility,
                int(config_extent),
            )
        return from_mobility

    return None if config_extent is None else int(config_extent)


def to_time_axis(timeline: CalTimeline, route_samples: Collection[int]) -> range:
    """Resolve the inclusive calibration window into a Python range.

    A missing ``end`` or ``end: -1`` is the last index of the shortest
    measured route (``route_samples``: GPX sample count of every measured UE),
    so the window covers every available timestep.

    Raises:
        ValueError: ``[TIMELINE_INVALID]`` for end < -1, step <= 0, start < 0,
            start > end, or a missing end with no measured route.
    """
    start, step, end = int(timeline.start), int(timeline.step), timeline.end
    if end is not None and end < -1:
        raise ValueError(
            f"[TIMELINE_INVALID] cal.timeline.end={end} must be >= 0, or -1 or "
            "absent for the whole route"
        )
    if end is None or end == -1:
        if not route_samples:
            raise ValueError(
                "[TIMELINE_INVALID] cal.timeline.end is missing and no measured "
                "UE has a GPX route to take it from"
            )
        end = min(route_samples) - 1
    problems = []
    if step <= 0:
        problems.append(f"cal.timeline.step={step} must be > 0")
    if start < 0:
        problems.append(f"cal.timeline.start={start} must be >= 0")
    if start > end:
        problems.append(f"cal.timeline.start={start} is past cal.timeline.end={end}")
    if problems:
        raise ValueError("[TIMELINE_INVALID] " + "; ".join(problems))
    return range(start, int(end) + 1, step)


def to_cal_targets(targets: Optional[CalTargets]) -> Optional[CalTargets]:
    """Return the parsed native ``cal.targets`` record.

    Returns ``None`` when the section is absent; the core reads that as "no
    target given" and falls back to the group list or the explicit mode.
    """
    return targets


def to_cal_output_target(
    output: Optional[CalOutputTarget],
) -> Optional[CalOutputTarget]:
    """Return the parsed native ``cal.output`` target.

    Returns ``None`` when the section is absent; the core then keeps its
    calibrated assets in the local staging directory and skips the upload.
    """
    if output is None:
        return None

    return output
