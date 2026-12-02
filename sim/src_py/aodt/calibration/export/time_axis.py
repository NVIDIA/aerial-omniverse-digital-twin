# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared helper for slicing time-indexed export tensors to the active window."""

from __future__ import annotations

import torch


def select_active_timesteps(
    series: torch.Tensor, time_axis: "torch.Tensor | None", dim: int = 0
) -> torch.Tensor:
    """Slice a time-indexed tensor down to the active calibration timesteps.

    Rows are absolute-time aligned; init-valued rows outside the traced
    window must never enter exported statistics. No-op when ``time_axis``
    is absent or already covers every row.

    Raises:
        ValueError: ``time_axis`` indexes past the last row. The core sizes
            the series as ``max(time_axis) + 1``, so this is a broken
            contract, not a window to ignore.
    """
    if time_axis is None:
        return series
    if time_axis.numel() > 0:
        last = int(time_axis.max().item())
        if last >= series.shape[dim]:
            raise ValueError(
                f"time_axis index {last} is out of range for "
                f"{series.shape[dim]} time rows"
            )
    if series.shape[dim] <= len(time_axis):
        return series
    rows = time_axis.to(device=series.device, dtype=torch.long)
    return series.index_select(dim, rows)
