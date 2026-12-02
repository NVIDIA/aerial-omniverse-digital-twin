# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""3-D Morton (Z-order) codes: three 21-bit indices interleaved into one uint64.

Bit 3i of the code is bit i of x, bit 3i+1 is bit i of y, bit 3i+2 is bit i
of z. Bit 63 is always zero, so codes survive a round trip through int64.

Positions in metres go through :func:`lattice_cell` and :func:`quantize`
before :func:`encode`: the lattice has a desired cell size (a quarter of a
metre by default); when an extent needs more cells per axis than the index
width allows, the cell is coarsened to the smallest power-of-two multiple
that fits, with a WARNING. An index is never wrapped: :func:`quantize`
raises when a point falls outside the lattice.
"""

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)

BITS = 21
MAX_INDEX = (1 << BITS) - 1
#: Desired lattice cell in metres; the finest cell the keys are meant to resolve.
DEFAULT_CELL_M = 0.25

_U = np.uint64
_SHIFTS = (32, 16, 8, 4, 2)
_MASKS = (
    _U(0x001F00000000FFFF),
    _U(0x001F0000FF0000FF),
    _U(0x100F00F00F00F00F),
    _U(0x10C30C30C30C30C3),
    _U(0x1249249249249249),
)


def spread3(a):
    """Place two zero bits between each of the low 21 bits of *a*.

    Bits above the low 21 are discarded: callers must validate first
    (:func:`encode` does; :func:`quantize` never produces such a value).
    """
    a = np.asarray(a, dtype=np.uint64) & _U(MAX_INDEX)
    for shift, mask in zip(_SHIFTS, _MASKS):
        a = (a | (a << _U(shift))) & mask
    return a


def compact3(m):
    """Inverse of :func:`spread3`."""
    m = np.asarray(m, dtype=np.uint64) & _MASKS[-1]
    for shift, mask in zip(reversed(_SHIFTS), (*reversed(_MASKS[:-1]), _U(MAX_INDEX))):
        m = (m | (m >> _U(shift))) & mask
    return m


def encode(ix, iy, iz):
    """Interleave three integer indices in ``[0, 2**21)`` into uint64 codes."""
    ix, iy, iz = (np.asarray(i) for i in (ix, iy, iz))
    for name, i in (("ix", ix), ("iy", iy), ("iz", iz)):
        if not np.issubdtype(i.dtype, np.integer):
            raise TypeError(f"{name} must be integer, got {i.dtype}")
        if i.size and (i.min() < 0 or i.max() > MAX_INDEX):
            raise ValueError(f"{name} out of range [0, {MAX_INDEX}]")
    return spread3(ix) | (spread3(iy) << _U(1)) | (spread3(iz) << _U(2))


def decode(code):
    """Split uint64 codes back into ``(ix, iy, iz)``."""
    code = np.asarray(code, dtype=np.uint64)
    return compact3(code), compact3(code >> _U(1)), compact3(code >> _U(2))


def _check_bits(bits):
    """``bits`` must be an integer in ``[1, BITS]``: the encoder holds 21 bits per axis."""
    if isinstance(bits, bool) or not isinstance(bits, (int, np.integer)):
        raise TypeError(f"bits must be an integer, got {type(bits).__name__}")
    if not 1 <= int(bits) <= BITS:
        raise ValueError(f"bits must be in [1, {BITS}], got {bits}")


def lattice_cell(extent_m, desired_cell_m=DEFAULT_CELL_M, bits=BITS):
    """Cell size that keeps every index of an extent inside ``bits`` bits.

    ``extent_m`` is the size of the region along the largest axis, or a
    sequence of per-axis sizes. The desired cell is returned when
    ``extent / cell`` is below ``2**bits`` (indices are floors, so the last
    cell is index ``2**bits - 1``); otherwise the smallest
    power-of-two multiple of it that fits is returned and a WARNING says by
    how much the lattice was coarsened. Never returns a cell that overflows.
    """
    _check_bits(bits)
    extent = float(np.max(np.asarray(extent_m, dtype=np.float64)))
    cell = float(desired_cell_m)
    if not math.isfinite(extent) or extent < 0.0:
        raise ValueError(f"extent must be finite and non-negative, got {extent}")
    if not math.isfinite(cell) or cell <= 0.0:
        raise ValueError(f"desired cell must be finite and positive, got {cell}")
    n_cells = float(1 << bits)  # indices are floor(x / cell) in [0, 2**bits)
    if extent / cell < n_cells:
        return cell
    k = max(1, math.ceil(math.log2(extent / (cell * n_cells))))
    coarse = cell * float(2**k)
    while extent / coarse >= n_cells:  # guard the rounding of the log
        coarse *= 2.0
    logger.warning(
        "Morton lattice: an extent of %.1f m needs %d cells of %.4g m per axis, "
        "more than the %d a %d-bit index holds; cell coarsened to %.4g m",
        extent,
        math.floor(extent / cell) + 1,
        cell,
        1 << bits,
        bits,
        coarse,
    )
    return coarse


def quantize(points_m, origin_m, cell_m, bits=BITS):
    """Lattice indices of ``points_m`` (N, 3) relative to ``origin_m``.

    Index = floor((p - origin) / cell), as int64. Raises ``ValueError`` when
    any index is negative or above ``2**bits - 1``; an index is never wrapped.
    """
    _check_bits(bits)
    cell = float(cell_m)
    if not math.isfinite(cell) or cell <= 0.0:
        raise ValueError(f"cell must be finite and positive, got {cell}")
    pts = np.asarray(points_m, dtype=np.float64)
    origin = np.asarray(origin_m, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points must be finite")
    idx = np.floor((pts - origin) / cell).astype(np.int64)
    n_max = (1 << bits) - 1
    if idx.size and (idx.min() < 0 or idx.max() > n_max):
        raise ValueError(
            f"lattice index out of range [0, {n_max}] for cell {cell_m} m; "
            "choose the cell with lattice_cell(extent) first"
        )
    return idx


def encode_points(points_m, desired_cell_m=DEFAULT_CELL_M, bits=BITS):
    """Codes of ``points_m`` (N, 3) on a lattice anchored at their minimum corner.

    Returns ``(codes, origin_m, cell_m)``; the cell is :func:`lattice_cell` of
    the points' extent, so the call cannot overflow, and ``decode`` of the
    codes gives indices whose cell contains the original point.
    """
    pts = np.asarray(points_m, dtype=np.float64)
    if pts.size == 0:
        return np.array([], dtype=np.uint64), np.zeros(3), float(desired_cell_m)
    origin = pts.min(axis=0)
    cell = lattice_cell(pts.max(axis=0) - origin, desired_cell_m, bits)
    idx = quantize(pts, origin, cell, bits)
    return encode(idx[:, 0], idx[:, 1], idx[:, 2]), origin, cell
