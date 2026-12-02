# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import os
import sys
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import numpy as np
import pytest

from aodt_py.morton3d import (
    BITS,
    DEFAULT_CELL_M,
    MAX_INDEX,
    compact3,
    decode,
    encode,
    encode_points,
    lattice_cell,
    quantize,
    spread3,
)


def _reference_encode(x, y, z):
    code = 0
    for i in range(BITS):
        code |= ((x >> i) & 1) << (3 * i)
        code |= ((y >> i) & 1) << (3 * i + 1)
        code |= ((z >> i) & 1) << (3 * i + 2)
    return code


def test_matches_bitwise_reference():
    rng = np.random.default_rng(0)
    xyz = rng.integers(0, MAX_INDEX + 1, size=(5000, 3), dtype=np.int64)
    codes = encode(xyz[:, 0], xyz[:, 1], xyz[:, 2])
    expected = np.array([_reference_encode(*map(int, p)) for p in xyz], dtype=np.uint64)
    assert codes.dtype == np.uint64
    assert np.array_equal(codes, expected)


def test_round_trip_random_and_boundaries():
    rng = np.random.default_rng(1)
    xyz = rng.integers(0, MAX_INDEX + 1, size=(20000, 3), dtype=np.int64)
    corners = np.array([[a, b, c] for a in (0, MAX_INDEX) for b in (0, MAX_INDEX) for c in (0, MAX_INDEX)])
    xyz = np.vstack([xyz, corners])
    ix, iy, iz = decode(encode(xyz[:, 0], xyz[:, 1], xyz[:, 2]))
    assert np.array_equal(np.column_stack([ix, iy, iz]), xyz.astype(np.uint64))


def test_spread_compact_exhaustive_low_bits():
    a = np.arange(1 << 12, dtype=np.uint64)
    s = spread3(a)
    assert np.array_equal(compact3(s), a)
    assert np.all((s & ~np.uint64(0x1249249249249249)) == 0)


def test_bit63_clear_and_int64_safe():
    code = encode(MAX_INDEX, MAX_INDEX, MAX_INDEX)
    assert int(code) == (1 << 63) - 1
    assert int(code.astype(np.int64)) == int(code)


def test_scalar_input():
    assert int(encode(1, 0, 0)) == 1
    assert int(encode(0, 1, 0)) == 2
    assert int(encode(0, 0, 1)) == 4
    assert int(encode(2, 0, 0)) == 8
    assert tuple(int(v) for v in decode(np.uint64(7))) == (1, 1, 1)


def test_locality_octant_prefix():
    # Points in the same 2^k-aligned cube share the code's high bits.
    k = 5
    rng = np.random.default_rng(2)
    base = rng.integers(0, (MAX_INDEX + 1) >> k, size=3) << k
    offs = rng.integers(0, 1 << k, size=(1000, 3))
    codes = encode(*(base[None, :] + offs).T)
    assert np.unique(codes >> np.uint64(3 * k)).size == 1


def test_ordering_is_monotone_along_each_axis():
    n = np.arange(0, 1 << 10, dtype=np.int64)
    for axis in range(3):
        args = [np.zeros_like(n)] * 3
        args[axis] = n
        codes = encode(*args)
        assert np.all(np.diff(codes.astype(np.int64)) > 0)


@pytest.mark.parametrize("bad", [[-1, 0, 0], [0, MAX_INDEX + 1, 0], [0, 0, 1 << 40]])
def test_out_of_range_raises(bad):
    with pytest.raises(ValueError):
        encode(*bad)


def test_non_integer_raises():
    with pytest.raises(TypeError):
        encode(np.array([0.5]), np.array([0]), np.array([0]))


def test_empty_input():
    e = np.array([], dtype=np.int64)
    assert encode(e, e, e).shape == (0,)


def test_lattice_cell_keeps_the_desired_cell_when_it_fits(caplog):
    # 5 km at a quarter metre is 20000 cells, far inside 2**21
    with caplog.at_level("WARNING"):
        assert lattice_cell(5000.0) == DEFAULT_CELL_M
    assert not caplog.records


def test_lattice_cell_coarsens_with_a_warning_instead_of_overflowing(caplog):
    extent = 3.0 * DEFAULT_CELL_M * MAX_INDEX  # three times what 21 bits hold
    with caplog.at_level("WARNING"):
        cell = lattice_cell(extent)
    assert cell == DEFAULT_CELL_M * 4  # the smallest power-of-two multiple that fits
    assert math.ceil(extent / cell) <= MAX_INDEX
    assert any("coarsened" in r.getMessage() for r in caplog.records)


def test_lattice_cell_takes_the_largest_axis():
    assert lattice_cell([1.0, 2.0, 3.0 * DEFAULT_CELL_M * MAX_INDEX]) == DEFAULT_CELL_M * 4


def test_quantize_never_wraps():
    origin = np.zeros(3)
    pts = np.array([[0.0, 0.0, 0.0], [DEFAULT_CELL_M * (MAX_INDEX + 1), 0.0, 0.0]])
    with pytest.raises(ValueError):
        quantize(pts, origin, DEFAULT_CELL_M)
    with pytest.raises(ValueError):
        quantize(np.array([[-0.1, 0.0, 0.0]]), origin, DEFAULT_CELL_M)
    idx = quantize(np.array([[0.3, 0.6, 0.9]]), origin, DEFAULT_CELL_M)
    assert idx.tolist() == [[1, 2, 3]]


def test_encode_points_round_trips_within_a_cell():
    rng = np.random.default_rng(3)
    pts = rng.uniform(-2500.0, 2500.0, size=(5000, 3))
    codes, origin, cell = encode_points(pts)
    assert cell == DEFAULT_CELL_M
    ix, iy, iz = decode(codes)
    back = origin + np.column_stack([ix, iy, iz]).astype(np.float64) * cell
    assert np.all(back <= pts + 1e-9) and np.all(pts < back + cell + 1e-9)


def test_encode_points_on_a_huge_extent_coarsens_and_still_encodes(caplog):
    pts = np.array([[0.0, 0.0, 0.0], [2.0 * DEFAULT_CELL_M * MAX_INDEX, 1.0, 1.0]])
    with caplog.at_level("WARNING"):
        codes, _, cell = encode_points(pts)
    assert cell > DEFAULT_CELL_M and codes.shape == (2,)
    assert any("coarsened" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("bits", [0, -1, BITS + 1, 64])
def test_bits_outside_the_encoder_width_are_rejected(bits):
    with pytest.raises(ValueError):
        lattice_cell(100.0, bits=bits)
    with pytest.raises(ValueError):
        quantize(np.zeros((1, 3)), np.zeros(3), DEFAULT_CELL_M, bits=bits)


def test_bits_must_be_an_integer():
    with pytest.raises(TypeError):
        lattice_cell(100.0, bits=21.0)


@pytest.mark.parametrize("cell", [0.0, -0.25, float("nan"), float("inf")])
def test_quantize_rejects_a_non_positive_cell(cell):
    with pytest.raises(ValueError):
        quantize(np.array([[1.0, 1.0, 1.0]]), np.zeros(3), cell)


def test_lattice_cell_boundary_matches_the_quantizer():
    # extent / cell just below 2**bits fits (last index 2**bits - 1); at 2**bits it does not
    fits = DEFAULT_CELL_M * ((1 << BITS) - 0.5)
    assert lattice_cell(fits) == DEFAULT_CELL_M
    idx = quantize(np.array([[fits, 0.0, 0.0]]), np.zeros(3), DEFAULT_CELL_M)
    assert int(idx[0, 0]) == MAX_INDEX
    too_big = DEFAULT_CELL_M * (1 << BITS)
    cell = lattice_cell(too_big)
    assert cell == DEFAULT_CELL_M * 2
    assert int(quantize(np.array([[too_big, 0.0, 0.0]]), np.zeros(3), cell)[0, 0]) <= MAX_INDEX
