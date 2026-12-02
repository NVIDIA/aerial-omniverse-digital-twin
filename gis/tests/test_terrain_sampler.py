# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the vectorised terrain Z sampler."""

from __future__ import annotations

import numpy as np
import pytest

from aodt_py.terrain_sampler import TerrainSampler


@pytest.fixture()
def quad():
    """Two-triangle quad on z = 2x + 3y over [0,10]^2."""
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 20.0],
            [10.0, 10.0, 50.0],
            [0.0, 10.0, 30.0],
        ],
        dtype=np.float64,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return verts, indices


def _plane(x, y):
    return 2.0 * x + 3.0 * y


def test_interior_points(quad):
    verts, idx = quad
    sampler = TerrainSampler(verts, idx)
    xy = np.array([[2.0, 3.0], [5.0, 5.0], [9.0, 1.0]])
    z = sampler.sample(xy)
    np.testing.assert_allclose(z, _plane(xy[:, 0], xy[:, 1]), atol=1e-9)


def test_edge_and_vertex_points(quad):
    verts, idx = quad
    sampler = TerrainSampler(verts, idx)
    xy = np.array([
        [0.0, 0.0],   # vertex
        [10.0, 10.0], # vertex
        [5.0, 0.0],   # edge y=0
        [0.0, 7.0],   # edge x=0
        [5.0, 5.0],   # shared diagonal edge midpoint
    ])
    z = sampler.sample(xy)
    np.testing.assert_allclose(z, _plane(xy[:, 0], xy[:, 1]), atol=1e-9)


def test_degenerate_triangle_excluded():
    """A zero-area triangle on a shared edge must not capture the query point."""
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.0, 5.0],
        ],
        dtype=np.float64,
    )
    # Triangle 0 is valid; triangle 1 is degenerate (all vertices on y=0)
    # sharing edge v0-v1 with triangle 0.
    indices = np.array([0, 1, 2, 0, 1, 3], dtype=np.uint32)
    sampler = TerrainSampler(verts, indices)
    z = sampler.sample(np.array([[0.5, 0.0]]))
    np.testing.assert_allclose(z, [0.5], atol=1e-9)


def test_outside_uses_nearest_vertex(quad):
    verts, idx = quad
    sampler = TerrainSampler(verts, idx)
    xy = np.array([
        [-5.0, -5.0],  # nearest vertex (0,0) -> z=0
        [15.0, 15.0],  # nearest vertex (10,10) -> z=50
        [15.0, -5.0],  # nearest vertex (10,0) -> z=20
    ])
    z = sampler.sample(xy)
    np.testing.assert_allclose(z, [0.0, 50.0, 20.0], atol=1e-9)


def test_vectorised_batch(quad):
    verts, idx = quad
    sampler = TerrainSampler(verts, idx)
    rng = np.random.default_rng(42)
    xy = rng.uniform(-2.0, 12.0, size=(10_000, 2))
    # Shape and finiteness only: no wall-clock bound in a unit test.
    z = sampler.sample(xy)
    assert z.shape == (10_000,)
    assert np.all(np.isfinite(z))
