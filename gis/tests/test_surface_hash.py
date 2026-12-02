# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reserved class keys in the USD export; terrain keeps hash 0."""

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from aodt_py import aodt_usd
from aodt_py.surface_hash import (
    BUILDING_GROUND_HASH,
    INTERIOR_FLOOR_HASH,
    RESERVED_CLASS_BASE,
    RESERVED_CLASS_TILE,
    TILE_ID_BITS,
    TILE_ID_MASK,
    is_reserved_class_hash,
)


def test_reserved_key_layout():
    assert TILE_ID_BITS == 19
    assert RESERVED_CLASS_TILE == 0x7FFFF
    assert RESERVED_CLASS_BASE == 0xFFFFE00000000000
    assert INTERIOR_FLOOR_HASH == 0xFFFFE00000000001
    assert INTERIOR_FLOOR_HASH == 18446708889337462785


def test_building_ground_key_is_the_sister_class():
    """Class 2 of the reserved tile sits in the floors' group.

    It is its own key for the material table and falls in the floors'
    group once the low bits are cleared.
    """
    assert BUILDING_GROUND_HASH == 0xFFFFE00000000002
    assert BUILDING_GROUND_HASH != INTERIOR_FLOOR_HASH
    assert BUILDING_GROUND_HASH & TILE_ID_MASK == INTERIOR_FLOOR_HASH & TILE_ID_MASK
    # The calibration groups keys under POLYGON_ID_COARSE_MASK, which clears
    # the 19 low bits (sim/emsolver/src/calibration/lib/core/
    # material_calibration_constants.h).
    coarse = 0xFFFFFFFFFFF80000
    assert BUILDING_GROUND_HASH & coarse == INTERIOR_FLOOR_HASH & coarse
    assert is_reserved_class_hash([BUILDING_GROUND_HASH]).tolist() == [True]


def test_is_reserved_class_hash():
    keys = np.array([0, 1, INTERIOR_FLOOR_HASH, RESERVED_CLASS_BASE | 2,
                     RESERVED_CLASS_BASE - 1], dtype=np.uint64)
    assert is_reserved_class_hash(keys).tolist() == [False, False, True, True, False]


def _mesh(stage, path, n_faces):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetFaceVertexCountsAttr().Set(np.full(n_faces, 3, dtype=np.int32))
    mesh.GetFaceVertexIndicesAttr().Set(np.arange(3 * n_faces, dtype=np.int32))
    return mesh


def test_constant_hash_primvar_holds_one_value():
    stage = Usd.Stage.CreateInMemory()
    mesh = _mesh(stage, "/World/buildings/interior/slab", 7)
    aodt_usd.add_aodt_material_arrays(
        mesh, np.full(7, 32, dtype=np.int32), constant_hash=INTERIOR_FLOOR_HASH
    )
    pv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("GlobalSurfaceHash")
    assert pv.GetInterpolation() == UsdGeom.Tokens.constant
    assert list(pv.Get()) == [INTERIOR_FLOOR_HASH]
    assert list(mesh.GetPrim().GetAttribute("primvars:MaterialTag").Get()) == [32] * 7


def test_per_face_hash_primvar_unchanged():
    stage = Usd.Stage.CreateInMemory()
    mesh = _mesh(stage, "/World/ground_plane", 3)
    aodt_usd.add_aodt_material_arrays(mesh, None, np.array([5, 6, 7], dtype=np.uint64))
    pv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("GlobalSurfaceHash")
    assert pv.GetInterpolation() == UsdGeom.Tokens.uniform
    assert list(pv.Get()) == [5, 6, 7]


def test_no_hash_array_defaults_to_zeros():
    stage = Usd.Stage.CreateInMemory()
    mesh = _mesh(stage, "/World/ground_plane", 2)
    aodt_usd.add_aodt_material_arrays(mesh, None, None)
    assert list(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("GlobalSurfaceHash").Get()) == [0, 0]


def test_terrain_keeps_hash_zero():
    """compute_global_hashes leaves the terrain alone; the exporter writes zeros."""
    from aodt_py.scene_builder import SceneBuilder
    from aodt_py.scene_data import TerrainMesh

    sb = SceneBuilder.__new__(SceneBuilder)
    sb.buildings = None
    sb.vegetation = None
    sb.terrain = TerrainMesh(
        vertices=np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0]], dtype=np.float64),
        indices=np.array([0, 1, 2, 1, 3, 2], dtype=np.uint32),
    )
    sb.frame = None
    sb.compute_global_hashes()  # no buildings: returns before the frame check
    assert not hasattr(sb.terrain, "global_surface_hash")
