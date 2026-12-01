# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reserved GlobalSurfaceHash values.

A GlobalSurfaceHash is a 64-bit key whose high bits name a tile and whose
low bits locate a surface inside it. The tile id with every one of its
19 high bits set is never issued to a real tile; keys in that tile are
class markers for surfaces that carry no location of their own. Two
classes are written: the interior floor slabs, which all share
``INTERIOR_FLOOR_HASH``, and the building ground patches (the terrain
inside a building's footprint, lifted above it), which all share
``BUILDING_GROUND_HASH``. One assignment entry (or one exclusion) covers
every surface of a class on a map. The two keys differ only in their
lowest bits, so a grouping that clears the low bits of a key puts a
building's ground and the floor slabs in one group.
"""

from __future__ import annotations

import numpy as np

#: Bit width of the tile id (high bits) and of the in-tile key (low bits).
TILE_ID_BITS = 19
IN_TILE_BITS = 64 - TILE_ID_BITS

#: The reserved tile id: all tile bits set.
RESERVED_CLASS_TILE = (1 << TILE_ID_BITS) - 1

#: Every key of the reserved tile has these high bits.
RESERVED_CLASS_BASE = RESERVED_CLASS_TILE << IN_TILE_BITS

#: Mask selecting the tile id of a key.
TILE_ID_MASK = RESERVED_CLASS_BASE

#: Class codes inside the reserved tile.
INTERIOR_FLOOR_CLASS = 1
BUILDING_GROUND_CLASS = 2

#: The key every interior floor slab carries (0xFFFFE00000000001).
INTERIOR_FLOOR_HASH = RESERVED_CLASS_BASE | INTERIOR_FLOOR_CLASS

#: The key every building ground patch carries (0xFFFFE00000000002).
BUILDING_GROUND_HASH = RESERVED_CLASS_BASE | BUILDING_GROUND_CLASS


def is_reserved_class_hash(values) -> np.ndarray:
    """Element-wise test: does the key sit in the reserved class tile?"""
    arr = np.asarray(values, dtype=np.uint64)
    return (arr & np.uint64(TILE_ID_MASK)) == np.uint64(RESERVED_CLASS_BASE)
