# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert an AODT tiled USD map into a self-contained scene file (one ``.npz``).

Splits the map the way the simulator does -- terrain = ground planes plus
building interiors (indoor floors), ground = the ground planes alone,
buildings = exteriors -- merges each group into a single vertices/faces pair,
and stores them together with the spawn ring and georeference. The result
loads anywhere without USD tooling::

    python3 scripts/convert_map.py /path/to/sim/master.usd /path/to/tokyo.npz

Reading USD needs OpenUSD (pxr), so run inside the AODT devel container.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# pylint: disable=wrong-import-position
from scene_utils import load_tiled_scene, save_scene_npz  # noqa: E402


def main() -> None:
    """Convert one map."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master_usd", type=Path, help="path to the map's sim/master.usd")
    parser.add_argument("output_npz", type=Path, help="where to write the converted scene")
    args = parser.parse_args()

    scene = load_tiled_scene(args.master_usd)
    save_scene_npz(scene, args.output_npz)

    terrain_verts = sum(len(m.vertices) for m in scene.terrain_mesh)
    ground_verts = sum(len(m.vertices) for m in scene.ground_mesh)
    building_verts = sum(len(m.vertices) for m in scene.building_meshes)
    ring = scene.spawn_ring
    print(f"wrote {args.output_npz} ({args.output_npz.stat().st_size / 1e6:.1f} MB)")
    print(f"  georef: {scene.crs} lat={scene.center_lat:.6f} lon={scene.center_lon:.6f}")
    print(f"  terrain: {len(scene.terrain_mesh)} meshes, {terrain_verts} vertices")
    print(f"  ground: {len(scene.ground_mesh)} meshes, {ground_verts} vertices")
    print(f"  buildings: {len(scene.building_meshes)} meshes, {building_verts} vertices")
    print(f"  spawn ring x [{ring[:, 0].min():.0f}, {ring[:, 0].max():.0f}] ", end="")
    print(f"y [{ring[:, 1].min():.0f}, {ring[:, 1].max():.0f}] z {ring[0, 2]:.0f} (map units)")


if __name__ == "__main__":
    main()
