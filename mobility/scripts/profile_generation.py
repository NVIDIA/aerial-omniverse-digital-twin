# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Time (and optionally cProfile) mobility generation on a converted map.

Takes a scene converted by ``scripts/convert_map.py`` (or a raw ``master.usd``,
which additionally needs OpenUSD)::

    python3 scripts/profile_generation.py tokyo.npz --device cpu --users 1 2 5
    python3 scripts/profile_generation.py tokyo.npz --device cuda --users 5 10 50 --cprofile

Prints seconds per user at each count; the scaling curve plus the cProfile
ranking is what decides where optimization and the C++ port should aim.
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# pylint: disable=wrong-import-position
from mobility_model import MobilityManager, MobilityParams  # noqa: E402
from scene_utils import (  # noqa: E402
    TiledScene,
    load_scene_npz,
    load_tiled_scene,
    make_scene_params,
)

SEED = 42


def make_params(scene: TiledScene, device: str | None, num_users: int) -> MobilityParams:
    """Build MobilityParams for the loaded map, as the simulator wires production runs."""
    overrides: dict[str, object] = dict(
        duration=10.0,
        interval=0.5,
        seed=SEED,
        num_procedural_outdoor_2d_users=num_users,
    )
    if device is not None:
        overrides["device"] = device
    return make_scene_params(scene, np.random.default_rng(SEED), **overrides)


def timed_run(scene: TiledScene, device: str | None, num_users: int) -> float:
    """Generate mobility for ``num_users`` users and return the wall time."""
    params = make_params(scene, device, num_users)
    start = time.perf_counter()
    users, _ = MobilityManager(params).generate_mobility()
    elapsed = time.perf_counter() - start
    assert len(users) == num_users
    return elapsed


def main() -> None:
    """Run the timing sweep and optional profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "map",
        type=Path,
        help="scene to profile: a converted .npz (see convert_map.py) or a sim/master.usd",
    )
    parser.add_argument(
        "--device",
        default=None,
        help='warp device ("cpu", "cuda", "cuda:1"); default: auto-detect',
    )
    parser.add_argument(
        "--users",
        type=int,
        nargs="+",
        default=[1, 2, 5],
        help="user counts to time, in order",
    )
    parser.add_argument(
        "--cprofile",
        action="store_true",
        help="cProfile the largest run and print the top functions",
    )
    args = parser.parse_args()
    if any(n <= 0 for n in args.users):
        parser.error("--users values must be positive")

    scene = load_scene_npz(args.map) if args.map.suffix == ".npz" else load_tiled_scene(args.map)
    resolved = args.device or MobilityParams().device
    print(f"device: {resolved}")

    # first launch also compiles the warp kernels; keep it out of the numbers
    warmup = timed_run(scene, args.device, 1)
    print(f"warmup (1 user, includes kernel compile): {warmup:.1f}s", flush=True)

    for n in args.users:
        elapsed = timed_run(scene, args.device, n)
        print(
            f"users={n:<4d} total={elapsed:7.1f}s  per-user={elapsed / n:6.2f}s",
            flush=True,
        )

    if args.cprofile:
        n = max(args.users)
        print(f"\ncProfile of users={n}:")
        profiler = cProfile.Profile()
        profiler.enable()
        timed_run(scene, args.device, n)
        profiler.disable()
        stats = pstats.Stats(profiler)
        stats.sort_stats("cumulative").print_stats(25)


if __name__ == "__main__":
    main()
