# AODT Mobility Model

## Overview

The AODT mobility model generates trajectories for user equipment (UE) and
scatterers moving through a 3D scene. Given terrain and building geometry, it
places actors, plans collision-free routes around obstacles, projects them onto
the terrain, and samples their positions over time.

It is used by NVIDIA Aerial™ Omniverse Digital Twin (AODT) to drive UE motion
during a simulation. It lives in this repository as the self-contained
`mobility/` component: a pip-installable Python library with no dependencies on
its sibling components. Route planning runs on the GPU through NVIDIA Warp.
Results are returned as plain NumPy arrays; the library has no knowledge of its
consumers.

Three engines are available:

| Engine | Motion |
|---|---|
| RRT | Procedural pedestrians (2D, outdoor or indoor) and manual waypoint actors (2D or 3D) |
| SUMO | Vehicles and pedestrians on real road networks |
| GPX | Recorded GPS tracks |

## Requirements

- Python 3.10 or newer
- An NVIDIA GPU with CUDA (route planning is GPU-accelerated)
- SUMO — only for the SUMO engine, and only at run time, so it is not declared as
  a dependency. `pip install eclipse-sumo libsumo sumolib` covers it. That engine
  also shells out to `osmium`, which comes from the `osmium-tool` system package
  rather than PyPI. Its road network is clipped from the loaded map's OSM data:
  `MobilityParams.osm_cache_dir/map.osm`. When that file is absent, any other
  `.osm` / `.pbf` files below the directory (a compressed copy, per-tile
  extracts) are merged into it once; failing that it is downloaded once from
  Overpass for `MobilityParams.map_extent`. Without either parameter, or when
  that whole-map download is not possible (map over the Overpass area limit,
  server or network failure), each spawn zone is fetched from Overpass
  separately, and when that fails too the error says where OSM data can be
  supplied offline. `AODT_SUMO_OSM_SOURCE_FILE` names a local extract that
  overrides all of this.

## Install

```bash
pip install -e .            # use the library
pip install -e ".[dev]"     # develop (adds pytest, black, flake8, pylint, mypy)
```

## Usage

```python
import numpy as np
from mobility_model import MobilityManager, MobilityParams, SpawnZone

rng = np.random.default_rng(0)
ring = np.array([[-500, -500, 0], [500, -500, 0], [500, 500, 0], [-500, 500, 0]])

# trimesh.Trimesh meshes of the map: the ground, the interior floors of the
# buildings (indoor users walk on them) and the building exteriors
ground: trimesh.Trimesh = ...
floors: list[trimesh.Trimesh] = [...]
buildings: list[trimesh.Trimesh] = [...]

params = MobilityParams(
    terrain_mesh=[ground, *floors],     # every surface an actor can stand on (RRT users)
    ground_mesh=[ground],               # the ground alone: GPX tracks and SUMO actors stand on it
    building_meshes=buildings,
    num_procedural_outdoor_2d_users=8,
    duration=30.0,
    interval=0.5,
    spawn_ring=ring,
    global_spawn_zone=SpawnZone.from_ring(ring, rng),
    rng=rng,
)

users, scatterers = MobilityManager(params).generate_mobility()

for user in users:
    for batch in user.batches:
        batch.samples                       # (m, 10) array, columns per SMP
```

Each sample row holds a timestamp, position, orientation, speed, azimuth offset
and mechanical tilt. Column indices are defined by `SMP` for samples and `WP`
for waypoints. Failures raise `MobilityError`.

## Test

```bash
pytest tests/
```

The tests need a CUDA device. To run them in the AODT sim devel container,
from this directory:

```bash
source ../sim/container/setup.sh
docker run --rm --gpus all -v "$PWD":/mobility -w /mobility \
  "${AODT_REGISTRY:+${AODT_REGISTRY}/}${AODT_IMAGE_BASE_NAME}-devel:${AODT_VERSION_TAG:-latest}" \
  pytest tests/ -v
```

## Layout

```
mobility_model/
├── model.py      array layouts (WP, SMP), Batch, actor containers
├── spawn.py      SpawnZone -- where actors are placed
├── config.py     MobilityParams, MobilityError
├── manager.py    MobilityManager -- engine selection and orchestration
├── utils.py      coordinate transforms, trajectory sampling, terrain projection
├── engines/      rrt/, sumo/, gpx/
└── adapters/     consumer-specific conversions (aodt: the simulator's C++ types)
```

`model.py` depends on NumPy and the standard library only. It is the data
contract every engine produces, so anything needing a third-party library
belongs elsewhere.

Dependency versions live in `pyproject.toml` and nowhere else. Floors are what
the code is known to work against; ceilings exclude the next major version,
which has not been validated.

## NVIDIA AI Aerial™

The mobility model is part of NVIDIA Aerial™ Omniverse Digital Twin, itself part
of [NVIDIA AI Aerial™](https://developer.nvidia.com/industries/telecommunications/ai-aerial),
a portfolio of accelerated computing platforms, software and tools to build,
train, simulate, and deploy AI-native wireless networks. Learn more in the
[AI Aerial™ Documentation](https://docs.nvidia.com/aerial/index.html).

Visit the [NVIDIA 6G Developer Program](https://developer.nvidia.com/6g-program)
for software releases, 6G events and technical training for AI Aerial™.
