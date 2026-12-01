# Headless E2E Tests

## Overview

These tests run the full simulation pipeline end-to-end in CI without a GUI or
Omniverse Nucleus connection. Each YAML config file defines a complete test case:
scene geometry, RU/UE placement, simulation parameters, and output targets
(ClickHouse, local S3, Nessie).

## Asset and map data

Test configs use S3 paths in the `aerial-data/test_data/` bucket prefix:

```yaml
gis:
  scene:
    scene_url: test_data/maps/tokyo
sim:
  RUs:
    default: test_data/assets/gnb.json
    update:
    - attributes:
        aerial_gnb_fft_size: 4096
        aerial_gnb_subcarrier_spacing: 30.0
      ids:
      - 1
```

At runtime, `s3_handler.py` downloads these from the compose local S3
gateway (`http://local-s3:9000`) into a local cache and rewrites the paths
before the simulation starts. The data is seeded into local S3 by `s3-init` on
compose startup from `tests/s3_test_data/` (checked into the repo via git-lfs).

Test YAMLs are reviewed, checked-in fixtures discovered by the runner through
`tests/headless_e2e/*.yml`. The `2RU_4UE_64T64R` case is skipped by default
because it exceeds the memory available on the default runner.

## Known issue: RRT mobility failure (TC_1RU_1UE_4T4R_1sym)

The CI run fails with:

```
[WARNING]: RRT: No valid path found for manual actor 1, skipping.
[ERROR]: No mobility was generated.
```

The UE in `TC_1RU_1UE_4T4R_1sym.yml` is configured as a manual actor with a
single waypoint and `waypoint_speed: 0.0`. The RRT path planner cannot generate
a trajectory for a UE with zero speed, so mobility fails and the simulation
exits early.

This config value is **identical on `main`** — it is not a regression introduced
by the local-asset migration. It was simply never caught before because the tests
were not run in CI against Nucleus.

### Proposed fix

Change `waypoint_speed` from `0.0` to `2.0` in the affected test configs, which
matches the scenario-level speed bounds already set in the same file:

```yaml
# Scenario level (unchanged)
sim_ue_max_speed: 2.0
sim_ue_min_speed: 2.0

# UE waypoint — change this:
waypoint_speed:
- 0.0   # <-- causes RRT to fail
# to:
waypoint_speed:
- 2.0   # <-- consistent with scenario speed
```

**Question for the team:** was `waypoint_speed: 0.0` intentional (e.g. relying
on a Nucleus-side default or a code path that handled zero speed differently), or
is it simply a copy-paste error from an older config? If the UE was intended to
be stationary, a different mobility mode (not RRT) should be used instead.

### Flaky behavior

The test passes intermittently even with `waypoint_speed: 0.0`, which suggests
that `0.0` may mean "use the scenario default speed" rather than literally zero.
If so, the UE was already moving at 2.0 m/s before our change, and changing the
value to `2.0` may not affect behavior.

The more likely root cause of flakiness is that RRT is a stochastic
path-planning algorithm. Even with `sim_is_seeded: true` / `sim_seed: 100`, if
the seed is not applied to the RRT engine specifically, results vary between
runs. The UE waypoint is placed in a dense urban area and some runs RRT finds a
valid path, others it does not.

**Question for the team:** does the RRT seed produce fully deterministic paths?
If not, a CI test that passes ~70% of the time is not a reliable gate. The fix
would be either ensuring the seed controls RRT fully, or replacing RRT with a
simpler deterministic mobility model in these CI configs.
