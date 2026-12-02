# AODT Sim

## Container Images

Two images are produced from this repo:

| Image | Tag (local) | Tag (registry) | Contents |
|---|---|---|---|
| Devel | `aodt-sim-devel:$USER` | `aodt-sim-devel:1.5.0` | Build toolchain, all runtime deps |
| Runtime | `aodt-sim-runtime:$USER` | `aodt-sim-runtime:1.5.0` | Minimal runtime, aodt wheel only |

### Build images locally

```bash
# Build devel image
./container/build.sh
```

The devel image is built from the committed `container/Dockerfile.devel`, generated via
[hpccm](https://github.com/NVIDIA/hpc-container-maker) from `container/aodt_sim_devel_recipe.py`
(see that file's header for the regenerate command). CI's `sim:check-dockerfile-in-sync` job
fails the MR if the two drift out of sync.

```bash
# Build the runtime (worker) image — compiles the aodt wheel then packages it.
# DEVEL_IMAGE is required (no default): build one first, or use the
# registry devel image if you have access.
./container/build.sh                                      # build a devel image first
DEVEL_IMAGE=aodt-sim-devel:$USER ./container/build_runtime.sh
```

See `../deploy/build.sh` for the one-command entry point that builds this
image plus gis's, for running the full stack.

---

## Getting the source



Download the prebuilt EM solver and calibration binaries from NGC. The EM solver and
calibration sources are not part of this repository; the build expects their shared
libraries and headers in `sim/external/aerial_emsolver_api/`.

NOTICE: The EM solver is downloaded separately from NGC and is provided under the
NVIDIA Aerial Pre-Release License, which is available at
https://developer.download.nvidia.com/aerial/nvidia-aerial-pre-release-license.pdf.
`scripts/get_emsolver.sh` prints this notice before it downloads.

```bash
# Needs curl; no NGC account or API key is required.
scripts/get_emsolver.sh
```

**Run this after cloning and before building with `cmake` or `sim/container/build.sh`.**
`sim/container/build_runtime.sh` (and therefore `deploy/build.sh`) runs the download
automatically if the binaries are missing. The script fetches the version
recorded in `sim/external/EMSOLVER_NGC_VERSION`; re-run it after pulling changes that update
that file.

---

## Local Development

### Start the full stack (runtime worker + infrastructure)

Run from the repo root — `deploy/` is the single build+run entry point for
the whole stack (sim worker, gis worker, shared infrastructure), not just sim:

```bash
# Build runtime image first (once, or after code changes)
./deploy/build.sh

# Start infra (ClickHouse, local S3, Nessie) + worker (pulls registry image by default)
./deploy/up.sh

# Use a locally built runtime image instead
RUNTIME_IMAGE=aodt-sim-runtime:$USER ./deploy/up.sh

# Stop and remove containers
./deploy/down.sh
```

### Launch a devel shell

`container/run.sh` is the simplest way to get an interactive shell with the source tree mounted:

```bash
# Build the devel image first (once)
./container/build.sh

# Open a shell (mounts the current directory into the container)
IMAGE=aodt-sim-devel:$USER ./container/run.sh

# Run a single command
IMAGE=aodt-sim-devel:$USER ./container/run.sh cmake --build build
```

Alternatively, use (from the repo root) `deploy/up.sh` to launch a devel shell alongside the full infrastructure stack (ClickHouse, local S3, Nessie):

```bash
# Interactive shell with GPU 0
GPU=0 ./deploy/up.sh --devel

# Run a command directly
GPU=0 ./deploy/up.sh --devel cmake --build build

# Use a locally built devel image
DEVEL_IMAGE=aodt-sim-devel:$USER GPU=0 ./deploy/up.sh --devel
```

---

## Build & Test

### CMake configure and build

Inside the devel container:

```bash
cmake -Bbuild -GNinja \
  -DPROFILING_ENABLED=ON -DNVTX_ENABLED=ON -DENABLE_NVTX=ON \
  -DBUILD_ASIM_TESTS=ON -DENABLE_CCACHE=OFF \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
```

### Run all MR tests

```bash
# From repo root inside the container
./mr_tests.sh
```

### Run E2E tests only

```bash
./tests/headless_e2e/run_e2e_tests.sh
```


---

## Infrastructure Service URLs

When running via `../deploy/up.sh` or with `COMPOSE_PROJECT_NAME=aodt_$USER`, service
names resolve via the compose network:

| Service | URL |
|---|---|
| ClickHouse | `clickhouse:9000` |
| Local S3 (VersityGW) | `http://local-s3:9000` |
| Nessie (Iceberg REST) | `http://nessie:19120/iceberg` |

These are also exposed as environment variables inside the devel container:
`CLICKHOUSE_URL`, `S3_ENDPOINT`, `NESSIE_URI`.

