# Container scripts

| Script | Purpose |
|--------|---------|
| `Dockerfile` (`gis/Dockerfile`) | Image definition. Build with `docker build` from the `gis/` directory. |
| `asim_gis_recipe.py` | hpccm recipe that generates that Dockerfile. |
| `build.sh` | Build `aodt-gis` from the committed Dockerfile |
| `run.sh` | Launch an interactive container with the repo mounted (bash) |
| `docker-compose.yml` | Local dev stack: Temporal + local S3 (VersityGW) + aodt-gis worker |
| `setup.sh` | Shared variables (`AODT_VERSION_TAG`, `AODT_REGISTRY`, `AODT_IMAGE_BASE_NAME`) |

## Image

`aodt-gis` is a single self-contained image: it includes the full build toolchain
(OpenUSD, CMake, all Python dependencies) and the pre-built source tree baked in
at `/src/aodt_gis`.

## Common commands

### Linux / macOS

```bash
# Build the image locally (as aodt-gis:$USER)
docker build -t aodt-gis:$USER .
# or: ./container/build.sh

# Interactive shell with the host repo mounted
IMAGE=aodt-gis:$USER ./container/run.sh

# Run tests against the baked-in tree (no bind mount)
docker run --rm aodt-gis:$USER ./mr_tests.sh
```

### Windows (PowerShell)

```powershell
docker build -t aodt-gis:$env:USERNAME .
docker run --rm -it -v ${PWD}:/src/aodt_gis -w /src/aodt_gis aodt-gis:$env:USERNAME
docker run --rm aodt-gis:$env:USERNAME ./mr_tests.sh
```

> **Dev tip:** `run.sh` (and the `-v` form above) mounts the host repo at
> `/src/aodt_gis`, overlaying the baked-in source — including the baked-in
> `build/` directory, so compiled extensions like `pycitygml` are gone until
> you build them yourself. First time (or after a `git clean`), from
> `/src/aodt_gis` inside the container:
> ```bash
> cmake -Bbuild
> cmake --build build -j$(nproc)
> ```
> `build/` then lives on your host disk (bind-mounted, gitignored) and
> persists across container restarts/recreation — only the first build (or a
> real source change) needs this; `aodt-gis-worker` will otherwise fail with
> `ModuleNotFoundError: No module named 'pycitygml'`.

If you change `asim_gis_recipe.py`, regenerate `gis/Dockerfile` from the `gis/` directory:

```bash
hpccm --recipe container/asim_gis_recipe.py --format docker > Dockerfile
```

## Running the local dev stack

`container/docker-compose.yml` spins up Temporal, local S3 (`local-s3`, VersityGW), and the aodt-gis worker together.
Build the image first, then use standard compose commands:

```bash
# Build the image
./container/build.sh

# Start everything
docker compose -f container/docker-compose.yml up -d

# Follow logs
docker compose -f container/docker-compose.yml logs -f

# Stop and remove containers
docker compose -f container/docker-compose.yml down
```

The local S3 service (`local-s3`, VersityGW) defaults to `aodtadmin`/`aodtadmin`. The embedded WebUI listens on
container port 9001 and is not published by this compose file. Override credentials
via `AODT_S3_ROOT_USER` / `AODT_S3_ROOT_PASSWORD` in your environment; the gateway, the
worker and `run.sh` containers joined to a compose network all use this pair (the worker
and `run.sh` containers receive it as `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`).

## CI variables

| Variable | Default | Description |
|----------|---------|-------------|
| `AODT_VERSION_TAG` | empty (build.sh/run.sh fall back to `latest`, a shared tag) | Image version tag — set your own (e.g. `$USER`) for a non-shared tag (see `deploy/setup.sh`) |
| `AODT_REGISTRY` | set internally by default; empty on a published/external checkout | Registry prefix (see `deploy/setup.sh`) |
| `PUSH_CONTAINER` | `0` | Set to `1` to push after build |
| `NO_CACHE` | unset | Set to `1` to build with `--no-cache` |
