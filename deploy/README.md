# Deploy

This directory builds, develops against, and runs the AODT backend stack:
the sim worker, the gis worker, and shared infrastructure (ClickHouse, a local
S3-compatible service implemented by VersityGW, Nessie, Temporal). The
`client/` directory contains the client library used to connect to it;
`viewer/` is a separate web artifact, not part of this stack.

## Prerequisites

- A Linux machine with an NVIDIA GPU
- Docker with the NVIDIA Container Toolkit (see below)
- Docker Compose v2 (CLI plugin) ≥ 2.3 — the legacy standalone `docker-compose` v1 is not supported

### Docker

```bash
# Install Docker from the official repository (includes docker-compose-plugin)
sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo mkdir -p /etc/apt/sources.list.d
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | sudo tee /etc/apt/sources.list.d/docker.list
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker $USER  # allow running docker without sudo (re-login required)
```

### NVIDIA Container Toolkit

Required for GPU access in containers:

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

## Building and starting the stack

Build the images, then start the stack from them — in that order:

```bash
./deploy/build.sh   # 1. build sim (devel+runtime) and gis images from source
./deploy/up.sh      # 2. start the stack from the images just built
```

`./deploy/build.sh` options:

```bash
SKIP_GIS=1 ./deploy/build.sh                         # sim only
DEVEL_IMAGE=aodt-sim-devel:myuser ./deploy/build.sh  # reuse an existing devel image
```

`./deploy/up.sh` auto-detects AWS vs. a local machine (Versity), detects the
machine IP, then brings up the sim worker, gis worker, and infrastructure
services from the images `build.sh` produced.

## Checking the stack

```bash
./deploy/ps.sh
```

A plain `docker compose -f deploy/compose.yml ps` won't find the containers —
it needs the same `COMPOSE_PROJECT_NAME` `deploy/up.sh` used
(`aodt_$USER` by default), or it looks in the wrong project namespace and
reports nothing.

## Stopping the stack

```bash
./deploy/down.sh          # stop containers, keep volumes
./deploy/down.sh -v       # stop containers and remove volumes
```

## Developing against sim

```bash
GPU=7 ./deploy/up.sh --devel                         # interactive sim devel shell with GPU 7
GPU=7 ./deploy/up.sh --devel cmake --build build     # build inside the sim devel container
```

`--devel` launches the devel container via a plain `docker run` (not `compose.aws.yml`),
joined to the same compose network for clickhouse/temporal access. On AWS it skips the
local-only Versity/Nessie env wiring and picks up real S3 credentials from the EC2 instance
profile instead. `--internal` is accepted on AWS but has no effect there — there are no
Versity/Nessie containers to publish or not publish (real S3 is used instead).

## Developing against gis

```bash
./deploy/up.sh --devel-gis                           # interactive gis devel shell (sim runs as the normal runtime worker)
./deploy/up.sh --devel --devel-gis                   # both: sim gets the interactive shell; gis devel
                                                      # container is left running for a separate:
                                                      #   docker exec -it c_aodt_gis_$USER aodt-gis-worker --temporal-host temporal:7233
```

First time (or after a `git clean`), build gis's compiled extensions inside
the container before starting the worker — see the dev tip in
[`gis/container/README.md`](../gis/container/README.md).

## Uploading local data

The local S3 bucket lives in the `versity-data` Docker volume, so it survives
`./deploy/down.sh` and restarts; only `./deploy/down.sh -v` deletes it. The
first `./deploy/up.sh` on a new volume seeds the bucket with the repo's test
data (`sim/tests/s3_test_data`), then uploads the Tokyo demo map
(`resource/demo_tokyo_map.zip`, to `test_data/maps/tokyo`) and the asset pack
(`resource/assets.zip`, to `test_data/assets`). Both archives are Git LFS files
(`git lfs pull`). That second step needs host access to local S3, so
`--internal` skips it: run `./deploy/seed_demo_map.sh` yourself with
`S3_ENDPOINT` set to a reachable local S3 endpoint. After that `up.sh` never
changes the bucket, so your uploads persist.

```bash
./deploy/copy_to_s3.sh ~/my_assets test_data
```

## Uploading data on AWS

On AWS (`IS_AWS=true`, `compose.aws.yml`) `./deploy/up.sh` seeds nothing: it
starts no local S3 and uploads neither the test data nor the Tokyo demo map.
The bucket is whatever `AWS_S3_BUCKET` names (not `aerial-data`), and the
credentials come from the EC2 instance profile. `copy_to_s3.sh` and
`seed_demo_map.sh` only target local S3, so run the AWS CLI on the EC2 host
instead:

```bash
aws s3 sync sim/tests/s3_test_data s3://$AWS_S3_BUCKET/test_data --exclude 'maps/tokyo/*'

# Tokyo demo map: sync the demo_tokyo_map/ folder itself, so sim/ and viz/ land
# directly under the scene_url prefix.
tmp=$(mktemp -d) && unzip -q resource/demo_tokyo_map.zip -d "$tmp"
aws s3 sync "$tmp/demo_tokyo_map" s3://$AWS_S3_BUCKET/test_data/maps/tokyo
```

Syncing `$tmp` instead would add an extra `demo_tokyo_map/` path segment, which
causes the `NoSuchKey` error described under [Getting a map for the example
scenarios](#getting-a-map-for-the-example-scenarios).

## Local S3

The compose service `local-s3` (VersityGW) serves S3 at `http://local-s3:9000`
inside the compose network. `up.sh` publishes its API and WebUI on host ports
`AODT_S3_API_PORT` (default 9000) and `AODT_S3_WEBUI_PORT` (default 9001).
The gateway root account, `s3-init`, Nessie, `copy_to_s3.sh` and the sim and
gis workers (including the `--devel` / `--devel-gis` containers) all use
`AODT_S3_ROOT_USER` / `AODT_S3_ROOT_PASSWORD` (default `aodtadmin` /
`aodtadmin`). The workers receive them as `AWS_ACCESS_KEY_ID` /
`AWS_SECRET_ACCESS_KEY`, so AWS credentials exported in your shell do not reach
the local stack. Clients talking to local S3 pass the same pair, e.g. via
`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` for the client examples.

Upgrading from a stack that used the `minio` or `versity` service: run
`./deploy/down.sh` before pulling this change, otherwise the old container keeps
host ports 9000/9001. A stack upgraded from MinIO starts with an empty
`versity-data` volume (re-seeded by `s3-init`) and leaves the old `minio-data`
volume orphaned. `copy_to_s3.sh` now reads its endpoint from `S3_ENDPOINT`
(formerly `MINIO_ENDPOINT`) and its credentials from `AODT_S3_ROOT_USER` /
`AODT_S3_ROOT_PASSWORD` (formerly `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD`).

See `deploy/up.sh`'s header comment for the full list of environment variables
(ports, AWS settings, image overrides, etc.).

## Getting a map for the example scenarios

Example scenarios like `client/tests/assets/quickstart_interactive.yaml` load
a scene from `gis.scene.scene_url` (e.g. `test_data/maps/tokyo`) in the local S3
`aerial-data` bucket. By default, the first `./deploy/up.sh` on a new volume
uploads the Tokyo demo map there (not with `--internal`). To get a map later
(or a different one), use one of these:

- **Generate one** with `client/examples/example_prepare_map.py`, which drives
  the real GIS `prepare_map` pipeline (OpenStreetMap (OSM) or Geography
  Markup Language (GML)) and uploads the result
  itself. This is the safest option: the pipeline refuses to upload unless
  both `sim/` and `viz/` were produced, so the two can never end up
  out of sync.
- **Use the bundled Tokyo demo map** (`resource/demo_tokyo_map.zip`) for a
  quick start without running the GIS pipeline:

  ```bash
  ./deploy/seed_demo_map.sh
  ```

  The same script also uploads the asset pack (`resource/assets.zip`) to
  `test_data/assets`.

  Whichever way you populate a scene, `sim/` and `viz/` must land as siblings
  directly under the path `scene_url` points at (e.g.
  `test_data/maps/tokyo/sim/` and `test_data/maps/tokyo/viz/`) — nesting one
  under the other, or under an extra path segment, breaks scene metadata and
  tile loading with a `NoSuchKey` error from S3.
