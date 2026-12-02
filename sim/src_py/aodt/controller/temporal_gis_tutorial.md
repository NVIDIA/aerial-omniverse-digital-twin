# Temporal + GIS Local Tutorial

This tutorial captures the local workflow for running `asim_em` with a local
Temporal server and a separately launched GIS worker from `asim_gis`.

It assumes:

- the `asim_em` repo is at `<path-to-asim_em>` (e.g. `~/asim_em`)
- the `asim_gis` repo is at `<path-to-asim_gis>` (e.g. `~/asim_gis`)
- you want the default local Docker network layout (`aodt_${USER}_default`)

Substitute the placeholders throughout, or export them once in your shell:

```bash
export ASIM_EM=~/asim_em
export ASIM_GIS=~/asim_gis
```

If you use a different `COMPOSE_PROJECT_NAME`, update the `AODT_NETWORK` value
in section 2 accordingly (see the note there).

## 1. Start the AODT stack from `asim_em`

From the `asim_em` repo root:

```bash
cd $ASIM_EM
GPU=0 ./docker/up.sh --devel
```

What this does:

- starts the local support services, including Temporal
- creates the reusable devel container on first run
- reuses the same devel container on later `./docker/up.sh --devel ...` calls
- injects `TEMPORAL_HOST=temporal:7233` into the devel container

You can verify that inside the devel container with:

```bash
cd $ASIM_EM
GPU=0 ./docker/up.sh --devel printenv TEMPORAL_HOST
```

Expected output:

```text
temporal:7233
```

## 2. Launch the GIS container from `asim_gis`

The GIS worker stays in `asim_gis`, because it still needs repo-specific
bootstrap steps.

From the `asim_gis` repo root:

```bash
cd $ASIM_GIS
AODT_NETWORK=aodt_${USER}_default docker compose -f docker-compose-gis-worker.yaml up -d
```

If you are not using the default `COMPOSE_PROJECT_NAME=aodt_$USER` in
`asim_em`, point `AODT_NETWORK` at the matching Compose network:

```bash
AODT_NETWORK=${COMPOSE_PROJECT_NAME}_default
```

Then open a shell in the GIS container:

```bash
docker exec -it c_${USER}_gis_container bash
```

## 3. Bootstrap the GIS Python environment
For now, local test can directly run `aodt-gis-worker --temporal-host temporal:7233` after entering the GIS container. If not working, the following workaround can help.

Inside the GIS container, run:

```bash
python3 -c 'from pathlib import Path; p=Path("/usr/src/connect-samples/_build/linux-x86_64/release/python/attrs-22.1.0.dist-info/METADATA"); p.parent.is_dir() and (p.exists() or p.write_text("\n".join(["Metadata-Version: 2.1", "Name: attrs", "Version: 22.1.0", "Summary: Patched metadata for pip compatibility", ""]), encoding="utf-8"))' || echo '[WARN] attrs metadata patch failed; continuing'
pip3 install -U pip setuptools wheel -q || echo '[WARN] pip tooling upgrade failed; continuing'
pip3 install -e /src/aodt_gis -q || echo '[WARN] editable install failed; continuing'
```

These steps patch the known `attrs` metadata issue and install the checked-out
`asim_gis` repo in editable mode inside the container.

## 4. Start the GIS worker

Still inside the GIS container:

```bash
aodt-gis-worker --temporal-host temporal:7233 --max-concurrent-activities 2 --log-level INFO
```
At least, run
```bash
aodt-gis-worker --temporal-host temporal:7233
```

When this succeeds, the worker should connect to Temporal and begin polling the
`gis-prepare-map` task queue.

Useful quick checks from inside the GIS container:

```bash
getent hosts temporal local-s3
which aodt-gis-worker
```

`temporal` and `local-s3` should resolve through Docker DNS, and
`aodt-gis-worker` should be on `PATH`.

## 5. Inspect the current Temporal server later

When the `asim_em` stack is running, use the checked-in Temporal admin-tools
service from the `asim_em` repo root.

List namespaces:

```bash
cd $ASIM_EM
COMPOSE_PROJECT_NAME=aodt_$USER docker compose \
  -f docker/compose.yml \
  run --rm temporal-admin-tools \
  operator namespace list --address temporal:7233
```

Describe the default namespace:

```bash
cd $ASIM_EM
COMPOSE_PROJECT_NAME=aodt_$USER docker compose \
  -f docker/compose.yml \
  run --rm temporal-admin-tools \
  operator namespace describe --namespace default --address temporal:7233
```

List workflows in the default namespace:

```bash
cd $ASIM_EM
COMPOSE_PROJECT_NAME=aodt_$USER docker compose \
  -f docker/compose.yml \
  run --rm temporal-admin-tools \
  workflow list --namespace default --address temporal:7233
```

Inspect one workflow by ID:

```bash
cd $ASIM_EM
COMPOSE_PROJECT_NAME=aodt_$USER docker compose \
  -f docker/compose.yml \
  run --rm temporal-admin-tools \
  workflow describe --namespace default --workflow-id gis-<request_id> --address temporal:7233
```

If you want to inspect workflow history:

```bash
cd $ASIM_EM
COMPOSE_PROJECT_NAME=aodt_$USER docker compose \
  -f docker/compose.yml \
  run --rm temporal-admin-tools \
  workflow show --namespace default --workflow-id gis-<request_id> --address temporal:7233
```

## 6. Shut things down

Stop the GIS container:

```bash
cd $ASIM_GIS
AODT_NETWORK=aodt_${USER}_default docker compose -f docker-compose-gis-worker.yaml down
```

Then stop the `asim_em` stack:

```bash
cd $ASIM_EM
./docker/down.sh
```

If you want volumes removed too:

```bash
cd $ASIM_EM
./docker/down.sh -v
```
