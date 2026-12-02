# sim_ctrl_interface — Temporal GIS worker

Temporal worker that accepts a YAML map-preparation request, generates a USD
scene from OSM or GML, and uploads outputs to S3-compatible storage.

`GISPrepareMapWorkflow` is a thin orchestrator. Blocking generation, S3 I/O,
filesystem work, and heartbeats run in `gis_prepare_map_activity`.

## Data Flow

```text
Temporal Client (control plane)
  -> GISPrepareMapWorkflow        (thin orchestrator, workflow_prepare_map.py)
    -> gis_prepare_map_activity   (single sync activity, activity_prepare_map.py)
      1. Parse YAML -> GisPrepareMapRequest       (gis_yaml_parser.py + models.py)
      2. Write gis_prepare_map_request.yaml -> tmpdir         (sanitized parsed request)
      3. [GML only] Download S3 inputs -> tmpdir  (s3_client.download_s3_keys_to_dir)
      4. generate_usd_map()                      (map_generator.py -> aodt_py.jobs.{osm,gml}.run())
      5. Validate generated USD                  (tmpdir/sim, tmpdir/viz, tmpdir/sim/master.usd)
      6. upload_folder_to_s3()                   (recursive S3 upload, skips .gml inputs)
  -> Returns GISResult { s3_url, request_id, success, message }
```

## Request Shape

The Temporal workflow argument is a YAML string. `task_type` may be lower-case in
YAML (`osm`, `gml`); the parser normalizes it for the `TaskType` enum.

```yaml
task_type: osm
request_id: osm-001
s3_config:
  bucket: warehouse
  folder_key: output/maps/osm-001
  endpoint_url: http://local-s3:9000
  region: us-east-1
osm_task:
  coords: [139.740, 35.660, 139.750, 35.670]
  include_elevation: true
```

```yaml
task_type: gml
request_id: gml-001
s3_config:
  bucket: warehouse
  folder_key: output/maps/gml-001
  endpoint_url: http://local-s3:9000
  region: us-east-1
gml_task:
  input_files:
    - demo_gis_aerial/53393597_bldg_6697_2_op.gml
    - demo_gis_aerial/53393598_bldg_6697_2_op.gml
  include_elevation: true
```

For GML, `input_files` are S3 object keys in `s3_config.bucket`. They are
downloaded to `tmpdir/_gml_inputs`, rewritten to local paths, passed to the GML
job runner, and then excluded from final output upload. `epsg_in` is optional:
the CRS is read from each file's `srsName`; set it only to override that
declaration or when `srsName` is absent.

Successful requests also upload `gis_prepare_map_request.yaml` at the root of
the configured S3 output prefix. The sidecar is generated from the parsed
`GisPrepareMapRequest`, not the raw input YAML, and inline S3 credentials are
redacted before upload.

## Error Semantics

| Error type | Examples | Behavior |
|---|---|---|
| Business/input error | Bad YAML, missing required fields, task/type mismatch, invalid job input, missing GML S3 key | `GISResult(success=False)`, workflow COMPLETED |
| Infra/runtime error | USD generation crash, S3 connection/credential failure, fatal S3 config error such as `NoSuchBucket` | Exception propagated, workflow FAILED |

Important nuance: `ValueError` is treated as a business/input failure after
parsing and during generation/download. Non-`ValueError` job failures are wrapped
as `RuntimeError` in `map_generator.py`.

## Module Map

| File | Role |
|---|---|
| `models.py` | JSON-serializable dataclasses for Temporal payloads/results: `TaskType`, `GisPrepareMapRequest`, `OSMTask`, `GMLTask`, `S3UploadConfig`, `GISResult`. Uses OmegaConf `MISSING` for required fields. |
| `gis_yaml_parser.py` | `yaml.safe_load` -> OmegaConf structured merge -> dataclass object. Normalizes `task_type` to enum member names, enforces exactly one task matching the selected type, and serializes sanitized parsed requests for upload sidecars. |
| `map_generator.py` | Adapter from `GisPrepareMapRequest` to `aodt_py.jobs.osm.run()` or `aodt_py.jobs.gml.run()`. Drops `None` values, sets `dir` to the temp output directory, calls `_resolve_dir_layout()`, preserves `ValueError`, wraps other exceptions. |
| `s3_client.py` | Builds boto3 clients, uploads output folders with per-file ContentType/ContentEncoding ExtraArgs, skips `.gml` files on upload, and downloads GML source keys into a staging directory. Uses explicit credentials when provided; otherwise boto3's default chain. |
| `activity_prepare_map.py` | Sync Temporal activity. Parses YAML, writes the sanitized request sidecar via `gis_yaml_parser.write_gis_request_yaml_for_upload()`, optionally downloads/re-writes GML inputs, runs generation and upload through `_run_blocking_with_heartbeats()`, validates `sim/`, `viz/`, and `sim/master.usd`, and applies business-vs-infra error semantics. Includes an `ActivityEnvironment` CLI for local testing. |
| `workflow_prepare_map.py` | Workflow type `gis_prepare_map_wf`. Executes the single activity with 60 minute start-to-close timeout, 2 minute heartbeat timeout, `maximum_attempts=1`, and non-retryable `RuntimeError`/`ValueError`. Includes a local workflow test-server CLI. |
| `worker.py` | Production entrypoint and console script target (`aodt-gis-worker`). Connects to Temporal, registers workflow/activity, polls task queue `gis-prepare-map`, and drains gracefully on first SIGINT/SIGTERM. |

## Invariants

- Keep `GISPrepareMapWorkflow` as orchestration only. Put non-deterministic work
  in activities, not workflow code.
- The activity is sync (`def`), so any Temporal worker or workflow test that
  registers it must provide a `ThreadPoolExecutor` as `activity_executor`.
- Heartbeats must happen from the activity context thread. `_run_blocking_with_heartbeats`
  runs blocking work on a daemon thread while the activity thread sends heartbeats.
- Do not re-upload downloaded GML inputs. `upload_folder_to_s3()` intentionally
  filters out `.gml`/`.GML` files under the temp directory.
- `gis_prepare_map_request.yaml` is generated from the parsed
  `GisPrepareMapRequest` before GML input paths are rewritten, and inline S3
  credentials are set to `"Hidden for security"` before upload.
- The output contract is directory-based: generation writes under the temp output
  directory, and validation requires `sim/`, `viz/`, and `sim/master.usd`.
- Preserve the error split: `ValueError` means user/request/business failure;
  `RuntimeError` means workflow failure unless it occurs during YAML parsing.
- `S3UploadConfig.provider` is compatibility metadata and is not used by this
  worker's S3 logic.

## Running Locally

```bash
# Activity only (no Temporal server needed)
python -m aodt_py.sim_ctrl_interface.activity_prepare_map \
  --task osm --s3-endpoint-url http://localhost:9000

# Full workflow (starts local Temporal test server)
python -m aodt_py.sim_ctrl_interface.workflow_prepare_map \
  --task osm --s3-endpoint-url http://localhost:9000

# Production worker (connects to real Temporal)
python -m aodt_py.sim_ctrl_interface.worker \
  --temporal-host localhost:7233 --max-concurrent-activities 2

# Installed console script
aodt-gis-worker --temporal-host localhost:7233
```

## Tests

```bash
pytest src/python/aodt_py/sim_ctrl_interface/tests/
```

Test coverage is organized by contract:

- `test_gis_yaml_parser.py`: schema validation, enum normalization, task/type
  consistency.
- `test_activity_prepare_map.py`: activity success/failure semantics, GML S3
  input preprocessing, heartbeat cancellation.
- `test_s3_client.py`: S3 client validation, upload metadata, `.gml` upload
  filtering, GML download error classification.
- `test_map_generator.py`: `ValueError` preservation and runtime wrapping.
- `test_workflow_prepare_map.py`: Temporal workflow completion/failure behavior
  with a local test server.
