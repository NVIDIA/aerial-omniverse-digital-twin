# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""S3 asset and map download handler.

Downloads S3-hosted assets and maps to local cache, then rewrites
paths in SimConfigContainer so downstream code sees only local files.
"""

# pylint: disable=too-many-lines

from dataclasses import dataclass, asdict, replace
import tempfile
from pathlib import Path
import hashlib
import logging
import os
import shutil
import time
import uuid
from typing import Callable, List, cast, Optional
from urllib.parse import urlsplit
from botocore.client import BaseClient
import yaml
from aodt.database.parquet_config import S3Config, S3Provider
from aodt.database.parquet_config_helpers import (
    sim_config_parquet_to_parquet_export_config,
)
from aodt.fetcher.sim_config_parser import (
    SimConfigBase,
    SimConfigContainer,
    SimConfigS3,
    SimConfigPanel,
    SimConfigNode,
)
from aodt.fetcher.utils import SIM_CONFIG_YAML_KEY_NAMES
from aodt.calibration.models import SimConfigCalibration, require_codebook_path
from aodt.utils.return_wrapper import Result, Success, Failure


_DEFAULT_ASSET_CACHE = os.environ.get("AODT_ASSET_CACHE_DIR", "/tmp/aodt_cache/assets")
_DEFAULT_MAP_CACHE_BASE = os.environ.get("AODT_MAP_CACHE_DIR", "/tmp/aodt_cache/maps")
_DEFAULT_SIM_CACHE_BASE = os.environ.get("AODT_SIM_CACHE_DIR", "/tmp/aodt_cache/sims")
# Warp's compiled mobility kernels, next to the assets and maps: the one
# location that already persists across runs (see mobility_model.utils)
_DEFAULT_WARP_CACHE = os.path.join(os.path.dirname(_DEFAULT_ASSET_CACHE), "warp")

_MAX_RETRIES = 3
_RETRY_BACKOFF_S = 2.0

# Map content that the simulator never reads and therefore never downloads.
# Texture folders can sit at any depth (e.g. under buildings/ or terrain/),
# so matching is done on every path component of the key relative to the
# map's sim/ prefix. Directory names are matched case-insensitively.
_MAP_EXCLUDED_DIR_NAMES = ("textures",)
_MAP_EXCLUDED_FILE_SUFFIXES = (".textures.usdz",)

_PUBLIC_S3_ENDPOINT_ENV = "AODT_PUBLIC_S3_ENDPOINT"
_PUBLIC_NESSIE_URI_ENV = "AODT_PUBLIC_NESSIE_URI"
# Hosts that denote the internal/self object store or Iceberg catalog. Each is
# rewritten to its public endpoint when one is available. Loopback names cover
# single-host configs; routable IPs and other DNS names are left untouched (the
# config owner is responsible for supplying externally meaningful values there).
_LOOPBACK_HOSTNAMES = ("localhost", "127.0.0.1", "::1")
_LOCAL_S3_INTERNAL_HOSTNAMES = ("local-s3", *_LOOPBACK_HOSTNAMES)
_NESSIE_INTERNAL_HOSTNAMES = ("nessie", *_LOOPBACK_HOSTNAMES)


def warp_kernel_cache_root() -> str:
    """Return the directory Warp's compiled kernels are kept in across runs."""
    return _DEFAULT_WARP_CACHE


def normalize_s3_dir_prefix(prefix: str) -> str:
    """Return an exact S3 directory prefix that includes nested objects."""
    if not prefix:
        return ""
    return prefix.rstrip("/") + "/"


def _get_cache_dir(cache_dir_prefix: Path, target: str) -> str:
    """Return a deterministic local cache directory for a target URL.

    Uses uuid5(NAMESPACE_URL, target) so the same target always maps to the
    same local directory, enabling download-once caching.
    """
    t_uuid = uuid.uuid5(uuid.NAMESPACE_URL, target)
    return str(cache_dir_prefix / str(t_uuid))


def sim_s3_to_s3config(cfg: SimConfigS3) -> S3Config:
    """Convert a SimConfigS3 (YAML parser layer) to S3Config (runtime layer).

    This lets us reuse S3Config.get_boto3_client() and credential resolution.
    """
    return S3Config(
        endpoint_url=cfg.endpoint_url,
        bucket=cfg.bucket,
        nodes=cfg.nodes,
        access_key=cfg.access_key,
        secret_key=cfg.secret_key,
        provider=S3Provider(cfg.provider),
        region=cfg.region,
        use_ssl=cfg.use_ssl,
    )


_REDACTED_VALUE = ""
_POST_CAL_SUBMITTED_YAML = "sim_config_submitted_cal.yml"
_POST_CAL_CALIBRATED_YAML = "sim_config_calibrated.yml"


def _redact_s3_credentials(s3c: object) -> None:
    """Redact inline access credentials from one S3 config mapping."""
    if not isinstance(s3c, dict):
        return

    for key in ("access_key", "secret_key"):
        if s3c.get(key):
            s3c[key] = _REDACTED_VALUE


def redact_inline_credentials_in_yaml(yaml_str: str) -> str:
    """Return re-dumped YAML data with inline S3 credentials redacted."""
    data = yaml.safe_load(yaml_str)
    if not isinstance(data, dict):
        return yaml.safe_dump(data, sort_keys=False)

    db = data.get("db")
    if isinstance(db, dict):
        _redact_s3_credentials(db.get("s3_config"))

        pe = db.get("parquet_export")
        if isinstance(pe, dict):
            for s3c in pe.get("s3_configs") or []:
                _redact_s3_credentials(s3c)

    return yaml.safe_dump(data, sort_keys=False)


def _is_internal_http_url(value: object, hostnames: tuple[str, ...]) -> bool:
    """Return True for a plain-http URL whose exact host is one of `hostnames`."""
    if not isinstance(value, str):
        return False
    parsed = urlsplit(value)
    return parsed.scheme == "http" and parsed.hostname in hostnames


def _externalize_endpoint(
    config: object,
    key: str,
    hostnames: tuple[str, ...],
    public_url: Optional[str],
    env_var: str,
) -> None:
    """Replace one internal-service URL with its public endpoint, in place."""
    if not isinstance(config, dict):
        return
    value = config.get(key)
    if not _is_internal_http_url(value, hostnames):
        return
    if not public_url:
        logging.warning(
            f"Keeping internal {key}={value!r}; {env_var} is unset. The uploaded "
            "sidecar will not be reachable from other hosts."
        )
        return
    config[key] = public_url


def externalize_internal_service_urls_in_yaml(yaml_str: str) -> Result[str]:
    """Replace internal local-S3/Nessie URLs with host-reachable endpoints.

    Only plain-http URLs whose exact hostname is ``local-s3``/``nessie`` or a
    loopback name (``localhost``/``127.0.0.1``/``::1``) are replaced — S3
    endpoints to ``AODT_PUBLIC_S3_ENDPOINT`` and the REST Iceberg catalog to
    ``AODT_PUBLIC_NESSIE_URI`` — and only when the matching public endpoint
    environment variable is set. Absent or empty public values keep the internal
    URL and log a warning. Routable IPs, AWS, custom DNS names, and https values
    stay unchanged. Returns ``Failure`` only when the YAML cannot be parsed or
    serialized.
    """
    try:
        public_s3_endpoint = os.environ.get(_PUBLIC_S3_ENDPOINT_ENV)
        public_nessie_uri = os.environ.get(_PUBLIC_NESSIE_URI_ENV)

        data = yaml.safe_load(yaml_str)
        if not isinstance(data, dict):
            return Success(yaml.safe_dump(data, sort_keys=False))

        db = data.get("db")
        if isinstance(db, dict):
            _externalize_endpoint(
                db.get("s3_config"),
                "endpoint_url",
                _LOCAL_S3_INTERNAL_HOSTNAMES,
                public_s3_endpoint,
                _PUBLIC_S3_ENDPOINT_ENV,
            )

            pe = db.get("parquet_export")
            if isinstance(pe, dict):
                for s3c in pe.get("s3_configs") or []:
                    _externalize_endpoint(
                        s3c,
                        "endpoint_url",
                        _LOCAL_S3_INTERNAL_HOSTNAMES,
                        public_s3_endpoint,
                        _PUBLIC_S3_ENDPOINT_ENV,
                    )
                iceberg = pe.get("iceberg")
                if isinstance(iceberg, dict) and iceberg.get("catalog_type") == "rest":
                    _externalize_endpoint(
                        iceberg,
                        "catalog_uri",
                        _NESSIE_INTERNAL_HOSTNAMES,
                        public_nessie_uri,
                        _PUBLIC_NESSIE_URI_ENV,
                    )

        return Success(yaml.safe_dump(data, sort_keys=False))
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to externalize internal service URLs in YAML: {exc}")
        return Failure(-1)


def redact_submitted_sim_config_yaml(yaml_str: str) -> Result[str]:
    """Prepare the submitted sim config YAML sidecar before uploading to S3.

    Unified before-upload transform: redact inline S3 credentials, then
    externalize exact internal local-S3/Nessie URLs to host-reachable endpoints.
    Returns ``Failure`` only when the YAML cannot be parsed or serialized.
    """
    try:
        redacted = redact_inline_credentials_in_yaml(yaml_str)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to redact submitted sim config YAML: {exc}")
        return Failure(-1)
    return externalize_internal_service_urls_in_yaml(redacted)


def _pick_export_s3_config(
    sim_config: SimConfigContainer,
) -> Result[Optional[S3Config]]:
    """Return parquet export S3Config using runtime conversion rules."""
    match sim_config_parquet_to_parquet_export_config(sim_config.db.parquet_export):
        case Success(value=None):
            return Success(None)
        case Success(value=parquet_export_config):
            if not parquet_export_config:
                logging.error(
                    "Successfully converted parquet export config, but it is None."
                )
                return Failure(-1)
            return Success(parquet_export_config.s3_config)
        case Failure(code=c):
            return Failure(c)


@dataclass(frozen=True)
class SimConfigYamlSidecarUrls:
    """Uploaded sim config YAML sidecar display URL."""

    submitted: str


def _upload_yaml_sidecar(
    client: BaseClient,
    s3_config: S3Config,
    key: str,
    redacted_yaml: str,
) -> str:
    """Upload one redacted YAML sidecar and return its display URL."""
    client.put_object(
        Bucket=s3_config.bucket,
        Key=key,
        Body=redacted_yaml.encode("utf-8"),
        ContentType="application/yaml",
    )
    return f"{s3_config.get_s3_url_prefix()}/{key}"


def _hide_s3_credentials(sim_config: SimConfigContainer) -> Result[None]:
    """Hide S3 credentials in the SimConfig."""
    if sim_config.db.s3_config.access_key:
        sim_config.db.s3_config.access_key = _REDACTED_VALUE
    if sim_config.db.s3_config.secret_key:
        sim_config.db.s3_config.secret_key = _REDACTED_VALUE
    if sim_config.db.parquet_export:
        pe = sim_config.db.parquet_export
        for s3_config in pe.s3_configs:
            if s3_config.access_key:
                s3_config.access_key = _REDACTED_VALUE
            if s3_config.secret_key:
                s3_config.secret_key = _REDACTED_VALUE
    return Success(None)


def handle_post_cal_sim_config_upload(  # pylint: disable=too-many-return-statements
    sim_config: SimConfigContainer,
    cfg_type: str,
    s3_prefix: str,
    s3_config: Optional[S3Config] = None,
) -> Result[None]:
    """Handle post-calibration SimConfig upload.

    Upload target defaults to ``sim_config.db.s3_config``; callers with an
    explicit export config (e.g. calibration finalize) pass ``s3_config``.
    """
    if s3_config is None:
        if not sim_config.db.s3_config.bucket:
            logging.error("S3 bucket is empty in SimConfig configuration.")
            return Failure(-1)
        s3_config = sim_s3_to_s3config(sim_config.db.s3_config)

    if not s3_config.bucket:
        logging.error("S3 bucket is empty in the upload configuration.")
        return Failure(-1)

    try:
        client = s3_config.get_boto3_client()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to create S3 client for YAML upload: {exc}")
        return Failure(-1)

    match _hide_s3_credentials(sim_config):
        case Success():
            pass
        case _:
            return Failure(-1)

    match cfg_type:
        case "submitted":
            yaml_filename = _POST_CAL_SUBMITTED_YAML
            data = asdict(replace(sim_config, cal=None))
            if sim_config.cal is not None:
                data["cal"] = sim_config.cal.to_yaml_dict()
            cal_section = data.get("cal")
            if isinstance(cal_section, dict):
                cal_section.pop("coordinate_transformer", None)
        case "calibrated":
            yaml_filename = _POST_CAL_CALIBRATED_YAML
            sim_config.db.sim_id = f"{sim_config.db.sim_id}_calibrated"
            data = asdict(replace(sim_config, cal=None))
            # No cal section at all: a cal key switches a run into calibration
            # mode and the schema needs cal.output, so this file must stay a
            # plain simulation config. No codebook path survives here either
            # way: an ingested one stays where the user wrote it, in the
            # submitted sidecar's cal.beams, and a trained codebook lives
            # under Calibrated/Codebooks, never in a yaml.
            data.pop("cal", None)
        case _:
            logging.error(f"Invalid cfg_type: {cfg_type}")
            return Failure(-1)

    with tempfile.TemporaryDirectory() as tmp_dir:
        yaml_path = Path(tmp_dir) / yaml_filename
        try:
            with yaml_path.open("w", encoding="utf-8") as yaml_file:
                yaml.safe_dump(data, yaml_file, sort_keys=False)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logging.error(f"Failed to write post-calibration SimConfig YAML: {exc}")
            return Failure(-1)

        match upload_folder_to_s3(client, s3_config.bucket, tmp_dir, s3_prefix):
            case Success():
                pass
            case Failure(code=_):
                logging.error(
                    "Failed to upload post-calibration SimConfig YAML "
                    f"{yaml_path} to s3://{s3_config.bucket}/{s3_prefix}/{yaml_filename}"
                )
                return Failure(-1)

    return Success(None)


def upload_sim_config_yaml_to_s3(  # pylint: disable=too-many-return-statements
    sim_config_yaml_str: str,
    sim_config: SimConfigContainer,
) -> Result[Optional[SimConfigYamlSidecarUrls]]:
    """Upload the redacted submitted sim config YAML sidecar."""
    # Avoid overwriting the YAML submitted in simulation run.
    if sim_config.cal:
        logging.debug("Skipping sim config YAML sidecar upload in calibration mode.")
        return Success(None)

    match _pick_export_s3_config(sim_config):
        case Success(value=None):
            logging.warning(
                "No parquet_export S3 config in YAML; "
                "skipping sim config YAML sidecar upload"
            )
            return Success(None)
        case Success(value=s3_config):
            if s3_config is None:
                logging.error(
                    "Successfully picked parquet-export S3 config, but it is None."
                )
                return Failure(-1)
        case Failure(code=_):
            logging.error("Failed to build parquet-export S3 config for YAML upload")
            return Failure(-1)

    sim_id = sim_config.db.sim_id
    submitted_key = f"{sim_id}/{SIM_CONFIG_YAML_KEY_NAMES.submitted}"

    try:
        match redact_submitted_sim_config_yaml(sim_config_yaml_str):
            case Success(value=submitted_yaml):
                pass
            case Failure(code=code):
                logging.error("Failed to prepare submitted sim config YAML sidecar")
                return Failure(code)
        client = s3_config.get_boto3_client()
        submitted_url = _upload_yaml_sidecar(
            client,
            s3_config,
            submitted_key,
            submitted_yaml,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logging.error(
            f"Failed to upload sim config YAML sidecar to bucket {s3_config.bucket}: {exc}",
        )
        return Failure(-1)

    logging.info(f"Uploaded sim config YAML sidecar to {submitted_url}")
    return Success(SimConfigYamlSidecarUrls(submitted=submitted_url))


def download_s3_file(
    client: BaseClient,
    bucket: str,
    key: str,
    dest_path: str,
    max_attempts: int = _MAX_RETRIES,
) -> Result[None]:
    """Download a single S3 object to a local file path.

    Args:
        client: boto3 S3 client (from S3Config.get_boto3_client())
        bucket: S3 bucket name
        key: Full S3 object key (e.g. "geojson_folder/veg.geojson")
        dest_path: Local destination file path

    Returns:
        Success(None) on success, Failure(-1) on failure after retries
    """
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    for attempt in range(1, max_attempts + 1):
        try:
            client.download_file(bucket, key, dest_path)
            logging.debug(f"  s3://{bucket}/{key} -> {dest_path}")
            return Success(None)
        except Exception as e:  # pylint: disable=broad-except
            if attempt == max_attempts:
                logging.error(
                    f"Failed to download s3://{bucket}/{key} after "
                    f"{max_attempts} attempts: {e}"
                )
                return Failure(-1)
            logging.warning(
                f"Download attempt {attempt}/{max_attempts} failed for "
                f"s3://{bucket}/{key}: {e}. Retrying in {_RETRY_BACKOFF_S}s..."
            )
            time.sleep(_RETRY_BACKOFF_S)
    return Failure(-1)


def upload_file_to_s3(
    client: BaseClient,
    bucket: str,
    src_path: str,
    key: str,
    max_attempts: int = _MAX_RETRIES,
) -> Result[None]:
    """Upload one local file to an S3 object key."""
    for attempt in range(1, max_attempts + 1):
        try:
            client.upload_file(src_path, bucket, key)
            logging.debug(f"  {src_path} -> s3://{bucket}/{key}")
            return Success(None)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if attempt == max_attempts:
                logging.error(
                    f"Failed to upload {src_path} to s3://{bucket}/{key} "
                    f"after {max_attempts} attempts: {exc}"
                )
                return Failure(-1)
            logging.warning(
                f"Upload attempt {attempt}/{max_attempts} failed for "
                f"{src_path} -> s3://{bucket}/{key}: {exc}. "
                f"Retrying in {_RETRY_BACKOFF_S}s..."
            )
            time.sleep(_RETRY_BACKOFF_S)
    return Failure(-1)


def is_excluded_map_key(rel_key: str) -> bool:
    """Return True if *rel_key* (relative to the map sim/ prefix) is texture data.

    Textures are visualization-only. The EM solver reads geometry from the
    ``/World`` prims and RF material parameters from ``/Materials``; it never
    resolves the ``/visual`` texture layer, so skipping these keys is safe.
    """
    parts = [p for p in rel_key.split("/") if p]
    if not parts:
        return False
    if any(p.lower() in _MAP_EXCLUDED_DIR_NAMES for p in parts[:-1]):
        return True
    return parts[-1].lower().endswith(_MAP_EXCLUDED_FILE_SUFFIXES)


def _safe_join(base_dir: str, rel_key: str) -> str:
    """Join an S3 key onto *base_dir*, refusing keys that escape it.

    S3 keys are arbitrary strings, so ``..`` components or a leading ``/``
    must not be allowed to select a path outside *base_dir*.
    """
    rel = rel_key.lstrip("/")
    base = os.path.realpath(base_dir)
    resolved = os.path.realpath(os.path.join(base, rel))
    if os.path.commonpath([base, resolved]) != base or resolved == base:
        raise ValueError(f"S3 key {rel_key!r} resolves outside {base_dir}")
    return os.path.join(base_dir, rel)


def download_s3_folder(
    client: BaseClient,
    bucket: str,
    prefix: str,
    dest_dir: str,
    max_attempts: int = _MAX_RETRIES,
    exclude: Optional[Callable[[str], bool]] = None,
) -> Result[int]:
    """Download all objects under an S3 prefix to a local directory.

    Args:
        client: boto3 S3 client (from S3Config.get_boto3_client())
        bucket: S3 bucket name (from S3Config.bucket)
        prefix: S3 key prefix (folder path within bucket)
        dest_dir: Local destination directory
        exclude: Optional predicate on the key relative to *prefix*. Keys for
            which it returns True are skipped and not counted.

    Returns:
        Success(count): number of files downloaded
        Failure(-1): if download fails after retries
    """
    list_prefix = normalize_s3_dir_prefix(prefix)
    paginator = client.get_paginator("list_objects_v2")
    count = 0
    skipped = 0

    for page in paginator.paginate(Bucket=bucket, Prefix=list_prefix):
        for obj in page.get("Contents", []):
            try:
                key = obj["Key"]
                if key.endswith("/"):
                    continue
                rel = key[len(list_prefix) :] if list_prefix else key
                if exclude is not None and exclude(rel):
                    skipped += 1
                    continue
                dest = _safe_join(dest_dir, rel)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
            except Exception as e:  # pylint: disable=broad-except
                logging.error(
                    f"failed to prepare download for s3://{bucket}/{key}: {e}."
                )
                return Failure(-1)

            match download_s3_file(client, bucket, key, dest, max_attempts):
                case Success():
                    pass
                case Failure(code=_):
                    return Failure(-1)

            count += 1

    if skipped:
        logging.info(
            f"Skipped {skipped} excluded object(s) under s3://{bucket}/{list_prefix}"
        )
    if count == 0:
        logging.warning(f"No objects found under s3://{bucket}/{list_prefix}")

    return Success(count)


def upload_folder_to_s3(
    client: BaseClient,
    bucket: str,
    src_dir: str,
    prefix: str,
    max_attempts: int = _MAX_RETRIES,
) -> Result[int]:
    """Upload all files under a local directory to an S3 prefix."""
    src_root = Path(src_dir)
    src_root_resolved = src_root.resolve()
    if not src_root.exists() or not src_root.is_dir():
        logging.error(f"source directory {src_dir} not found or not a directory.")
        return Failure(-1)

    n_prefix = normalize_s3_dir_prefix(prefix)
    count = 0

    for path in src_root.rglob("*"):
        if path.is_symlink():
            logging.error(f"Refusing to upload symlinked file: {path}")
            return Failure(-1)
        if not path.is_file():
            continue

        try:
            path.resolve().relative_to(src_root_resolved)
        except Exception as e:  # pylint: disable=broad-except
            logging.error(f"Refusing to upload file outside source dir {path}: {e}")
            return Failure(-1)

        rel = path.relative_to(src_root).as_posix()
        key = f"{n_prefix}{rel}" if n_prefix else rel

        match upload_file_to_s3(client, bucket, str(path), key, max_attempts):
            case Success():
                count += 1
            case Failure(code=_):
                return Failure(-1)

    if count == 0:
        logging.error(f"Upload source directory is empty: {src_dir}")
        return Failure(-1)

    return Success(count)


def derive_s3_dir_token(
    client: BaseClient,
    s3config: S3Config,
    key_dir: str,
    exclude: Optional[Callable[[str], bool]] = None,
) -> Result[str]:
    """Return a stable token for the recursive contents of an S3 directory.

    Keys for which *exclude* returns True (relative to *key_dir*) do not
    contribute to the token, so changes to them do not invalidate the cache.
    """
    dir_prefix = normalize_s3_dir_prefix(key_dir)
    paginator = client.get_paginator("list_objects_v2")
    object_rows: List[str] = []

    try:
        for page in paginator.paginate(Bucket=s3config.bucket, Prefix=dir_prefix):
            for obj in page.get("Contents", []):
                key = str(obj.get("Key", ""))
                if not key or key.endswith("/"):
                    continue

                rel_key = key[len(dir_prefix) :] if dir_prefix else key
                if exclude is not None and exclude(rel_key):
                    continue
                etag = str(obj.get("ETag", "")).strip('"')
                size = str(obj.get("Size", ""))
                last_modified = obj.get("LastModified")
                last_modified_str = (
                    last_modified.isoformat()
                    if hasattr(last_modified, "isoformat")
                    else str(last_modified)
                )
                object_rows.append(f"{rel_key}\0{etag}\0{size}\0{last_modified_str}")
    except Exception as e:  # pylint: disable=broad-except
        logging.error(
            f"Failed to derive S3 folder token for "
            f"s3://{s3config.bucket}/{dir_prefix}: {e}"
        )
        return Failure(-1)

    if not object_rows:
        logging.warning(f"No objects found under s3://{s3config.bucket}/{dir_prefix}")
        return Failure(-1)

    object_rows.sort()
    digest = hashlib.sha256("\n".join(object_rows).encode("utf-8")).hexdigest()
    return Success(digest)


def _extract_file_prefix(file_path: str) -> Result[str]:
    """Extract the key prefix (folder) from a file_path.

    `file_path` is
    1) either a local file path,
    2) or an S3 URL in the format of "bucket/path/to/file.json"

    Examples:
        "assets/gnb.json" -> "assets"
        "maps/tokyo/sim" -> not a valid file path, return Failure(-1)
        "gnb.json" -> ""
    """
    if not file_path.endswith((".json", ".usd", ".usda", ".glb", ".gltf")):
        return Failure(-1)

    last_slash = file_path.rfind("/")
    if last_slash == -1:  # file in bucket root
        # Single component: file if it has an extension, else a folder name
        return Success("")
    return Success(file_path[:last_slash])


def _collect_default_fields(container: SimConfigContainer) -> List[SimConfigBase]:
    """Return all SimConfigBase objects from container.sim that have a `default` field."""
    sim = container.sim
    return [
        sim.Scenario,
        sim.RUs,
        sim.UEs,
        sim.Panels,
        sim.Materials,
        sim.VegetationMaterials,
        sim.Scatterers,
    ]


def _extract_assets_prefix(all_bases: List[SimConfigBase]) -> Result[str]:
    """Extract prefix for `default` and check all share the same prefix."""
    s3_key_list: List[str] = []
    for base in all_bases:
        match _extract_file_prefix(base.default):
            case Success(value=prefix):
                s3_key_list.append(prefix)
            case Failure(code=_):
                return Failure(-1)

    for i in range(len(s3_key_list) - 1):
        if s3_key_list[i] != s3_key_list[i + 1]:
            logging.error(
                "All JSON assets must share the same S3 prefix (folder). "
                f"Found conflicting prefixes: {s3_key_list[i]} and {s3_key_list[i+1]}"
            )
            return Failure(-1)
    return Success(s3_key_list[0])


def _replace_asset_to_cache(all_bases: List[SimConfigBase]) -> Result[None]:
    """Replace `default` to local cache path if `default` is an S3 URL."""
    for base in all_bases:
        try:
            filename = base.default.rstrip("/").rsplit("/", 1)[-1]
            base.default = str(Path(_DEFAULT_ASSET_CACHE) / filename)
        except Exception as e:  # pylint: disable=broad-except
            logging.error(f"Failed to rewrite asset path for {base.default}: {e}")
            return Failure(-1)

    return Success(None)


def _file_handler(
    client: BaseClient,
    s3config: S3Config,
    sim_cache_dir: str,
    file_path: str,
    subdir: str = "",
) -> Result[str]:
    """Download a file from S3 to a local file path.

    Args:
        subdir: optional directory under `sim_cache_dir` to land the file in.
            The destination keeps only the S3 key's BASENAME, so two keys
            ending in the same filename collide. Callers that download more
            than one kind of file into the same cache must separate them here.
    """
    try:
        dest_dir = Path(sim_cache_dir) / subdir if subdir else Path(sim_cache_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = str(dest_dir / file_path.rsplit("/", 1)[-1])
        match download_s3_file(client, s3config.bucket, file_path, dest_path):
            case Success():
                return Success(dest_path)
            case Failure(code=_):
                logging.error(f"Failed to download file: {file_path}")
                return Failure(-1)
    except Exception as e:  # pylint: disable=broad-except
        logging.error(f"Failed to download file: {file_path}: {e}")
        return Failure(-1)


def _file_list_handler(
    client: BaseClient,
    s3config: S3Config,
    sim_cache_dir: str,
    file_list: List[str],
    subdir: str = "",
) -> Result[None]:
    """Download files from S3 to a local file path.

    Each entry lands in its own ``<subdir>/<index>`` folder, so two keys
    ending in the same file name keep distinct local copies.
    """
    for i, f in enumerate(file_list):
        if not _is_local_file(f):
            entry_dir = str(Path(subdir) / str(i))
            match _file_handler(client, s3config, sim_cache_dir, f, entry_dir):
                case Success(value=dest_path):
                    file_list[i] = dest_path
                case Failure(code=_):
                    logging.error(f"Failed to download file: {f}")
                    return Failure(-1)
    return Success(None)


def _download_assets(
    client: BaseClient,
    s3config: S3Config,
    asset_prefix: str,
) -> Result[None]:
    """Clear the local asset cache and re-download all assets from S3."""
    if os.path.isdir(_DEFAULT_ASSET_CACHE):
        # Clear contents but keep the directory: shutil.rmtree on the
        # directory itself fails with EPERM when it is a volume mount point.
        for _item in os.scandir(_DEFAULT_ASSET_CACHE):
            if _item.is_dir(follow_symlinks=False):
                shutil.rmtree(_item.path)
            else:
                os.unlink(_item.path)
    else:
        os.makedirs(_DEFAULT_ASSET_CACHE, exist_ok=True)

    logging.info(
        f"Downloading asset folder s3://{s3config.bucket}/{asset_prefix} "
        f"-> {_DEFAULT_ASSET_CACHE}"
    )
    match download_s3_folder(
        client, s3config.bucket, asset_prefix, _DEFAULT_ASSET_CACHE
    ):
        case Success(value=_):
            return Success(None)
        case Failure(code=_):
            logging.error("Failed to download assets from S3.")
            return Failure(-1)
        case _:
            logging.error("Unexpected result from download_s3_folder.")
            return Failure(-1)


def _geojson_handler(
    client: BaseClient,
    s3config: S3Config,
    sim_cache_dir: str,
    geojson_list: List[str],
) -> Result[None]:
    """Download S3-hosted vegetation GeoJSON files and rewrite paths in-place."""
    match _file_list_handler(client, s3config, sim_cache_dir, geojson_list):
        case Failure(code=_):
            logging.error("Failed to download vegetation GeoJSON.")
            return Failure(-1)
    return Success(None)


def _is_local_file(file_path: str) -> bool:
    """Return True if the file_path is a local file."""
    if not file_path:
        return True  # empty path means "not specified" — treat as local (skip download)
    p = Path(file_path)
    return p.is_file() and p.exists()


def _map_handler(
    client: BaseClient,
    s3config: S3Config,
    map_prefix: str,
) -> Result[str]:
    """Download the map folder to a deterministic cache dir (skip if cached).

    AODT will find the map as `<map_prefix>/sim/master.usd`. Texture content
    (see `is_excluded_map_key`) is not downloaded.

    Args:
        client: boto3 S3 client (from S3Config.get_boto3_client())
        s3config: S3Config
        map_prefix: folder, either an S3 URL or a local path.

    Returns the local cache directory path.
    """
    map_prefix = map_prefix.rstrip("/")  # normalize trailing slash
    sim_prefix = map_prefix + "/sim"
    match derive_s3_dir_token(
        client, s3config, sim_prefix, exclude=is_excluded_map_key
    ):
        case Success(value=dir_token):
            cache_target = f"s3://{s3config.bucket}/{sim_prefix}#{dir_token}"
        case Failure(code=_):
            logging.error(
                f"Failed to derive map token for s3://{s3config.bucket}/{sim_prefix}."
            )
            return Failure(-1)

    map_cache = _get_cache_dir(Path(_DEFAULT_MAP_CACHE_BASE), cache_target)

    if os.path.isdir(map_cache) and "master.usd" in os.listdir(map_cache):
        logging.info(f"Map cache hit: {map_cache} (skipping download)")
    else:
        logging.info(
            f"Cache map not found in {map_cache}. Download from S3 "
            f"{s3config.endpoint_url}/{s3config.bucket}/{sim_prefix}."
        )
        match download_s3_folder(
            client,
            s3config.bucket,
            sim_prefix,
            map_cache,
            exclude=is_excluded_map_key,
        ):
            case Success(value=count):
                if count == 0:
                    logging.error(
                        f"No map found in S3 folder {s3config.bucket}/{sim_prefix}. "
                        "Please check the map folder exist in the provided S3 config."
                    )
                    return Failure(-1)
            case Failure(code=_):
                logging.error("Failed to download map.")
                return Failure(-1)

    return Success(map_cache)


def _assets_handler(
    client: BaseClient,
    s3config: S3Config,
    container: SimConfigContainer,
) -> Result[None]:
    """Download S3-hosted assets and rewrite paths in-place."""
    all_bases = _collect_default_fields(container)

    # --- Rewrite asset default fields and download ---
    match _extract_assets_prefix(all_bases):
        case Success(value=asset_prefix):
            pass
        case Failure(code=_):
            logging.error("Failed to extract asset S3 prefix.")
            return Failure(-1)

    # Even in local, all assets must lie in the same folder to pass `_extract_assets_prefix` check.
    # After the check, if the any asset is a local file, assume for all and skip the download.
    local_asset_to_check = all_bases[0].default
    if _is_local_file(local_asset_to_check):
        logging.info(
            f"{local_asset_to_check} is a local file. "
            "All assets are assumed to be local files. Skipping download."
        )
        return Success(None)

    # up to this point, all assets are assumed to be S3 URLs.
    match _download_assets(client, s3config, asset_prefix):
        case Failure(code=_):
            return Failure(-1)

    # rewrite `default` after successful download
    match _replace_asset_to_cache(all_bases):
        case Failure(code=_):
            logging.error("Failed to process asset S3 URLs.")
            return Failure(-1)

    return Success(None)


def _material_handler(
    client: BaseClient,
    s3config: S3Config,
    container: SimConfigContainer,
    sim_cache_dir: str,
) -> Result[None]:
    """Download S3-hosted material files and rewrite paths in-place."""
    materials = container.sim.Materials
    vegetation_materials = container.sim.VegetationMaterials
    # Calibration exports Assets/Materials/association.json AND
    # Assets/Vegetation/association.json. Both reduce to the same basename,
    # so landing them in one flat cache makes the second overwrite the first
    # and the surviving file is then validated against the other kind's keys.
    # Mirror the exporter's own split instead.
    for mat_cfg, kind in (
        (materials, "materials"),
        (vegetation_materials, "vegetation"),
    ):
        match _file_list_handler(
            client,
            s3config,
            sim_cache_dir,
            mat_cfg.calibration.definition,
            f"{kind}/definition",
        ):
            case Failure(code=_):
                logging.error("Failed to download material definition.")
                return Failure(-1)
        match _file_list_handler(
            client,
            s3config,
            sim_cache_dir,
            mat_cfg.calibration.assignment,
            f"{kind}/assignment",
        ):
            case Failure(code=_):
                logging.error("Failed to download material assignment.")
                return Failure(-1)

    return Success(None)


def _gpx_handler(
    client: BaseClient,
    s3config: S3Config,
    ue_cfg: SimConfigNode,
    sim_cache_dir: str,
) -> Result[None]:
    """Download S3-hosted GPX files and rewrite paths in-place."""
    for add_cfg in ue_cfg.add:
        if not _is_local_file(add_cfg.gpx.src):
            match _file_handler(client, s3config, sim_cache_dir, add_cfg.gpx.src):
                case Success(value=dest_path):
                    add_cfg.gpx.src = dest_path
                case Failure(code=_):
                    logging.error(f"Failed to download GPX file: {add_cfg.gpx.src}")
                    return Failure(-1)
    return Success(None)


def _antenna_handler(
    client: BaseClient,
    s3config: S3Config,
    antenna_cfg: SimConfigPanel,
    sim_cache_dir: str,
) -> Result[None]:
    """Download S3-hosted antenna files and rewrite paths in-place."""
    for add_cfg in antenna_cfg.add:
        if not _is_local_file(add_cfg.panel_file):
            match _file_handler(client, s3config, sim_cache_dir, add_cfg.panel_file):
                case Success(value=dest_path):
                    add_cfg.panel_file = dest_path
                case Failure(code=_):
                    logging.error(
                        f"Failed to download antenna file: {add_cfg.panel_file}"
                    )
                    return Failure(-1)

    for update_cfg in antenna_cfg.update:
        antenna_names: List[str] = cast(
            List[str], update_cfg.attributes.get("antenna_names", [])
        )
        if not antenna_names:
            continue
        for i, antenna_name in enumerate(antenna_names):
            if antenna_name.endswith((".csv", ".ffd")):
                if not _is_local_file(antenna_name):
                    match _file_handler(client, s3config, sim_cache_dir, antenna_name):
                        case Success(value=dest_path):
                            antenna_names[i] = dest_path
                        case Failure(code=_):
                            logging.error(
                                f"Failed to download antenna file: {antenna_name}"
                            )
                            return Failure(-1)
    return Success(None)


def _export_bucket(container: SimConfigContainer) -> Optional[str]:
    """Bucket the run's outputs are published to, None without an export config."""
    match _pick_export_s3_config(container):
        case Success(value=S3Config() as export_config):
            return export_config.bucket
    return None


def _calibration_handler(
    client: BaseClient,
    s3config: S3Config,
    cal_cfg: Optional[SimConfigCalibration],
    sim_id: str,
    export_bucket: Optional[str] = None,
) -> Result[None]:
    """Download S3-hosted calibration files and rewrite paths in-place.

    ``export_bucket`` is the bucket the final publish prunes. A codebook key
    is only at risk when it lives in that same bucket; an unknown export
    bucket keeps the guard on.
    """
    if not cal_cfg:
        logging.debug(
            "No calibration configuration provided. Skipping calibration download."
        )
        return Success(None)

    # --- Download measurement files ---
    sim_cache_dir = _get_cache_dir(Path(_DEFAULT_SIM_CACHE_BASE), sim_id)
    cache_dir = str(Path(sim_cache_dir) / "calibration")
    for measurement in cal_cfg.measurements:
        if not _is_local_file(measurement.measurement_file):
            match _file_handler(
                client, s3config, cache_dir, measurement.measurement_file
            ):
                case Success(value=dest_path):
                    measurement.measurement_file = dest_path
                case Failure(code=_):
                    logging.error(
                        f"Failed to download measurement file: {measurement.measurement_file}"
                    )
                    return Failure(-1)

    # --- Download the RU codebook (cal.beams.codebook), same rule as above ---
    codebook = cal_cfg.beams.codebook if cal_cfg.beams is not None else None
    if codebook is not None and not _is_local_file(
        require_codebook_path(codebook.path)
    ):
        # The final publish prunes every key under cal.output.folder_key that
        # the run did not upload, in the export bucket. An ingested codebook
        # is cached locally and never re-exported, so a key under that prefix
        # of that bucket would be deleted and the next run's download would
        # fail. Refuse the layout up front.
        output = getattr(cal_cfg, "output", None)
        folder_key = str(getattr(output, "folder_key", "") or "").rstrip("/")
        pruned_bucket = export_bucket in (None, s3config.bucket)
        if (
            pruned_bucket
            and folder_key.strip("/")
            and codebook.path.startswith(f"{folder_key}/")
        ):
            logging.error(
                f"[CODEBOOK_IN_OUTPUT_PREFIX] cal.beams.codebook {codebook.path} "
                f"is under cal.output.folder_key {folder_key}/: the final "
                "publish would delete it. Move the codebook outside the "
                "output prefix (or use a different folder_key)."
            )
            return Failure(-1)
        # Own subdir: _file_handler keeps only the key's basename, so a
        # codebook key sharing a filename with a measurement key would
        # otherwise overwrite the measurement in the shared cache.
        match _file_handler(
            client, s3config, cache_dir, codebook.path, subdir="codebooks"
        ):
            case Success(value=dest_path):
                codebook.path = dest_path
            case Failure(code=_):
                logging.error(f"Failed to download codebook file: {codebook.path}")
                return Failure(-1)

    return Success(None)


# pylint: disable-next=too-many-statements,too-many-return-statements
def cache_from_s3(container: SimConfigContainer) -> Result[None]:
    """Cache files in container if they are S3-hosted."""
    s3_cfg = container.db.s3_config
    if not s3_cfg or not s3_cfg.bucket:
        logging.info(
            "No S3 config or bucket specified, assuming local assets "
            "(skipping downloading from S3.)"
        )
        return Success(None)

    s3config = sim_s3_to_s3config(s3_cfg)
    client = s3config.get_boto3_client()

    # --- Map download ---
    match _map_handler(client, s3config, container.gis.scene.scene_url):
        case Success(value=map_cache_dir):
            container.gis.scene.scene_url = str(
                Path(map_cache_dir) / "master.usd"
            )  # rewrite to local cache path
            # --- Vegetation GeoJSON download ---
            match _geojson_handler(
                client, s3config, map_cache_dir, container.gis.vegetation.geojson
            ):
                case Failure(code=_):
                    logging.error("Failed to download vegetation GeoJSON.")
                    return Failure(-1)
        case Failure(code=_):
            logging.error("Failed to download map.")
            return Failure(-1)

    # --- Assets download ---
    match _assets_handler(client, s3config, container):
        case Success():
            asset_dir = Path(_DEFAULT_ASSET_CACHE)
            vegetation_asset_paths = container.gis.vegetation.vegetation_asset_path
            for i, asset_path in enumerate(vegetation_asset_paths):
                if not _is_local_file(asset_path):
                    filename = asset_path.rsplit("/", 1)[-1]
                    replaced_asset_path = str(asset_dir / filename)
                    if not _is_local_file(replaced_asset_path):
                        logging.error(
                            f"{asset_path} will be replaced with "
                            f"{replaced_asset_path}, but {replaced_asset_path}"
                            " is downloaded with other JSON assets."
                        )
                        return Failure(-1)
                    vegetation_asset_paths[i] = replaced_asset_path

        case Failure(code=_):
            logging.error("Failed to download assets.")
            return Failure(-1)

    sim_cache_dir = _get_cache_dir(Path(_DEFAULT_SIM_CACHE_BASE), container.db.sim_id)

    # --- GPX download ---
    match _gpx_handler(client, s3config, container.sim.UEs, sim_cache_dir):
        case Failure(code=_):
            logging.error("Failed to download GPX.")
            return Failure(-1)

    # --- Antenna download ---
    match _antenna_handler(client, s3config, container.sim.Panels, sim_cache_dir):
        case Failure(code=_):
            logging.error("Failed to download antenna.")
            return Failure(-1)

    # --- Material download ---
    match _material_handler(client, s3config, container, sim_cache_dir):
        case Failure(code=_):
            logging.error("Failed to download material.")
            return Failure(-1)

    # --- Calibration download ---
    match _calibration_handler(
        client,
        s3config,
        container.cal,
        container.db.sim_id,
        _export_bucket(container),
    ):
        case Failure(code=_):
            logging.error("Failed to download calibration.")
            return Failure(-1)

    return Success(None)


def configure_s3_log_level(level: int = logging.INFO) -> None:
    """Configure the logging level for the S3 client."""
    for name in (
        "aiobotocore",
        "boto3",
        "botocore",
        "fsspec",
        "pyiceberg",
        "s3fs",
        "s3transfer",
        "urllib3",
        "urllib3.connectionpool",
    ):
        logging.getLogger(name).setLevel(level)
