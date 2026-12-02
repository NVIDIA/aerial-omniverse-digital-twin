# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""S3 upload with explicit S3 client configuration."""

from __future__ import annotations
import logging
from pathlib import Path
from urllib.parse import urlparse
import boto3
from botocore.client import BaseClient
from botocore.config import Config
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    EndpointConnectionError,
    NoCredentialsError,
)
from aodt_py.sim_ctrl_interface.models import S3UploadConfig

DEFAULT_S3_REGION = "us-east-1"

_FATAL_S3_CODES = frozenset({
    "InvalidArgument",
    "AccessDenied",
    "InvalidAccessKeyId",
    "SignatureDoesNotMatch",
    "NoSuchBucket",
    "AccountProblem",
    "InvalidBucketName",
})


_CONTENT_TYPE_BY_EXT: dict[str, str] = {
    ".json": "application/json",
    ".b3dm": "application/octet-stream",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".terrain": "application/vnd.quantized-mesh",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".xml": "application/xml",
    ".html": "text/html",
    ".css": "text/css",
    ".js": "application/javascript",
}


# S3 serves objects without Cache-Control by default, so browsers apply
# heuristic freshness and a map regenerated at the same key can render from a
# stale layer.json/tileset.json for hours. ``no-cache`` keeps caching but
# forces an ETag revalidation before reuse.
_CACHE_CONTROL = "no-cache"


def assign_meta_rec(local_file: Path) -> dict[str, str]:
    """Assign S3 metadata that matches scripts/upload_tiles_s3.sh."""
    meta = {
        "ContentType": _CONTENT_TYPE_BY_EXT.get(
            local_file.suffix.lower(), "application/octet-stream"
        ),
        "CacheControl": _CACHE_CONTROL,
    }

    with local_file.open("rb") as fh:
        if fh.read(2) == b"\x1f\x8b":
            meta["ContentEncoding"] = "gzip"

    return meta


def _build_s3_client(
    endpoint_url: str | None = None,
    region_name: str = DEFAULT_S3_REGION,
    access_key: str | None = None,
    secret_key: str | None = None,
) -> BaseClient:
    """Build boto3 S3 client using only explicit function arguments.

    When *access_key* and *secret_key* are ``None``, boto3 falls back to
    its default credential chain (env vars, ~/.aws/credentials, IAM role).
    """
    if not region_name.strip():
        raise RuntimeError(
            "Invalid S3 client configuration: region_name must be non-empty"
        )

    if endpoint_url:
        parsed_endpoint = urlparse(endpoint_url)
        if parsed_endpoint.scheme not in {"http", "https"} or not parsed_endpoint.netloc:
            raise RuntimeError(
                "Invalid S3 client configuration: "
                f"endpoint_url must be a valid http(s) URL, got '{endpoint_url}'"
            )

    try:
        if access_key and secret_key:
            return boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                region_name=region_name,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                config=Config(
                    retries={"max_attempts": 3, "mode": "standard"},
                ),
            )
        else:
            return boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                region_name=region_name,
                config=Config(
                    retries={"max_attempts": 3, "mode": "standard"},
                ),
            )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        raise RuntimeError(
            "Invalid S3 client configuration: "
            f"unable to create client (endpoint_url={endpoint_url}, "
            f"region_name={region_name}): {exc}"
        ) from exc


def upload_folder_to_s3(
    local_dir: Path,
    s3_config: S3UploadConfig,
) -> None:
    """Recursively upload a local directory to an S3 folder prefix.

    Each file's path relative to *local_dir* is appended to the S3 key
    prefix derived from *s3_config*.  For example, if *local_dir*
    contains ``sim/master.usd`` and *s3_config* has bucket ``mybucket``
    and folder_key ``maps/job1``, the file is uploaded to
    ``s3://mybucket/maps/job1/sim/master.usd``.

    Args:
        local_dir: Root of the local directory tree to upload.
        s3_config: S3 target configuration (bucket, folder_key, endpoint, region).

    Raises:
        RuntimeError: If *local_dir* is missing/not a directory, contains
            no files, or any individual file upload fails after retries.
    """
    if not local_dir.exists():
        raise RuntimeError(f"Local directory not found: {local_dir}")
    if not local_dir.is_dir():
        raise RuntimeError(f"Local path is not a directory: {local_dir}")

    bucket = s3_config.bucket
    key_prefix = s3_config.folder_key.rstrip("/")

    s3_client = _build_s3_client(
        endpoint_url=s3_config.endpoint_url or None,
        region_name=s3_config.region,
        access_key=s3_config.access_key,
        secret_key=s3_config.secret_key,
    )

    files = sorted(
        f for f in local_dir.rglob("*")
        if f.is_file() and f.suffix.lower() != ".gml"
    )
    if not files:
        raise RuntimeError(f"No files found in local directory: {local_dir}")

    logging.info(
        "Uploading %d file(s) from %s to s3://%s/%s/",
        len(files), local_dir, bucket, key_prefix,
    )

    errors: list[tuple[Path, str]] = []
    for local_file in files:
        relative_path = local_file.relative_to(local_dir)
        s3_key = f"{key_prefix}/{relative_path.as_posix()}"
        try:
            logging.info("Uploading %s -> s3://%s/%s", local_file, bucket, s3_key)
            s3_client.upload_file(
                str(local_file),
                bucket,
                s3_key,
                ExtraArgs=assign_meta_rec(local_file),
            )
        except (EndpointConnectionError, ConnectionClosedError, NoCredentialsError) as exc:
            raise RuntimeError(
                f"S3 connection/credential error, aborting upload: {exc}"
            ) from exc
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in _FATAL_S3_CODES:
                raise RuntimeError(
                    f"S3 configuration error ({code}), aborting upload: {exc}"
                ) from exc
            logging.error(
                "Failed to upload %s to s3://%s/%s: %s",
                local_file, bucket, s3_key, exc,
            )
            errors.append((local_file, str(exc)))
        except Exception as exc:
            logging.error(
                "Failed to upload %s to s3://%s/%s: %s",
                local_file, bucket, s3_key, exc,
            )
            errors.append((local_file, str(exc)))

    if errors:
        failed_names = ", ".join(f.name for f, _ in errors)
        raise RuntimeError(
            f"S3 upload failed for {len(errors)}/{len(files)} file(s): {failed_names}"
        )


def _validate_gml_download_keys(keys: list[str]) -> None:
    """Enforce input-file rules before any I/O.

    Rules: key/file_path.gml in S3
    1. non-empty list, each entry ends with ``.gml`` (case-insensitive)
    2. basenames are unique across entries.
    """
    if not keys:
        raise ValueError("input_files must be non-empty")

    bad_suffix = [k for k in keys if not k.lower().endswith(".gml")]
    if bad_suffix:
        raise ValueError(
            "input_files entries must end with '.gml' (case-insensitive): "
            + ", ".join(repr(k) for k in bad_suffix)
        )

    basenames = [Path(k).name for k in keys]
    if len(set(basenames)) != len(basenames):
        raise ValueError(
            "GML source files must be unique. Duplication detected."
        )


def _is_missing_key_error(exc: ClientError) -> bool:
    """True for NoSuchKey / HTTP 404 responses (the §2 'business' failure)."""
    code = exc.response.get("Error", {}).get("Code", "")
    if code in {"NoSuchKey", "404"}:
        return True
    status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return status == 404


def download_s3_keys_to_dir(
    keys: list[str],
    local_dir: Path,
    s3_config: S3UploadConfig,
) -> list[Path]:
    """Download S3 objects into *local_dir*.

    Each entry of *keys* is an S3 object key with a ``.gml`` suffix. 
    The object is fetched via ``boto3.client('s3').download_file`` with
    ``Bucket=s3_config.bucket`` and ``Key=key.lstrip('/')``; the local
    filename is ``Path(key).name`` so every download lands directly in
    *local_dir*.

    Returns:
        The local ``Path`` of each downloaded file, in the same order as
        *keys*.

    Raises:
        ValueError: On format violations or when any key is missing 
            in the bucket (``NoSuchKey`` / HTTP 404).
        RuntimeError: On infra failures — connection/credential errors,
            fatal ``ClientError`` codes (``_FATAL_S3_CODES`` which
            already contains ``NoSuchBucket``), or transient errors
            that persisted past boto3's internal retries.
    """
    _validate_gml_download_keys(keys)

    local_dir.mkdir(parents=True, exist_ok=True)

    bucket = s3_config.bucket
    s3_client = _build_s3_client(
        endpoint_url=s3_config.endpoint_url or None,
        region_name=s3_config.region,
        access_key=s3_config.access_key,
        secret_key=s3_config.secret_key,
    )

    logging.info(
        f"To download {len(keys)} GML input(s) from s3. "
        f"bucket: {bucket}"
    )

    local_paths: list[Path] = [local_dir / Path(k).name for k in keys]
    missing_keys: list[str] = []
    other_errors: list[tuple[str, str]] = []

    for key, local_path in zip(keys, local_paths):
        object_key = key.lstrip("/")
        try:
            logging.info(f"Downloading s3://{bucket}/{object_key} -> {local_path}")
            s3_client.download_file(
                Bucket=bucket,
                Key=object_key,
                Filename=str(local_path),
            )
        except (EndpointConnectionError, ConnectionClosedError, NoCredentialsError) as exc:
            raise RuntimeError(
                f"S3 connection/credential error, aborting download: {exc}"
            ) from exc
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in _FATAL_S3_CODES:
                raise RuntimeError(
                    f"S3 configuration error ({code}), aborting download: {exc}"
                ) from exc
            if _is_missing_key_error(exc):
                logging.error(f"S3 key not found: s3://{bucket}/{object_key}")
                missing_keys.append(key)
            else:
                logging.error(
                    f"Failed to download s3://{bucket}/{object_key}: {exc}"
                )
                other_errors.append((key, str(exc)))
        except Exception as exc:
            logging.error(
                f"Failed to download s3://{bucket}/{object_key}: {exc}"
            )
            other_errors.append((key, str(exc)))

    if missing_keys:
        raise ValueError(
            f"S3 key(s) not found ({len(missing_keys)}/{len(keys)}): "
            + ", ".join(missing_keys)
        )
    if other_errors:
        failed_keys = ", ".join(k for k, _ in other_errors)
        raise RuntimeError(
            f"S3 download failed for {len(other_errors)}/{len(keys)} file(s): "
            f"{failed_keys}"
        )

    return local_paths
