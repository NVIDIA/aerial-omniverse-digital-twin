# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Uploads the run's calibrated output tree to S3.

The core writes nothing to S3; this pushes the local directory the
writers wrote to the configured bucket.
"""

# The seam logs with %-style arguments; the shared .pylintrc checks {}-style.

import logging
import os
import time
from typing import Optional

import boto3
from botocore.client import Config

from aodt.calibration import CalOutputTarget  # type: ignore[attr-defined]
from aodt.calibration.cal_records import S3Access

__all__ = ["upload_calibration_output_to_s3"]

_MAX_RETRIES = 3
_RETRY_BACKOFF_S = 2
_DELETE_BATCH_SIZE = 1000


# pylint: disable=too-many-branches,too-many-return-statements
def upload_calibration_output_to_s3(  # noqa: C901
    local_dir: str,
    s3_config: CalOutputTarget,
    s3_conn: Optional[S3Access],
    prune: bool = True,
) -> int:
    """
    Upload an entire local directory tree to S3.

    Walks *local_dir*, uploads every file preserving subdirectory structure
    under ``s3://{bucket}/{folder_key}/...``, then prunes the objects the
    previous publish left behind. The prune runs only after every file
    uploaded, so a failed or empty upload leaves the published tree intact
    rather than emptying the prefix. With ``prune=False`` no pre-existing
    object is listed or deleted: mid-run checkpoints merge into the prefix
    instead of replacing it.

    Args:
        local_dir: Root of the local directory tree to upload.
        s3_config: CalOutputTarget with folder_key.
        s3_conn:   S3Access (from calib_params.export.s3_access) with
            bucket, endpoint_url, region, access_key, secret_key.
            When None, these fields are read from s3_config itself.
        prune:     When False, skip the stale-object deletion so objects
            outside local_dir stay published.

    Returns:
        0 on success, -1 on failure.
    """
    src = s3_conn if s3_conn is not None else s3_config
    bucket = getattr(src, "bucket", "")
    if not bucket:
        logging.error(
            "No S3 bucket configured - refusing to report a no-op upload as success"
        )
        return -1

    folder_key = str(s3_config.folder_key).rstrip("/")
    if not folder_key.strip("/"):
        logging.error("S3 upload folder_key is empty - refusing bucket-wide cleanup")
        return -1
    prefix = f"{folder_key}/"

    kwargs = {"config": Config(signature_version="s3v4")}
    endpoint_url = getattr(src, "endpoint_url", "")
    if endpoint_url:
        kwargs["endpoint_url"] = endpoint_url
    if s3_conn is not None:
        access_key, secret_key = s3_conn.get_credentials()
    else:
        access_key, secret_key = None, None
    if access_key:
        kwargs["aws_access_key_id"] = access_key
        kwargs["aws_secret_access_key"] = secret_key or ""
    kwargs["region_name"] = getattr(src, "region", "")

    try:
        client = boto3.client("s3", **kwargs)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to create S3 client: {exc}")
        return -1

    if not os.path.isdir(local_dir):
        logging.error(
            "S3 upload: local directory %s does not exist - refusing to "
            "publish nothing over s3://%s/%s",
            local_dir,
            bucket,
            prefix,
        )
        return -1

    # List the published objects first, but do not delete yet: the stale ones
    # are pruned only after the replacement tree is fully uploaded, so a
    # failed or empty upload cannot destroy the last good bundle. With
    # prune=False nothing pre-existing is listed, since nothing is deleted.
    existing_keys: set[str] = set()
    if prune:
        continuation_token: Optional[str] = None
        try:
            while True:
                list_kwargs = {"Bucket": bucket, "Prefix": prefix}
                if continuation_token is not None:
                    list_kwargs["ContinuationToken"] = continuation_token
                response = client.list_objects_v2(**list_kwargs)
                existing_keys.update(obj["Key"] for obj in response.get("Contents", []))
                if not response.get("IsTruncated"):
                    break
                continuation_token = response.get("NextContinuationToken")
                if continuation_token is None:
                    logging.error(
                        "S3 prefix listing for s3://%s/%s stopped without a "
                        "continuation token",
                        bucket,
                        prefix,
                    )
                    return -1
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logging.error(
                "Failed to list existing S3 calibration output at s3://%s/%s: %s",
                bucket,
                prefix,
                exc,
            )
            return -1

    uploaded = 0
    failed = 0
    uploaded_keys: set[str] = set()
    for dirpath, _dirnames, filenames in os.walk(local_dir):
        for fname in filenames:
            filepath = os.path.join(dirpath, fname)
            relative_path = os.path.relpath(filepath, local_dir)
            s3_key = f"{folder_key}/{relative_path}"

            success = False
            for attempt in range(1, _MAX_RETRIES + 1):
                try:
                    client.upload_file(filepath, bucket, s3_key)
                    success = True
                    break
                # pylint: disable-next=broad-exception-caught
                except Exception as exc:
                    if attempt == _MAX_RETRIES:
                        logging.error(
                            f"Failed to upload {relative_path} "
                            f"to s3://{bucket}/{s3_key} after "
                            f"{_MAX_RETRIES} attempts: {exc}"
                        )
                    else:
                        logging.warning(
                            f"Upload attempt {attempt}/{_MAX_RETRIES} "
                            f"failed for {relative_path}: {exc}. "
                            f"Retrying in {_RETRY_BACKOFF_S}s..."
                        )
                        time.sleep(_RETRY_BACKOFF_S)

            if success:
                uploaded += 1
                uploaded_keys.add(s3_key)
                logging.info(
                    "S3 uploaded: %s -> s3://%s/%s",
                    filepath,
                    bucket,
                    s3_key,
                )
            else:
                failed += 1

    if failed > 0:
        logging.error(
            f"S3 upload completed with {failed} failures ({uploaded} succeeded)"
            f" - leaving the published prefix s3://{bucket}/{prefix} untouched"
        )
        return -1

    if uploaded == 0 and existing_keys:
        logging.error(
            "S3 upload: %s produced no files - keeping the %d object(s) "
            "already published under s3://%s/%s",
            local_dir,
            len(existing_keys),
            bucket,
            prefix,
        )
        return -1

    stale_keys = sorted(existing_keys - uploaded_keys)
    if stale_keys:
        try:
            for start in range(0, len(stale_keys), _DELETE_BATCH_SIZE):
                batch = [
                    {"Key": key}
                    for key in stale_keys[start : start + _DELETE_BATCH_SIZE]
                ]
                response = client.delete_objects(
                    Bucket=bucket, Delete={"Objects": batch}
                )
                errors = response.get("Errors") or []
                if errors:
                    logging.error(
                        "Uploaded %d files but failed to clear %d stale S3 "
                        "object(s) under s3://%s/%s: %s",
                        uploaded,
                        len(errors),
                        bucket,
                        prefix,
                        errors,
                    )
                    return -1
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logging.error(
                "Uploaded %d files but failed to clear stale S3 objects "
                "under s3://%s/%s: %s",
                uploaded,
                bucket,
                prefix,
                exc,
            )
            return -1
        logging.info(
            "Cleared %d stale S3 objects under s3://%s/%s",
            len(stale_keys),
            bucket,
            prefix,
        )

    logging.info(
        f"S3 upload complete: {uploaded} files -> "
        f"s3://{bucket}/{s3_config.folder_key}/"
    )
    return 0


# pylint: enable=too-many-branches
