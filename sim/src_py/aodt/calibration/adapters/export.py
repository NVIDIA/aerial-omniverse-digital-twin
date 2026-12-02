# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Extract storage access for calibration output publication."""

from typing import Optional

from aodt.calibration.cal_records import (
    S3Access,
)
from aodt.database.parquet_config import ParquetExportConfig, S3Config


def _to_s3_access(s3_config: S3Config) -> S3Access:
    """Map an S3 export config onto the calibration access record."""
    return S3Access(
        bucket=s3_config.bucket,
        endpoint_url=s3_config.endpoint_url,
        region=s3_config.region,
        # Kept unresolved on purpose: S3Access.get_credentials() performs the
        # ${VAR} substitution and AWS_* fallback in the consuming process.
        access_key=s3_config.access_key,
        secret_key=s3_config.secret_key,
    )


def to_s3_access(
    parquet_export_config: Optional[ParquetExportConfig],
) -> Optional[S3Access]:
    """Extract storage access, without constructing unused catalog settings."""
    if parquet_export_config is None:
        return None

    s3_config = parquet_export_config.s3_config
    s3_access = _to_s3_access(s3_config) if s3_config is not None else None

    return s3_access
