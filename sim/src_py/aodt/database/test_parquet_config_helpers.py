# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for shared parquet export config conversion helpers."""

from dataclasses import dataclass
from typing import List, Optional

import pytest

from aodt.database.parquet_config import S3Provider
from aodt.database.parquet_config_helpers import (
    resolve_localhost_endpoint,
    sim_config_parquet_to_parquet_export_config,
)
from aodt.fetcher.sim_config_parser import SimConfigParquetExport, SimConfigS3
from aodt.utils.return_wrapper import Failure, Success


def test_resolve_localhost_endpoint_returns_non_localhost_url_unchanged() -> None:
    """Non-localhost URLs must skip the socket lookup entirely."""
    assert resolve_localhost_endpoint("http://local-s3:9000") == "http://local-s3:9000"
    assert resolve_localhost_endpoint("https://s3.us-west-2.amazonaws.com") == (
        "https://s3.us-west-2.amazonaws.com"
    )


@dataclass
class ConvertParquetExportTestCase:
    """Test case for SimConfigParquetExport conversion."""

    name: str
    sim_parquet: Optional[SimConfigParquetExport]
    expected_success: bool
    expected_value_is_none: bool
    expected_provider: Optional[S3Provider]


TEST_CASES_CONVERT_PARQUET_EXPORT_CONFIG: List[ConvertParquetExportTestCase] = [
    ConvertParquetExportTestCase(
        name="missing_parquet_export_returns_success_none",
        sim_parquet=None,
        expected_success=True,
        expected_value_is_none=True,
        expected_provider=None,
    ),
    ConvertParquetExportTestCase(
        name="empty_s3_configs_returns_success_none",
        sim_parquet=SimConfigParquetExport(s3_configs=[]),
        expected_success=True,
        expected_value_is_none=True,
        expected_provider=None,
    ),
    ConvertParquetExportTestCase(
        name="provider_parsing_is_case_insensitive",
        sim_parquet=SimConfigParquetExport(
            s3_configs=[
                SimConfigS3(
                    endpoint_url="http://local-s3:9000",
                    bucket="sim-data",
                    nodes=["node-a"],
                    provider="S3COMPATIBLE",
                )
            ]
        ),
        expected_success=True,
        expected_value_is_none=False,
        expected_provider=S3Provider.S3COMPATIBLE,
    ),
    ConvertParquetExportTestCase(
        name="unsupported_provider_returns_failure",
        sim_parquet=SimConfigParquetExport(
            s3_configs=[
                SimConfigS3(
                    endpoint_url="http://storage.example:9000",
                    bucket="sim-data",
                    provider="gcs",
                )
            ]
        ),
        expected_success=False,
        expected_value_is_none=True,
        expected_provider=None,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_CONVERT_PARQUET_EXPORT_CONFIG,
    ids=[tc.name for tc in TEST_CASES_CONVERT_PARQUET_EXPORT_CONFIG],
)
def test_sim_config_parquet_to_parquet_export_config(
    test_case: ConvertParquetExportTestCase,
) -> None:
    """Convert YAML parquet export config to runtime export config."""
    result = sim_config_parquet_to_parquet_export_config(test_case.sim_parquet)

    if test_case.expected_success:
        assert isinstance(result, Success)
        if test_case.expected_value_is_none:
            assert result.value is None
        else:
            assert result.value is not None
            assert result.value.s3_config.provider == test_case.expected_provider
    else:
        assert isinstance(result, Failure)
