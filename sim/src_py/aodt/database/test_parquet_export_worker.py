# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Parquet export worker."""

from dataclasses import dataclass
import os
import urllib.error
from typing import List, Optional
from unittest.mock import Mock, patch, MagicMock
import pytest
from aodt.database.parquet_config import (
    IcebergCatalogType,
    IcebergConfig,
    S3Config,
    S3Provider,
    ParquetExportConfig,
)
from aodt.database.parquet_export_worker import (
    ExportResult,
    ExportTask,
    ExportSummary,
    ParquetExportWorker,
    _execute_export_task,
)
from aodt.fetcher.utils import SIM_CONFIG_YAML_KEY_NAMES


# ---------------------------------------------------------------------------
# S3Config
# ---------------------------------------------------------------------------
class TestS3Config:
    """Tests for S3Config dataclass."""

    def test_s3_config_creation(self) -> None:
        """Test basic S3Config creation with nodes list."""
        config = S3Config(
            endpoint_url="http://localhost:9000",
            bucket="test-bucket",
            nodes=["node1"],
            access_key="aodtadmin",
            secret_key="aodtadmin",
        )
        assert config.nodes == ["node1"]
        assert config.bucket == "test-bucket"
        assert config.provider == S3Provider.S3COMPATIBLE

    def test_s3_config_multiple_nodes(self) -> None:
        """Test S3Config with multiple nodes (shared S3)."""
        config = S3Config(
            endpoint_url="http://localhost:9000",
            bucket="shared-bucket",
            nodes=["node1", "node2", "node3"],
        )
        assert len(config.nodes) == 3
        assert "node2" in config.nodes

    def test_get_credentials_direct(self) -> None:
        """Test getting credentials from direct values."""
        config = S3Config(
            endpoint_url="http://localhost:9000",
            bucket="test-bucket",
            nodes=["node1"],
            access_key="mykey",
            secret_key="mysecret",
        )
        access, secret = config.get_credentials()
        assert access == "mykey"
        assert secret == "mysecret"

    def test_get_credentials_aws_env_vars(self) -> None:
        """Test getting credentials from standard AWS environment variables."""
        config = S3Config(
            endpoint_url="http://localhost:9000",
            bucket="test-bucket",
            nodes=["node1"],
        )
        with patch.dict(
            os.environ,
            {"AWS_ACCESS_KEY_ID": "awskey", "AWS_SECRET_ACCESS_KEY": "awssecret"},
        ):
            access, secret = config.get_credentials()
            assert access == "awskey"
            assert secret == "awssecret"

    def test_get_credentials_none_for_iam(self) -> None:
        """Test that None is returned when no credentials configured (for IAM role)."""
        config = S3Config(
            endpoint_url=None,
            bucket="test-bucket",
            nodes=["node1"],
            provider=S3Provider.AWS,
        )
        with patch.dict(os.environ, {}, clear=True):
            access, secret = config.get_credentials()
            assert access is None
            assert secret is None

    def test_get_credentials_env_substitution(self) -> None:
        """Test environment variable substitution in direct values."""
        config = S3Config(
            endpoint_url="http://localhost:9000",
            bucket="test-bucket",
            nodes=["node1"],
            access_key="${MY_ACCESS_KEY}",
            secret_key="${MY_SECRET_KEY}",
        )
        with patch.dict(
            os.environ,
            {"MY_ACCESS_KEY": "subkey", "MY_SECRET_KEY": "subsecret"},
        ):
            access, secret = config.get_credentials()
            assert access == "subkey"
            assert secret == "subsecret"

    def test_get_s3_url_prefix_s3compatible(self) -> None:
        """Test S3 URL prefix for an S3-compatible endpoint."""
        config = S3Config(
            endpoint_url="http://localhost:9000",
            bucket="test-bucket",
            nodes=["node1"],
            provider=S3Provider.S3COMPATIBLE,
        )
        assert config.get_s3_url_prefix() == "http://localhost:9000/test-bucket"

    def test_get_s3_url_prefix_aws(self) -> None:
        """Test S3 URL prefix for AWS."""
        config = S3Config(
            endpoint_url=None,
            bucket="my-aws-bucket",
            nodes=["node1"],
            provider=S3Provider.AWS,
        )
        assert config.get_s3_url_prefix() == "s3://my-aws-bucket"


# ---------------------------------------------------------------------------
# ParquetExportConfig (no sim_id, no tables)
# ---------------------------------------------------------------------------
class TestParquetExportConfig:  # pylint: disable=too-few-public-methods
    """Tests for ParquetExportConfig dataclass."""

    def test_config_creation_defaults(self) -> None:
        """Test config creation with defaults."""
        s3 = S3Config(
            endpoint_url="http://localhost:9000",
            bucket="test-bucket",
            nodes=["node1"],
        )
        config = ParquetExportConfig(node_id="node1", s3_config=s3)
        assert config.node_id == "node1"
        assert config.s3_config.bucket == "test-bucket"
        assert config.timesteps_per_file == 100
        assert config.max_workers == 2
        assert config.compression == "zstd"
        assert config.verify_exports is True
        assert config.iceberg is None


# ---------------------------------------------------------------------------
# ExportResult
# ---------------------------------------------------------------------------
class TestExportResult:
    """Tests for ExportResult dataclass."""

    def test_export_result_success(self) -> None:
        """Test successful export result."""
        result = ExportResult(
            table="cirs",
            batch_id=0,
            time_start=0,
            time_end=100,
            s3_path="sim/batch=0/cirs_t0_100.parquet",
            rows_exported=1000,
            success=True,
            elapsed_ms=150.5,
        )
        assert result.success is True
        assert result.rows_exported == 1000
        assert result.error_message is None

    def test_export_result_failure(self) -> None:
        """Test failed export result."""
        result = ExportResult(
            table="cirs",
            batch_id=0,
            time_start=0,
            time_end=100,
            s3_path="sim/batch=0/cirs_t0_100.parquet",
            rows_exported=0,
            success=False,
            error_message="Connection timeout",
        )
        assert result.success is False
        assert result.error_message == "Connection timeout"


# ---------------------------------------------------------------------------
# ExportSummary
# ---------------------------------------------------------------------------
class TestExportSummary:  # pylint: disable=too-few-public-methods
    """Tests for ExportSummary dataclass."""

    def test_export_summary(self) -> None:
        """Test export summary creation and to_dict."""
        summary = ExportSummary(
            total_files=10,
            success_count=8,
            failed_count=2,
            total_rows=50000,
            total_time_ms=5000.0,
            failed_files=["file1.parquet", "file2.parquet"],
        )
        d = summary.to_dict()
        assert d["total_files"] == 10
        assert d["success_count"] == 8
        assert d["failed_count"] == 2
        assert d["total_rows"] == 50000
        failed = d["failed_files"]
        assert isinstance(failed, list)
        assert len(failed) == 2


# ---------------------------------------------------------------------------
# ParquetExportWorker
# ---------------------------------------------------------------------------
class TestParquetExportWorker:  # pylint: disable=protected-access
    """Tests for ParquetExportWorker class."""

    @pytest.fixture
    def mock_db_settings(self) -> Mock:
        """Create mock DBSettings."""
        settings = Mock()
        settings.address = "localhost"
        settings.port = 9000
        settings.name = "test_db"
        return settings

    @pytest.fixture
    def sample_config(self) -> ParquetExportConfig:
        """Create sample ParquetExportConfig (per-node, singular s3_config)."""
        return ParquetExportConfig(
            node_id="node1",
            s3_config=S3Config(
                endpoint_url="http://localhost:9000",
                bucket="test-bucket",
                nodes=["node1"],
                access_key="aodtadmin",
                secret_key="aodtadmin",
            ),
            timesteps_per_file=5,
        )

    def _make_worker(
        self,
        sample_config: ParquetExportConfig,
        mock_db_settings: Mock,
        tables: Optional[List[str]] = None,
    ) -> "ParquetExportWorker":
        """Create a worker with defaults."""
        if tables is None:
            tables = ["cirs", "raypaths"]
        return ParquetExportWorker(
            config=sample_config,
            db_settings=mock_db_settings,
            tables=tables,
        )

    # --- Initialization ---

    def test_worker_initialization(
        self, sample_config: ParquetExportConfig, mock_db_settings: Mock
    ) -> None:
        """Test worker initialization sets fields from constructor."""
        worker = self._make_worker(
            sample_config, mock_db_settings, ["cirs", "raypaths"]
        )

        assert worker.node_id == "node1"
        assert worker.s3_config.bucket == "test-bucket"
        assert worker._sim_id == "test_db"
        assert worker._tables == [
            "cirs",
            "raypaths",
        ]
        assert worker.last_exported_time_in_batch == 0
        assert worker.current_batch == -1

        worker.shutdown()

    def test_worker_sim_id_from_db_settings(
        self, sample_config: ParquetExportConfig, mock_db_settings: Mock
    ) -> None:
        """Test that _sim_id comes from db_settings.name."""
        mock_db_settings.name = "my_simulation_run"
        worker = self._make_worker(sample_config, mock_db_settings)

        assert worker._sim_id == "my_simulation_run"
        worker.shutdown()

    def test_worker_tables_from_constructor(
        self, sample_config: ParquetExportConfig, mock_db_settings: Mock
    ) -> None:
        """Test that _tables comes from constructor, not config."""
        worker = self._make_worker(
            sample_config, mock_db_settings, ["cirs", "raypaths", "cfrs"]
        )
        assert worker._tables == [
            "cirs",
            "raypaths",
            "cfrs",
        ]
        worker.shutdown()

    def test_worker_empty_tables(
        self, sample_config: ParquetExportConfig, mock_db_settings: Mock
    ) -> None:
        """Test worker with empty tables list."""
        worker = self._make_worker(sample_config, mock_db_settings, [])
        assert not worker._tables
        worker.shutdown()

    # --- Summary ---

    def test_get_summary_empty(
        self, sample_config: ParquetExportConfig, mock_db_settings: Mock
    ) -> None:
        """Test summary with no exports."""
        worker = self._make_worker(sample_config, mock_db_settings)

        summary = worker.get_summary()
        assert summary.total_files == 0
        assert summary.success_count == 0
        assert summary.total_rows == 0

        worker.shutdown()

    def test_get_summary_with_results(
        self, sample_config: ParquetExportConfig, mock_db_settings: Mock
    ) -> None:
        """Test summary with mixed export results."""
        worker = self._make_worker(sample_config, mock_db_settings)

        worker.export_results = [
            ExportResult(
                table="cirs",
                batch_id=0,
                time_start=0,
                time_end=100,
                s3_path="f1.parquet",
                rows_exported=1000,
                success=True,
            ),
            ExportResult(
                table="cirs",
                batch_id=1,
                time_start=100,
                time_end=200,
                s3_path="f2.parquet",
                rows_exported=0,
                success=False,
                error_message="Error",
            ),
        ]

        summary = worker.get_summary()
        assert summary.total_files == 2
        assert summary.success_count == 1
        assert summary.failed_count == 1
        assert summary.total_rows == 1000
        assert summary.failed_files == ["f2.parquet"]

        worker.shutdown()

    # --- on_timestep_complete ---

    def test_on_timestep_complete_skips_until_interval_reached(
        self, sample_config: ParquetExportConfig, mock_db_settings: Mock
    ) -> None:
        """Test that export is skipped until timesteps_per_file completed timesteps accumulate."""
        sample_config.timesteps_per_file = 5
        worker = self._make_worker(sample_config, mock_db_settings)

        # Complete timesteps 0-3 (4 of 5 needed)
        for t in range(4):
            worker.on_timestep_complete(
                batch_idx=0,
                time_idx_in_batch=t,
                timesteps_per_batch=10,
                db_completed_timesteps={0, 1, 2, 3},
            )

        # Should not have exported yet (need 5 contiguous)
        assert worker.last_exported_time_in_batch == 0
        assert len(worker.pending_futures) == 0

        worker.shutdown()

    def test_on_timestep_complete_triggers_at_threshold(
        self, sample_config: ParquetExportConfig, mock_db_settings: Mock
    ) -> None:
        """Test that export triggers when timesteps_per_file is reached."""
        sample_config.timesteps_per_file = 3
        worker = self._make_worker(sample_config, mock_db_settings, ["cirs"])

        # Notify with 3 completed timesteps
        worker.on_timestep_complete(
            batch_idx=0,
            time_idx_in_batch=2,
            timesteps_per_batch=10,
            db_completed_timesteps={0, 1, 2},
        )

        # Should have submitted export for t0-t3 (one task per table)
        assert worker.last_exported_time_in_batch == 3
        assert len(worker.pending_futures) == 1  # 1 table

        worker.shutdown()

    def test_on_timestep_complete_respects_db_completed(
        self, sample_config: ParquetExportConfig, mock_db_settings: Mock
    ) -> None:
        """Test that export only covers contiguous completed timesteps."""
        sample_config.timesteps_per_file = 3
        worker = self._make_worker(sample_config, mock_db_settings, ["cirs"])

        # timestep 1 is missing from db_completed_timesteps
        worker.on_timestep_complete(
            batch_idx=0,
            time_idx_in_batch=4,
            timesteps_per_batch=10,
            db_completed_timesteps={0, 2, 3, 4},  # gap at 1
        )

        # Only timestep 0 is contiguously complete from start, not enough for threshold=3
        assert worker.last_exported_time_in_batch == 0
        assert len(worker.pending_futures) == 0

        worker.shutdown()

    # --- flush_remaining ---

    def test_flush_remaining_exports_pending(
        self, sample_config: ParquetExportConfig, mock_db_settings: Mock
    ) -> None:
        """Test flush_remaining exports un-exported completed timesteps."""
        sample_config.timesteps_per_file = 100  # High so on_timestep never triggers
        worker = self._make_worker(sample_config, mock_db_settings, ["cirs"])

        # Simulate that on_timestep_complete never triggered (threshold not reached)
        worker.current_batch = 0
        worker.last_exported_time_in_batch = 0

        db_completed = {0, 1, 2}
        worker.flush_remaining(
            batch_idx=0,
            time_idx_in_batch=2,
            timesteps_per_batch=10,
            db_completed_timesteps=db_completed,
        )

        # Should have submitted export for t0-t3
        assert len(worker.pending_futures) == 1  # 1 table
        worker.shutdown()

    def test_flush_remaining_skips_incomplete(
        self, sample_config: ParquetExportConfig, mock_db_settings: Mock
    ) -> None:
        """Test flush_remaining stops at first incomplete timestep."""
        sample_config.timesteps_per_file = 100
        worker = self._make_worker(sample_config, mock_db_settings, ["cirs"])
        worker.current_batch = 0
        worker.last_exported_time_in_batch = 0

        # gap: timestep 1 missing
        db_completed = {0, 2, 3, 4}
        worker.flush_remaining(
            batch_idx=0,
            time_idx_in_batch=4,
            timesteps_per_batch=10,
            db_completed_timesteps=db_completed,
        )

        # Only t0 is contiguously complete → exports t0-t1
        assert len(worker.pending_futures) == 1
        worker.shutdown()

    def test_flush_remaining_noop_when_already_exported(
        self, sample_config: ParquetExportConfig, mock_db_settings: Mock
    ) -> None:
        """Test flush_remaining does nothing when everything is already exported."""
        sample_config.timesteps_per_file = 100
        worker = self._make_worker(sample_config, mock_db_settings, ["cirs"])
        worker.current_batch = 0
        worker.last_exported_time_in_batch = 5  # Already exported up to 5

        db_completed = {0, 1, 2, 3, 4}
        worker.flush_remaining(
            batch_idx=0,
            time_idx_in_batch=4,
            timesteps_per_batch=10,
            db_completed_timesteps=db_completed,
        )

        assert len(worker.pending_futures) == 0
        worker.shutdown()


# ---------------------------------------------------------------------------
# validate_iceberg_catalog
# ---------------------------------------------------------------------------
class TestValidateIcebergCatalog:
    """Tests for ParquetExportWorker.validate_iceberg_catalog."""

    @pytest.fixture
    def mock_db_settings(self) -> Mock:
        """Create mock DBSettings."""
        settings = Mock()
        settings.address = "localhost"
        settings.port = 9000
        settings.name = "test_db"
        return settings

    def _make_worker(
        self,
        mock_db_settings: Mock,
        iceberg: Optional[IcebergConfig] = None,
    ) -> ParquetExportWorker:
        """Create a worker with optional Iceberg config."""
        config = ParquetExportConfig(
            node_id="node1",
            s3_config=S3Config(
                endpoint_url="http://localhost:9000",
                bucket="test-bucket",
                nodes=["node1"],
            ),
            iceberg=iceberg,
        )
        return ParquetExportWorker(
            config=config,
            db_settings=mock_db_settings,
            tables=["cirs"],
        )

    def test_returns_0_when_iceberg_not_configured(
        self, mock_db_settings: Mock
    ) -> None:
        """Validation passes when iceberg is not configured."""
        worker = self._make_worker(mock_db_settings, iceberg=None)
        assert worker.validate_iceberg_catalog() == 0
        worker.shutdown()

    def test_returns_0_for_sql_catalog(self, mock_db_settings: Mock) -> None:
        """SQL catalog skips HTTP check and returns 0."""
        iceberg = IcebergConfig(
            catalog_type=IcebergCatalogType.SQL,
            catalog_uri="sqlite:///iceberg_catalog.db",
        )
        worker = self._make_worker(mock_db_settings, iceberg=iceberg)
        assert worker.validate_iceberg_catalog() == 0
        worker.shutdown()

    def test_returns_0_for_glue_catalog(self, mock_db_settings: Mock) -> None:
        """Glue catalog skips HTTP check and returns 0."""
        iceberg = IcebergConfig(
            catalog_type=IcebergCatalogType.GLUE,
            catalog_uri="",
            aws_region="us-west-2",
        )
        worker = self._make_worker(mock_db_settings, iceberg=iceberg)
        assert worker.validate_iceberg_catalog() == 0
        worker.shutdown()

    def test_rest_returns_0_on_http_200(self, mock_db_settings: Mock) -> None:
        """REST catalog returns 0 when server responds with 200."""
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_response = MagicMock()
            mock_response.status = 200
            mock_response.__enter__ = Mock(return_value=mock_response)
            mock_response.__exit__ = Mock(return_value=False)
            mock_urlopen.return_value = mock_response

            iceberg = IcebergConfig(
                catalog_type=IcebergCatalogType.REST,
                catalog_uri="http://localhost:19120/iceberg/",
            )
            worker = self._make_worker(mock_db_settings, iceberg=iceberg)
            assert worker.validate_iceberg_catalog() == 0
            worker.shutdown()

    def test_rest_returns_neg1_on_non_200(self, mock_db_settings: Mock) -> None:
        """REST catalog returns -1 on non-200 status."""
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_response = MagicMock()
            mock_response.status = 503
            mock_response.__enter__ = Mock(return_value=mock_response)
            mock_response.__exit__ = Mock(return_value=False)
            mock_urlopen.return_value = mock_response

            iceberg = IcebergConfig(
                catalog_type=IcebergCatalogType.REST,
                catalog_uri="http://localhost:19120/iceberg/",
            )
            worker = self._make_worker(mock_db_settings, iceberg=iceberg)
            assert worker.validate_iceberg_catalog() == -1
            worker.shutdown()

    def test_rest_returns_neg1_on_http_error(self, mock_db_settings: Mock) -> None:
        """REST catalog returns -1 on HTTPError (e.g. 404)."""
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.side_effect = urllib.error.HTTPError(
                url="http://localhost:19120/iceberg/v1/config",
                code=404,
                msg="Not Found",
                hdrs=None,  # type: ignore[arg-type]
                fp=None,
            )

            iceberg = IcebergConfig(
                catalog_type=IcebergCatalogType.REST,
                catalog_uri="http://localhost:19120/iceberg/",
            )
            worker = self._make_worker(mock_db_settings, iceberg=iceberg)
            assert worker.validate_iceberg_catalog() == -1
            worker.shutdown()

    def test_rest_returns_neg1_on_url_error(self, mock_db_settings: Mock) -> None:
        """REST catalog returns -1 when server is unreachable."""
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.side_effect = urllib.error.URLError("Connection refused")

            iceberg = IcebergConfig(
                catalog_type=IcebergCatalogType.REST,
                catalog_uri="http://localhost:19120/iceberg/",
            )
            worker = self._make_worker(mock_db_settings, iceberg=iceberg)
            assert worker.validate_iceberg_catalog() == -1
            worker.shutdown()

    def test_rest_returns_neg1_on_generic_exception(
        self, mock_db_settings: Mock
    ) -> None:
        """REST catalog returns -1 on generic exception."""
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.side_effect = OSError("Network unreachable")

            iceberg = IcebergConfig(
                catalog_type=IcebergCatalogType.REST,
                catalog_uri="http://localhost:19120/iceberg/",
            )
            worker = self._make_worker(mock_db_settings, iceberg=iceberg)
            assert worker.validate_iceberg_catalog() == -1
            worker.shutdown()


# ---------------------------------------------------------------------------
# _execute_export_task
# ---------------------------------------------------------------------------
class TestExecuteExportTask:
    """Tests for _execute_export_task function."""

    def _make_task(self, verify: bool = True) -> "ExportTask":
        """Create an ExportTask with common defaults."""
        mock_db_settings = Mock()
        mock_db_settings.address = "localhost"
        mock_db_settings.port = 9000
        mock_db_settings.name = "test_db"

        s3_config = S3Config(
            endpoint_url="http://localhost:9000",
            bucket="test-bucket",
            nodes=["node1"],
            access_key="aodtadmin",
            secret_key="aodtadmin",
        )

        return ExportTask(
            table="cirs",
            batch_id=0,
            time_start=0,
            time_end=100,
            s3_url="http://localhost:9000/test-bucket/test.parquet",
            s3_path="test.parquet",
            db_settings=mock_db_settings,
            s3_config=s3_config,
            sim_id="test_sim",
            worker_id="node1",
            compression="zstd",
            verify=verify,
        )

    def test_execute_task_no_rows(self) -> None:
        """Test export when no rows to export (pre-count == 0)."""
        task = self._make_task(verify=True)

        with patch("clickhouse_driver.Client") as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value = mock_client
            mock_client.execute.return_value = [[0]]

            result = _execute_export_task(task)

            assert result.success is True
            assert result.rows_exported == 0

    def test_execute_task_with_error(self) -> None:
        """Test export when ClickHouse execute raises error."""
        task = self._make_task(verify=True)

        with patch("clickhouse_driver.Client") as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value = mock_client
            # First execute call (pre-count) raises
            mock_client.execute.side_effect = Exception("Connection failed")

            result = _execute_export_task(task)

            assert result.success is False
            assert result.error_message is not None
            assert "Connection failed" in result.error_message

    def test_execute_task_verify_pass(self) -> None:
        """Test export with verification passing (actual == expected)."""
        task = self._make_task(verify=True)

        with patch("clickhouse_driver.Client") as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value = mock_client

            # Calls: (1) pre-count=50, (2) export, (3) s3 count=50
            mock_client.execute.side_effect = [
                [[50]],  # pre-count (expected_rows)
                None,  # export query
                [[50]],  # s3 count (actual_rows) — matches expected
            ]

            result = _execute_export_task(task)

            assert result.success is True
            assert result.rows_exported == 50

    def test_execute_task_verify_fail_mismatch(self) -> None:
        """Test export with verification failing (actual != expected)."""
        task = self._make_task(verify=True)

        with patch("clickhouse_driver.Client") as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value = mock_client

            # pre-count=50, export, s3 has 40 (fewer than expected)
            mock_client.execute.side_effect = [
                [[50]],  # pre-count (expected_rows)
                None,  # export query
                [[40]],  # s3 count (actual_rows) — doesn't match expected
            ]

            result = _execute_export_task(task)

            assert result.success is False
            assert result.error_message is not None
            assert "mismatch" in result.error_message.lower()
            assert result.rows_exported == 40

    def test_execute_task_no_verify(self) -> None:
        """Test export without verification skips count checks."""
        task = self._make_task(verify=False)

        with patch("clickhouse_driver.Client") as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value = mock_client

            # No pre-count, no s3 count; just export
            mock_client.execute.side_effect = [
                None,  # export query
            ]

            result = _execute_export_task(task)

            assert result.success is True
            # actual_rows = expected_rows = 0 (no verify, no count)
            assert result.rows_exported == 0


# ---------------------------------------------------------------------------
# cleanup_previous_run preserves sim config YAML sidecars
# ---------------------------------------------------------------------------
@dataclass
class CleanupPreviousRunTestCase:
    """Test case for cleanup_previous_run sidecar preservation."""

    name: str
    listed_keys: List[str]
    expected_deleted: int
    expected_delete_called: bool
    expected_deleted_keys: List[str]


TEST_CASES_CLEANUP_PREVIOUS_RUN_PRESERVES_SIDECAR: List[CleanupPreviousRunTestCase] = [
    CleanupPreviousRunTestCase(
        name="skips_root_submitted_sidecar_only",
        listed_keys=[
            f"demo-sim/{SIM_CONFIG_YAML_KEY_NAMES.submitted}",
            "demo-sim/sim_config_normalized.yml",
            "demo-sim/cirs/data/batch_0/node0_t0_t100.parquet",
            "demo-sim/cirs/data/batch_0/node0_t100_t200.parquet",
            f"demo-sim/cirs/{SIM_CONFIG_YAML_KEY_NAMES.submitted}",
            "demo-sim/cirs/sim_config_normalized.yml",
        ],
        expected_deleted=5,
        expected_delete_called=True,
        expected_deleted_keys=[
            "demo-sim/sim_config_normalized.yml",
            "demo-sim/cirs/data/batch_0/node0_t0_t100.parquet",
            "demo-sim/cirs/data/batch_0/node0_t100_t200.parquet",
            f"demo-sim/cirs/{SIM_CONFIG_YAML_KEY_NAMES.submitted}",
            "demo-sim/cirs/sim_config_normalized.yml",
        ],
    ),
    CleanupPreviousRunTestCase(
        name="only_root_submitted_sidecar_makes_no_delete_call",
        listed_keys=[
            f"demo-sim/{SIM_CONFIG_YAML_KEY_NAMES.submitted}",
        ],
        expected_deleted=0,
        expected_delete_called=False,
        expected_deleted_keys=[],
    ),
]


def _make_cleanup_worker() -> ParquetExportWorker:
    """Return a ParquetExportWorker for cleanup tests."""
    db_settings = Mock()
    db_settings.address = "ch"
    db_settings.name = "demo-sim"
    db_settings.port = 9000
    s3_config = S3Config(
        endpoint_url="http://local-s3:9000",
        bucket="results",
        nodes=["node0"],
        access_key="k",
        secret_key="s",
        provider=S3Provider.S3COMPATIBLE,
    )
    config = ParquetExportConfig(node_id="node0", s3_config=s3_config)
    return ParquetExportWorker(
        config=config,
        db_settings=db_settings,
        tables=["cirs"],
    )


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_CLEANUP_PREVIOUS_RUN_PRESERVES_SIDECAR,
    ids=[tc.name for tc in TEST_CASES_CLEANUP_PREVIOUS_RUN_PRESERVES_SIDECAR],
)
def test_cleanup_previous_run_preserves_sim_config_yaml_sidecars(
    test_case: CleanupPreviousRunTestCase,
) -> None:
    """Verify cleanup keeps root YAML sidecars but deletes nested matches."""
    worker = _make_cleanup_worker()
    s3_mock = MagicMock()
    paginator = MagicMock()
    s3_mock.get_paginator.return_value = paginator
    paginator.paginate.return_value = [
        {"Contents": [{"Key": key} for key in test_case.listed_keys]}
    ]

    try:
        with patch("boto3.client") as mock_boto3:
            mock_boto3.return_value = s3_mock
            deleted = worker.cleanup_previous_run()

        assert deleted == test_case.expected_deleted
        s3_mock.get_paginator.assert_called_once_with("list_objects_v2")
        paginator.paginate.assert_called_once_with(Bucket="results", Prefix="demo-sim/")
        if not test_case.expected_delete_called:
            s3_mock.delete_objects.assert_not_called()
        else:
            s3_mock.delete_objects.assert_called_once()
            delete_arg = s3_mock.delete_objects.call_args.kwargs["Delete"]
            sent_keys = [obj["Key"] for obj in delete_arg["Objects"]]
            assert set(sent_keys) == set(test_case.expected_deleted_keys)
    finally:
        worker.shutdown()
