# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parquet export worker for exporting ClickHouse data to S3."""
# pylint: disable=too-many-lines,too-many-instance-attributes,broad-exception-caught
# pylint: disable=import-outside-toplevel,reimported,redefined-outer-name

from concurrent.futures import ProcessPoolExecutor, Future, wait, FIRST_COMPLETED
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Dict, Set
import multiprocessing as mp
import logging
import time

from clickhouse_driver import Client
import pyarrow.fs as pafs
from pyiceberg.catalog import Catalog
from pyiceberg.table import Table

from aodt.database.parquet_config import (
    ParquetExportConfig,
    S3Config,
    IcebergConfig,
)
from aodt.database import DBSettings  # type: ignore[attr-defined]
from aodt.fetcher.utils import SIM_CONFIG_YAML_KEY_NAMES
from aodt.logger.log import setup_worker_process_logging

_PRESERVED_CLEANUP_ROOT_FILES = frozenset({SIM_CONFIG_YAML_KEY_NAMES.submitted})


_NOISY_S3_LOGGERS = ("botocore", "aiobotocore", "s3fs", "urllib3", "pyiceberg")


def _quiet_s3_loggers() -> None:
    """Suppress verbose DEBUG logs from s3fs/aiobotocore/botocore/pyiceberg."""
    for name in _NOISY_S3_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def _parquet_worker_init(log_level: int) -> None:
    """Initialize a Parquet export worker process.

    Runs once per worker via the ProcessPoolExecutor initializer. Gives the
    worker the parent's log level and console handlers, so its log lines show
    up in the server output, and quiets the S3 and ClickHouse client
    libraries, whose DEBUG output is per request and would flood the log.

    Args:
        log_level: Logging level of the parent process' root logger
    """
    setup_worker_process_logging(log_level)
    _quiet_s3_loggers()
    logging.getLogger("clickhouse_driver").setLevel(logging.INFO)


def _parquet_warmup_func(worker_idx: int) -> None:
    """Pre-spawn a Parquet export worker process.

    Submitted once per worker slot immediately after executor construction, before
    the parent opens any Iceberg SQL catalog.  Workers started here carry no
    SQLAlchemy/SQLite connection-pool state, keeping CPython's cyclic GC fast when
    the workers later execute clickhouse_driver-heavy export tasks.

    Args:
        worker_idx: Index of the worker process (for logging only)
    """
    process = mp.current_process()
    logging.info(
        f"Parquet export worker {worker_idx} (PID: {process.pid}) initialized",
    )


@dataclass
class ExportResult:
    """
    Result of a single file export operation.

    Attributes:
        table: Name of the table exported
        batch_id: Batch index
        time_start: Start time index (inclusive)
        time_end: End time index (exclusive)
        s3_path: Full S3 URL where file was written (e.g., http://host:port/bucket/key)
        rows_exported: Number of rows exported
        success: Whether export was successful
        error_message: Error message if export failed
        elapsed_ms: Time taken for export in milliseconds
    """

    table: str
    batch_id: int
    time_start: int
    time_end: int
    s3_path: str
    rows_exported: int
    success: bool
    error_message: Optional[str] = None
    elapsed_ms: float = 0.0


@dataclass
class ExportTask:
    """
    Task definition for a single export operation.

    Attributes:
        table: Name of the table to export
        batch_id: Batch index
        time_start: Start time index (inclusive)
        time_end: End time index (exclusive)
        s3_url: Full S3 URL to write to
        s3_path: S3 key for tracking
        db_settings: ClickHouse connection settings
        s3_config: S3 configuration
        sim_id: Simulation ID
        worker_id: Worker/node ID
        compression: Parquet compression method
        verify: Whether to verify row count after export
        iceberg_config: Optional Iceberg config for table registration
    """

    table: str
    batch_id: int
    time_start: int
    time_end: int
    s3_url: str
    s3_path: str
    db_settings: DBSettings
    s3_config: S3Config
    sim_id: str
    worker_id: str
    compression: str
    verify: bool
    iceberg_config: Optional[IcebergConfig] = None


def _execute_export_task(task: ExportTask) -> ExportResult:
    """
    Execute a single export task in a worker process.

    Uses ClickHouse's INSERT INTO FUNCTION s3() for direct streaming to S3.

    Args:
        task: ExportTask containing all export parameters

    Returns:
        ExportResult with success/failure status and row counts
    """
    start_time = time.time()

    try:
        from clickhouse_driver import Client

        # Create ClickHouse client
        client = Client(
            host=task.db_settings.address,
            port=task.db_settings.port,
            database=task.db_settings.name,
        )

        # Get credentials
        access_key, secret_key = task.s3_config.get_credentials()

        where_clause = (
            f"WHERE time_idx >= {task.time_start} " f"AND time_idx < {task.time_end}"
        )

        # Count source rows if verification is enabled
        expected_rows = 0
        if task.verify:
            count_query = f"SELECT count(*) FROM {task.table} {where_clause}"
            result = client.execute(count_query)
            expected_rows = result[0][0] if result else 0

            if expected_rows == 0:
                logging.debug(
                    f"No rows to export for {task.table} "
                    f"t{task.time_start}-{task.time_end}"
                )
                elapsed_ms = (time.time() - start_time) * 1000
                return ExportResult(
                    table=task.table,
                    batch_id=task.batch_id,
                    time_start=task.time_start,
                    time_end=task.time_end,
                    s3_path=task.s3_url,
                    rows_exported=0,
                    success=True,
                    elapsed_ms=elapsed_ms,
                )

        # Build export query
        # Use INSERT INTO FUNCTION s3() for direct streaming to S3
        if access_key and secret_key:
            export_query = f"""
                INSERT INTO FUNCTION s3(
                    '{task.s3_url}',
                    '{access_key}', '{secret_key}',
                    'Parquet'
                )
                SELECT *, '{task.sim_id}' as sim_id, '{task.worker_id}' as worker_id
                FROM {task.table}
                {where_clause}
                SETTINGS output_format_parquet_compression_method = '{task.compression}'
            """
        else:
            # IAM role - no credentials in query
            export_query = f"""
                INSERT INTO FUNCTION s3(
                    '{task.s3_url}',
                    'Parquet'
                )
                SELECT *, '{task.sim_id}' as sim_id, '{task.worker_id}' as worker_id
                FROM {task.table}
                {where_clause}
                SETTINGS output_format_parquet_compression_method = '{task.compression}'
            """

        # Current policy (intended for now): fail if target parquet file already exists.
        # Overwrite behavior may be added later for resume support.
        client.execute(export_query)

        # Verify export if enabled
        actual_rows = expected_rows  # Assume success if not verifying
        if task.verify and expected_rows > 0:
            # Read back row count from S3 Parquet file
            if access_key and secret_key:
                verify_query = f"""
                    SELECT count(*) FROM s3(
                        '{task.s3_url}',
                        '{access_key}', '{secret_key}',
                        'Parquet'
                    )
                """
            else:
                verify_query = f"""
                    SELECT count(*) FROM s3('{task.s3_url}', 'Parquet')
                """

            result = client.execute(verify_query)
            actual_rows = result[0][0] if result else 0

            if actual_rows != expected_rows:
                elapsed_ms = (time.time() - start_time) * 1000
                return ExportResult(
                    table=task.table,
                    batch_id=task.batch_id,
                    time_start=task.time_start,
                    time_end=task.time_end,
                    s3_path=task.s3_url,
                    rows_exported=actual_rows,
                    success=False,
                    error_message=(
                        f"Row count mismatch: expected {expected_rows}, "
                        f"got {actual_rows}"
                    ),
                    elapsed_ms=elapsed_ms,
                )

        elapsed_ms = (time.time() - start_time) * 1000
        logging.debug(
            f"Exported {task.table} t{task.time_start}-{task.time_end}: "
            f"{actual_rows} rows in {elapsed_ms:.1f}ms"
        )

        return ExportResult(
            table=task.table,
            batch_id=task.batch_id,
            time_start=task.time_start,
            time_end=task.time_end,
            s3_path=task.s3_url,
            rows_exported=actual_rows,
            success=True,
            elapsed_ms=elapsed_ms,
        )

    except Exception as e:
        elapsed_ms = (time.time() - start_time) * 1000
        logging.error(f"Export failed for {task.table}: {e}")
        return ExportResult(
            table=task.table,
            batch_id=task.batch_id,
            time_start=task.time_start,
            time_end=task.time_end,
            s3_path=task.s3_url,
            rows_exported=0,
            success=False,
            error_message=str(e),
            elapsed_ms=elapsed_ms,
        )


@dataclass
class ExportSummary:
    """Summary of all export operations."""

    total_files: int = 0
    success_count: int = 0
    failed_count: int = 0
    total_rows: int = 0
    total_time_ms: float = 0.0
    failed_files: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        """Convert to dictionary for logging/serialization."""
        return {
            "total_files": self.total_files,
            "success_count": self.success_count,
            "failed_count": self.failed_count,
            "total_rows": self.total_rows,
            "total_time_ms": self.total_time_ms,
            "failed_files": self.failed_files,
        }


class ParquetExportWorker:
    """
    Worker for exporting ClickHouse data to Parquet files in S3.

    Uses a ProcessPoolExecutor to export data asynchronously without blocking
    the main simulation loop. Exports are triggered periodically based on
    timesteps_per_file.

    Usage:
        worker = ParquetExportWorker(config, "node1", db_settings, tables=["cirs", "raypaths"])

        # Clean up files from previous run with same sim_id
        worker.cleanup_previous_run()

        # After each timestep
        worker.on_timestep_complete(batch_idx, time_idx_in_batch, timesteps_per_batch)

        # At simulation end
        worker.flush_remaining(batch_idx, time_idx_in_batch, timesteps_per_batch, db_completed)

        # Wait for all exports and get results
        result = worker.join_all()
        summary = worker.get_summary()
        worker.shutdown()
    """

    def __init__(
        self,
        config: ParquetExportConfig,
        db_settings: DBSettings,
        tables: List[str],
        mp_context_method: str = "forkserver",
    ):
        """
        Initialize the Parquet export worker.

        Args:
            config: Per-node ParquetExportConfig (node_id, S3, compression, etc.)
            db_settings: ClickHouse connection settings
            tables: List of table names to export (from db opt_in_tables)
            mp_context_method: Multiprocessing start method ("forkserver",
                "spawn", or "fork"). The default is "forkserver": the parent
                is a multithreaded gRPC/CUDA process, and "fork" copies every
                lock in whatever state another thread left it, so a child can
                block forever on its first log call.
        """
        self.config = config
        self.s3_config = config.s3_config
        self.node_id = config.node_id
        self.db_settings = db_settings
        self._sim_id = db_settings.name
        self._tables = list(tables) if tables else []

        # Use db_settings.name as iceberg database/namespace if not explicitly set
        if config.iceberg and not config.iceberg.database:
            config.iceberg.database = db_settings.name

        # Create process pool
        mp_context = mp.get_context(mp_context_method)
        self.executor = ProcessPoolExecutor(
            max_workers=config.max_workers,
            mp_context=mp_context,
            initializer=_parquet_worker_init,
            initargs=(logging.getLogger().getEffectiveLevel(),),
        )

        # Track pending futures and results
        self.pending_futures: List[Future[ExportResult]] = []
        self.export_results: List[ExportResult] = []

        # Track last exported position within batch
        self.last_exported_time_in_batch: int = 0
        self.current_batch: int = -1  # Track current batch for reset detection

        # Shutdown guard
        self._shutdown: bool = False

        # Iceberg catalog cache (initialized lazily)
        self._iceberg_catalog: Optional[Catalog] = None
        self._iceberg_tables: Dict[str, Table] = {}
        self._iceberg_fs: Optional[pafs.S3FileSystem] = None
        self._iceberg_failed: bool = False

        logging.info(
            f"ParquetExportWorker initialized for node {self.node_id}, "
            f"bucket {self.s3_config.bucket}, "
            f"export every {config.timesteps_per_file} timesteps"
        )

    def warmup_processes(self) -> None:
        """Pre-spawn all worker processes by submitting one dummy task per slot.

        Must be called immediately after construction and before any Iceberg catalog
        is opened.  Workers forked here inherit no SQLAlchemy/SQLite state, so
        CPython's cyclic GC stays fast when workers later run clickhouse_driver code.

        Raises:
            Exception: propagates if any warmup future raises, so callers can abort
                before any unsafe lazy fork occurs.
        """
        start_time = time.time()
        futures = [
            self.executor.submit(_parquet_warmup_func, idx)
            for idx in range(self.config.max_workers)
        ]
        for future in futures:
            future.result()
        elapsed_ms = (time.time() - start_time) * 1000
        logging.info(
            f"Parquet export process pool warmup completed in {elapsed_ms:.1f} ms"
        )

    def validate_iceberg_catalog(  # pylint: disable=too-many-return-statements
        self,
    ) -> int:
        """
        Validate that the Iceberg catalog is reachable.

        Returns:
            0 if catalog is accessible, -1 otherwise
        """
        if not self.config.iceberg:
            logging.debug("Iceberg not enabled, skipping catalog validation")
            return 0

        iceberg_config = self.config.iceberg
        logging.info(
            f"Validating Iceberg catalog: type={iceberg_config.catalog_type.value}, "
            f"uri={iceberg_config.catalog_uri}"
        )

        # For REST catalog, check connectivity before proceeding
        if iceberg_config.catalog_type.value == "rest" and iceberg_config.catalog_uri:
            import urllib.request
            import urllib.error

            # Test the config endpoint
            test_url = iceberg_config.catalog_uri.rstrip("/") + "/v1/config"
            try:
                req = urllib.request.Request(test_url, method="GET")
                req.add_header("Accept", "application/json")
                with urllib.request.urlopen(req, timeout=10) as response:
                    if response.status == 200:
                        logging.info(
                            f"Iceberg REST catalog is accessible: {iceberg_config.catalog_uri}"
                        )
                        return 0
                    logging.error(
                        f"Iceberg REST catalog returned status {response.status}: {test_url}"
                    )
                    return -1
            except urllib.error.HTTPError as e:
                logging.error(
                    f"Iceberg REST catalog HTTP error {e.code}: {test_url}\n"
                    f"  Make sure Nessie is running with Iceberg REST enabled (version 0.100+)"
                )
                return -1
            except urllib.error.URLError as e:
                logging.error(
                    f"Cannot connect to Iceberg REST catalog.\n"
                    f"  URI: {iceberg_config.catalog_uri}\n"
                    f"  Error: {e.reason}\n"
                    f"  Check that:\n"
                    f"    - The catalog server (e.g. Nessie) is running\n"
                    f"    - The URI and port are correct\n"
                    f"    - The host is reachable from this machine"
                )
                return -1
            except Exception as e:
                logging.error(f"Failed to validate Iceberg catalog: {e}")
                return -1

        # For other catalog types (sql, glue), we can't easily pre-validate
        return 0

    def validate_clickhouse_s3_connectivity(self, timeout_seconds: int = 10) -> int:
        """
        Validate that ClickHouse can reach the S3 endpoint.

        Runs a lightweight S3 query through ClickHouse with a timeout to detect
        connectivity issues early, rather than hanging indefinitely during export.

        Args:
            timeout_seconds: Maximum seconds to wait for the connectivity test.

        Returns:
            0 if ClickHouse can reach S3, -1 otherwise.
        """
        s3_prefix = self.s3_config.get_s3_url_prefix()
        access_key, secret_key = self.s3_config.get_credentials()
        test_key = "__ch_s3_connectivity_test.csv"
        test_url = f"{s3_prefix}/{test_key}"

        if access_key and secret_key:
            test_query = (
                f"INSERT INTO FUNCTION s3('{test_url}', "
                f"'{access_key}', '{secret_key}', 'CSV', 'x UInt8') "
                f"VALUES (1)"
            )
        else:
            test_query = (
                f"INSERT INTO FUNCTION s3('{test_url}', "
                f"'CSV', 'x UInt8') VALUES (1)"
            )

        logging.info(
            f"Validating ClickHouse -> S3 connectivity: "
            f"{self.db_settings.address}:{self.db_settings.port} -> {s3_prefix} "
            f"(timeout={timeout_seconds}s)"
        )

        try:
            client = Client(
                host=self.db_settings.address,
                port=self.db_settings.port,
                database=self.db_settings.name,
                send_receive_timeout=timeout_seconds,
                connect_timeout=timeout_seconds,
            )
            client.execute(test_query)
        except Exception as e:
            err_msg = str(e).lower()
            if "timeout" in err_msg or "timed out" in err_msg:
                logging.error(
                    f"ClickHouse cannot reach S3 endpoint within "
                    f"{timeout_seconds}s.\n"
                    f"  ClickHouse: {self.db_settings.address}:"
                    f"{self.db_settings.port}\n"
                    f"  S3 endpoint: {self.s3_config.endpoint_url}\n"
                    f"  Bucket: {self.s3_config.bucket}\n"
                    f"  Check that:\n"
                    f"    - ClickHouse can resolve and reach the S3 "
                    f"host\n"
                    f"    - If using 'localhost', try the container/service "
                    f"name or host IP instead\n"
                    f"    - Network/firewall rules allow ClickHouse -> S3 "
                    f"traffic"
                )
                return -1
            logging.error(f"ClickHouse -> S3 connectivity check failed: {e}")
            return -1

        # Clean up test file
        try:
            s3 = self.s3_config.get_boto3_client()
            s3.delete_object(Bucket=self.s3_config.bucket, Key=test_key)
        except Exception:
            pass

        logging.info("ClickHouse -> S3 connectivity verified")
        return 0

    def has_exportable_data(
        self,
        tables: Optional[List[str]] = None,
        time_indices: Optional[List[int]] = None,
    ) -> bool:
        """Check whether any of the specified ClickHouse tables contain data.

        Args:
            tables: Table names to check. Falls back to self._tables if None.
            time_indices: If provided, only check for rows within this range.

        Returns:
            True if at least one table has rows, False otherwise.
        """
        check_tables = tables if tables else self._tables
        if not check_tables:
            return False

        if time_indices is not None:
            where = (
                f"WHERE time_idx >= {min(time_indices)} "
                f"AND time_idx <= {max(time_indices)}"
            )
        else:
            where = ""

        try:
            client = Client(
                host=self.db_settings.address,
                port=self.db_settings.port,
                database=self.db_settings.name,
            )
            return any(
                client.execute(f"SELECT count() FROM {t} {where}")[0][0] > 0
                for t in check_tables
            )
        except Exception as e:
            logging.warning(f"Failed to check table data: {e}")
            return True  # Assume data exists so caller proceeds

    def export_setup_tables(self, tables: List[str]) -> int:
        """
        Export one-time setup tables.

        These tables are small and only written once at simulation start.
        Each table is exported as a single Parquet file.

        Args:
            tables: List of table names to export.

        Returns:
            Number of tables exported successfully, or -1 on error
        """
        s3_prefix = self.s3_config.get_s3_url_prefix()
        exported_count = 0

        for table in tables:
            try:

                client = Client(
                    host=self.db_settings.address,
                    port=self.db_settings.port,
                    database=self.db_settings.name,
                )

                # Check row count
                result = client.execute(f"SELECT count() FROM {table}")
                row_count = result[0][0] if result else 0

                if row_count == 0:
                    logging.debug(f"Setup table {table} is empty, skipping export")
                    continue

                # S3 path: sim_id/table_name/data/table_name.parquet
                s3_path = f"{self._sim_id}/{table}/data/{table}.parquet"
                s3_url = f"{s3_prefix}/{s3_path}"

                # Build export query (with or without credentials for IAM)
                access_key, secret_key = self.s3_config.get_credentials()
                if access_key and secret_key:
                    query = f"""
                        INSERT INTO FUNCTION s3(
                            '{s3_url}',
                            '{access_key}', '{secret_key}',
                            'Parquet'
                        )
                        SETTINGS s3_create_new_file_on_insert=0
                        SELECT * FROM {table}
                    """
                else:
                    query = f"""
                        INSERT INTO FUNCTION s3(
                            '{s3_url}',
                            'Parquet'
                        )
                        SETTINGS s3_create_new_file_on_insert=0
                        SELECT * FROM {table}
                    """

                client.execute(query)
                logging.info(
                    f"Exported setup table {table} ({row_count} rows) to {s3_path}"
                )
                exported_count += 1

                # Register with Iceberg if enabled
                if self.config.iceberg:
                    if not self._add_file_to_iceberg(table, s3_url):
                        logging.error(
                            f"Iceberg registration failed for setup table {table}. "
                            f"Stopping parquet export."
                        )
                        return -1

            except Exception as e:
                logging.warning(f"Failed to export setup table {table}: {e}")
                # Continue with other tables

        if exported_count > 0:
            logging.info(f"Exported {exported_count} setup tables")

        return exported_count

    @staticmethod
    def _quiet_s3_loggers() -> None:
        """Suppress verbose DEBUG logs from s3fs/aiobotocore/botocore."""
        _quiet_s3_loggers()

    def build_catalog_properties(self, iceberg_config: IcebergConfig) -> Dict[str, str]:
        """Build catalog properties dict with S3 credentials and region."""
        access_key, secret_key = self.s3_config.get_credentials()
        warehouse = f"s3://{self.s3_config.bucket}"
        catalog_props = iceberg_config.to_catalog_properties(warehouse)
        if self.s3_config.endpoint_url:
            catalog_props["s3.endpoint"] = self.s3_config.endpoint_url
            catalog_props["s3.path-style-access"] = "true"
        if access_key and secret_key:
            # s3.* props are for S3 file I/O; client.* props are for the
            # catalog API client (e.g. Glue boto3 client in PyIceberg).
            catalog_props["s3.access-key-id"] = access_key
            catalog_props["s3.secret-access-key"] = secret_key
            catalog_props["client.access-key-id"] = access_key
            catalog_props["client.secret-access-key"] = secret_key
        if self.s3_config.region:
            catalog_props["s3.region"] = self.s3_config.region
            catalog_props["client.region"] = self.s3_config.region
            if "region_name" not in catalog_props:
                catalog_props["region_name"] = self.s3_config.region
        return catalog_props

    def _init_iceberg_catalog(self) -> bool:  # noqa: C901
        """
        Initialize Iceberg catalog and cache it for reuse.

        Returns:
            True if successful, False otherwise
        """
        if self._iceberg_catalog is not None:
            return True  # Already initialized
        if self._iceberg_failed:
            return False

        # Suppress verbose DEBUG logs from s3fs/aiobotocore/botocore
        self._quiet_s3_loggers()

        if not self.config.iceberg:
            return False

        try:
            from pyiceberg.catalog import load_catalog
            import pyarrow.fs as pafs

            iceberg_config = self.config.iceberg
            access_key, secret_key = self.s3_config.get_credentials()

            # Configure S3 filesystem for PyArrow
            if self.s3_config.endpoint_url:
                endpoint = self.s3_config.endpoint_url.replace("http://", "").replace(
                    "https://", ""
                )
                self._iceberg_fs = pafs.S3FileSystem(
                    access_key=access_key,
                    secret_key=secret_key,
                    endpoint_override=endpoint,
                    scheme=(
                        "http"
                        if self.s3_config.endpoint_url.startswith("http://")
                        else "https"
                    ),
                )
            else:
                self._iceberg_fs = pafs.S3FileSystem(
                    access_key=access_key,
                    secret_key=secret_key,
                    region=self.s3_config.region,
                )

            catalog_props = self.build_catalog_properties(iceberg_config)

            logging.info(
                f"Initializing Iceberg catalog: type={iceberg_config.catalog_type.value}, "
                f"name={iceberg_config.catalog_name}, uri={iceberg_config.catalog_uri}"
            )

            self._iceberg_catalog = load_catalog(
                iceberg_config.catalog_name,
                **catalog_props,
            )

            # Create namespace if needed
            try:
                self._iceberg_catalog.create_namespace(iceberg_config.database)
            except Exception:
                pass  # Namespace may already exist

            return True

        except ImportError as e:
            logging.error(f"PyIceberg not available: {e}")
            self._iceberg_failed = True
            return False
        except Exception as e:
            err = str(e)
            if "not known" in err.lower() or "warehouse" in err.lower():
                logging.error(
                    f"Iceberg catalog does not recognize warehouse "
                    f"'s3://{self.s3_config.bucket}'.\n"
                    f"  Check that:\n"
                    f"    - The bucket '{self.s3_config.bucket}' is registered "
                    f"as a warehouse in the catalog server\n"
                    f"    - For Nessie: configure 'nessie.catalog.default-warehouse' "
                    f"or register the warehouse via the Nessie API\n"
                    f"    - The catalog URI '{iceberg_config.catalog_uri}' is correct\n"
                    f"  Original error: {e}"
                )
            else:
                logging.error(
                    f"Failed to initialize Iceberg catalog: {e}\n"
                    f"  Catalog type: {iceberg_config.catalog_type.value}\n"
                    f"  Catalog URI: {iceberg_config.catalog_uri}\n"
                    f"  Warehouse: s3://{self.s3_config.bucket}"
                )
            self._iceberg_failed = True
            return False

    def _get_or_create_iceberg_table(  # noqa: C901
        self, table_name: str, s3_path: str
    ) -> Optional[Table]:
        """
        Get or create an Iceberg table, caching for reuse.

        Args:
            table_name: Short table name (e.g., "cirs")
            s3_path: S3 path to a Parquet file (used for schema inference if creating)

        Returns:
            Table object or None if failed
        """
        if table_name in self._iceberg_tables:
            return self._iceberg_tables[table_name]

        if not self._init_iceberg_catalog():
            return None

        try:
            from pyiceberg.exceptions import NoSuchTableError
            import pyarrow.parquet as pq

            iceberg_config = self.config.iceberg
            if iceberg_config is None or self._iceberg_catalog is None:
                return None
            full_table_name = f"{iceberg_config.database}.{table_name}"

            def create_fresh_table() -> Table:
                """Create a new table from Parquet schema."""
                assert self._iceberg_catalog is not None
                bucket_path = s3_path.replace("s3://", "")
                pq_file = pq.ParquetFile(bucket_path, filesystem=self._iceberg_fs)
                arrow_schema = pq_file.schema_arrow

                # Table location: s3://bucket/sim_id/table_name
                # Note: Nessie REST ignores this and uses its own paths,
                # but SQL/Glue/Hive catalogs respect it
                table_location = (
                    f"s3://{self.s3_config.bucket}/{self._sim_id}/{table_name}"
                )

                new_table = self._iceberg_catalog.create_table(
                    full_table_name,
                    schema=arrow_schema,
                    location=table_location,
                )
                logging.info(f"Created Iceberg table {full_table_name}")
                return new_table

            try:
                table = self._iceberg_catalog.load_table(full_table_name)

                # Validate that the table's metadata is accessible
                # Try to access the metadata to detect stale references
                try:
                    _ = table.current_snapshot()
                except FileNotFoundError as e:
                    # Table exists in catalog but metadata files missing in S3
                    # Drop and recreate with fresh metadata
                    logging.warning(
                        f"Table {full_table_name} has stale metadata, "
                        f"dropping and recreating: {e}"
                    )
                    self._iceberg_catalog.drop_table(full_table_name)
                    table = create_fresh_table()

            except NoSuchTableError:
                table = create_fresh_table()

            self._iceberg_tables[table_name] = table
            return table

        except Exception as e:
            logging.warning(f"Failed to get/create Iceberg table {table_name}: {e}")
            return None

    def _add_file_to_iceberg(self, table_name: str, s3_url: str) -> bool:  # noqa: C901
        """
        Add a Parquet file to an Iceberg table.

        Args:
            table_name: Short table name (e.g., "cirs")
            s3_url: Full S3 URL to the Parquet file

        Returns:
            True if successful, False otherwise
        """
        if not self.config.iceberg:
            return False

        # Convert HTTP URL to s3:// format
        if s3_url.startswith("http://") or s3_url.startswith("https://"):
            parts = s3_url.split("/", 4)
            if len(parts) >= 5:
                bucket = parts[3]
                path = parts[4]
                s3_path = f"s3://{bucket}/{path}"
            else:
                s3_path = s3_url
        else:
            s3_path = s3_url

        max_retries = 3
        for attempt in range(max_retries):
            try:
                table = self._get_or_create_iceberg_table(table_name, s3_path)
                if table is None:
                    return False

                table.add_files(file_paths=[s3_path])
                logging.info(
                    f"Added {s3_path} to Iceberg table {self.config.iceberg.database}.{table_name}"
                )
                return True

            except Exception as e:
                error_name = type(e).__name__
                # Check for commit conflict (optimistic concurrency failure)
                if "Commit" in error_name or "conflict" in str(e).lower():
                    if attempt < max_retries - 1:
                        logging.warning(
                            f"Iceberg commit conflict (attempt {attempt + 1}/{max_retries}), "
                            f"refreshing table and retrying..."
                        )
                        # Refresh table to get latest metadata
                        if table_name in self._iceberg_tables:
                            del self._iceberg_tables[table_name]
                        continue
                logging.warning(f"Failed to add file to Iceberg: {e}")
                return False

        logging.error(f"Failed to add file to Iceberg after {max_retries} attempts")
        return False

    def validate_bucket(self) -> int:
        """
        Validate that the S3 bucket exists and is accessible.

        Returns:
            0 if bucket exists and is accessible, -1 otherwise
        """
        try:
            import boto3

            access_key, secret_key = self.s3_config.get_credentials()

            s3_client_kwargs = {}
            if self.s3_config.endpoint_url:
                s3_client_kwargs["endpoint_url"] = self.s3_config.endpoint_url
            if access_key and secret_key:
                s3_client_kwargs["aws_access_key_id"] = access_key
                s3_client_kwargs["aws_secret_access_key"] = secret_key

            s3 = boto3.client(
                "s3",
                region_name=self.s3_config.region,
                config=self.s3_config.boto3_client_config(
                    connect_timeout=5,
                    read_timeout=5,
                    retries={"max_attempts": 2},
                ),
                **s3_client_kwargs,
            )

            s3.head_bucket(Bucket=self.s3_config.bucket)
            logging.debug(f"Bucket {self.s3_config.bucket} exists and is accessible")
            return 0

        except Exception as e:
            from botocore.exceptions import (
                ConnectTimeoutError,
                EndpointConnectionError,
                ConnectionClosedError,
            )

            endpoint = self.s3_config.endpoint_url or "S3"
            if isinstance(
                e,
                (
                    ConnectTimeoutError,
                    EndpointConnectionError,
                    ConnectionClosedError,
                    ConnectionError,
                ),
            ):
                logging.error(
                    f"Cannot connect to S3 endpoint '{endpoint}'.\n"
                    f"  Check that:\n"
                    f"    - The endpoint URL is correct\n"
                    f"    - The S3 service is running\n"
                    f"    - Network/firewall rules allow access"
                )
            else:
                error_code = getattr(e, "response", {}).get("Error", {}).get("Code", "")
                if error_code in ("404", "NoSuchBucket"):
                    logging.error(
                        f"Bucket '{self.s3_config.bucket}' does not exist. "
                        f"Please create it first on {endpoint}"
                    )
                elif error_code in ("403", "AccessDenied"):
                    logging.error(
                        f"Access denied to bucket '{self.s3_config.bucket}'. "
                        "Check your credentials."
                    )
                else:
                    logging.error(f"Failed to validate bucket: {e}")
            return -1

    def cleanup_previous_run(self) -> int:
        """
        Clean up files from a previous run with the same sim_id.

        Deletes all Parquet files for this sim_id from S3 and
        drops Iceberg tables if configured.

        Returns:
            Number of files deleted, or -1 on error
        """
        try:
            import boto3

            # Get S3 credentials
            access_key, secret_key = self.s3_config.get_credentials()

            # Configure boto3 client
            s3_client_kwargs = {}
            if self.s3_config.endpoint_url:
                s3_client_kwargs["endpoint_url"] = self.s3_config.endpoint_url
            if access_key and secret_key:
                s3_client_kwargs["aws_access_key_id"] = access_key
                s3_client_kwargs["aws_secret_access_key"] = secret_key

            s3 = boto3.client(
                "s3",
                region_name=self.s3_config.region,
                config=self.s3_config.boto3_client_config(),
                **s3_client_kwargs,
            )

            # List and delete objects with this sim_id prefix
            # Path format: {sim_id}/{table}/data/batch_{batch_idx}/{node_id}_t{start}_t{end}.parquet
            prefix = f"{self._sim_id}/"
            deleted_count = 0
            preserved_keys = frozenset(
                f"{self._sim_id}/{filename}"
                for filename in _PRESERVED_CLEANUP_ROOT_FILES
            )

            paginator = s3.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.s3_config.bucket, Prefix=prefix):
                objects = page.get("Contents", [])
                if not objects:
                    continue

                # Delete in batches of 1000 (S3 limit)
                delete_keys = [
                    {"Key": obj["Key"]}
                    for obj in objects
                    if obj["Key"] not in preserved_keys
                ]
                if not delete_keys:
                    continue
                s3.delete_objects(
                    Bucket=self.s3_config.bucket,
                    Delete={"Objects": delete_keys},
                )
                deleted_count += len(delete_keys)

            if deleted_count > 0:
                logging.info(
                    f"Cleaned up {deleted_count} files from previous run "
                    f"(sim_id={self._sim_id})"
                )
            else:
                logging.debug(
                    f"No previous files to clean up " f"(sim_id={self._sim_id})"
                )

            # Drop Iceberg tables if configured
            if self.config.iceberg:
                self._cleanup_iceberg_tables()

            return deleted_count

        except Exception as e:
            logging.error(f"Failed to cleanup previous run: {e}")
            return -1

    def _cleanup_iceberg_tables(self) -> None:  # noqa: C901
        """Drop Iceberg tables for this simulation."""
        try:
            from pyiceberg.catalog import load_catalog
            from pyiceberg.exceptions import NoSuchTableError

            iceberg_config = self.config.iceberg
            if iceberg_config is None:
                return
            # Iceberg warehouse must be s3:// format, not HTTP URL
            warehouse = f"s3://{self.s3_config.bucket}"

            catalog_props = iceberg_config.to_catalog_properties(warehouse)
            # Add S3 credentials for accessing metadata
            access_key, secret_key = self.s3_config.get_credentials()
            if access_key and secret_key:
                # s3.* props are for S3 file I/O; client.* props are for the
                # catalog API client (e.g. Glue boto3 client in PyIceberg).
                catalog_props["s3.access-key-id"] = access_key
                catalog_props["s3.secret-access-key"] = secret_key
                catalog_props["client.access-key-id"] = access_key
                catalog_props["client.secret-access-key"] = secret_key
            if self.s3_config.endpoint_url:
                catalog_props["s3.endpoint"] = self.s3_config.endpoint_url
                catalog_props["s3.path-style-access"] = "true"
            if self.s3_config.region:
                catalog_props["s3.region"] = self.s3_config.region
                catalog_props["client.region"] = self.s3_config.region
                if "region_name" not in catalog_props:
                    catalog_props["region_name"] = self.s3_config.region

            catalog = load_catalog(
                iceberg_config.catalog_name,
                **catalog_props,
            )

            # Drop time-series tables
            for table_name in self._tables:
                full_table_name = f"{iceberg_config.database}.{table_name}"
                try:
                    catalog.drop_table(full_table_name)
                    logging.info(f"Dropped Iceberg table {full_table_name}")
                except NoSuchTableError:
                    pass  # Table doesn't exist, nothing to drop

            # Drop setup tables
            setup_tables = [
                "ues",
                "scatterers",
                "rus",
                "panels",
                "patterns",
                "time_info",
            ]
            for table_name in setup_tables:
                full_table_name = f"{iceberg_config.database}.{table_name}"
                try:
                    catalog.drop_table(full_table_name)
                    logging.info(f"Dropped Iceberg table {full_table_name}")
                except NoSuchTableError:
                    pass

        except ImportError:
            logging.debug("PyIceberg not available, skipping Iceberg cleanup")
        except Exception as e:
            logging.warning(f"Failed to cleanup Iceberg tables: {e}")

    def on_timestep_complete(  # pylint: disable=unused-argument
        self,
        batch_idx: int,
        time_idx_in_batch: int,
        timesteps_per_batch: int,
        db_completed_timesteps: Optional[Set[int]] = None,
        wait_for_db: Optional[Callable[[], object]] = None,
    ) -> None:
        """
        Check and trigger export after each timestep when timesteps_per_file is reached.

        Exports are aligned to batch boundaries - each batch has its own set of files.
        Only exports data for timesteps confirmed written to DB.

        Args:
            batch_idx: Current batch index
            time_idx_in_batch: Time index within the current batch (0-based)
            timesteps_per_batch: Total timesteps in this batch
            db_completed_timesteps: Set of global timestep indices confirmed written to DB
            wait_for_db: Called at batch transitions to ensure all previous-batch
                DB writes are complete before flushing
        """
        if db_completed_timesteps is None:
            db_completed_timesteps = set()

        # Flush remaining from previous batch when batch changes
        if batch_idx != self.current_batch:
            if self.current_batch >= 0:
                # Wait for DB at batch transition
                if wait_for_db:
                    wait_for_db()
                # Flush remaining from previous batch
                if self.last_exported_time_in_batch < timesteps_per_batch:
                    t_start = self.last_exported_time_in_batch
                    t_end = timesteps_per_batch
                    self._submit_timestep_export(
                        self.current_batch, t_start, t_end, timesteps_per_batch
                    )
            self.last_exported_time_in_batch = 0
            self.current_batch = batch_idx

        timesteps_per_file = self.config.timesteps_per_file
        batch_start_global = batch_idx * timesteps_per_batch

        # Find how many contiguous timesteps from last_exported are complete
        safe_timesteps = self.last_exported_time_in_batch
        for local_idx in range(self.last_exported_time_in_batch, timesteps_per_batch):
            global_idx = batch_start_global + local_idx
            if global_idx in db_completed_timesteps:
                safe_timesteps = local_idx + 1
            else:
                break  # Stop at first incomplete

        # Check if we've accumulated enough safe timesteps for a file
        if safe_timesteps - self.last_exported_time_in_batch >= timesteps_per_file:
            t_start = self.last_exported_time_in_batch
            t_end = self.last_exported_time_in_batch + timesteps_per_file

            self._submit_timestep_export(batch_idx, t_start, t_end, timesteps_per_batch)
            self.last_exported_time_in_batch = t_end

        # Check for completed tasks (non-blocking)
        self._check_completed()

    def flush_remaining(
        self,
        batch_idx: int,
        time_idx_in_batch: int,
        timesteps_per_batch: int,
        db_completed_timesteps: Set[int],
    ) -> None:
        """
        Export any remaining timesteps not yet exported.

        Should be called at simulation end after db_worker.join_all() has
        completed, so all DB writes are guaranteed done. Flushes everything
        up to time_idx_in_batch, with a safety check against
        db_completed_timesteps.

        Args:
            batch_idx: Current batch index
            time_idx_in_batch: Final time index within the batch (0-based)
            timesteps_per_batch: Total timesteps in this batch
            db_completed_timesteps: Set of global timestep indices confirmed
                written to DB (from db_worker.get_db_completed_timesteps()).
        """
        # If called for a different batch than we've been tracking, reset
        if batch_idx != self.current_batch:
            self.last_exported_time_in_batch = 0
            self.current_batch = batch_idx

        t_end = time_idx_in_batch + 1  # inclusive -> exclusive

        # Safety check: verify contiguous completion from last_exported
        batch_start_global = batch_idx * timesteps_per_batch
        for local_idx in range(self.last_exported_time_in_batch, t_end):
            global_idx = batch_start_global + local_idx
            if global_idx not in db_completed_timesteps:
                logging.warning(
                    f"flush_remaining: timestep {global_idx} not in "
                    f"db_completed_timesteps, flushing up to t{local_idx}"
                )
                t_end = local_idx
                break

        # Flush remaining tables (including batch-indexed tables at batch end)
        if self.last_exported_time_in_batch < t_end:
            self._submit_timestep_export(
                batch_idx, self.last_exported_time_in_batch, t_end, timesteps_per_batch
            )

    def _submit_timestep_export(
        self,
        batch_idx: int,
        t_start_in_batch: int,
        t_end_in_batch: int,
        timesteps_per_batch: int,
    ) -> None:
        """
        Submit export tasks for a time range within a batch.

        Args:
            batch_idx: Batch index
            t_start_in_batch: First time index within batch (inclusive)
            t_end_in_batch: Last time index within batch (exclusive)
            timesteps_per_batch: Total timesteps per batch (for global index calculation)
        """
        s3_prefix = self.s3_config.get_s3_url_prefix()
        global_t_start = batch_idx * timesteps_per_batch + t_start_in_batch
        global_t_end = batch_idx * timesteps_per_batch + t_end_in_batch

        for table in self._tables:
            time_start = global_t_start
            time_end = global_t_end
            file_suffix = f"t{t_start_in_batch}_{t_end_in_batch}"

            s3_path = (
                f"{self._sim_id}/{table}/data/batch_{batch_idx}/"
                f"{self.node_id}_{file_suffix}.parquet"
            )
            s3_url = f"{s3_prefix}/{s3_path}"

            task = ExportTask(
                table=table,
                batch_id=batch_idx,
                time_start=time_start,
                time_end=time_end,
                s3_url=s3_url,
                s3_path=s3_path,
                db_settings=self.db_settings,
                s3_config=self.s3_config,
                sim_id=self._sim_id,
                worker_id=self.node_id,
                compression=self.config.compression,
                verify=self.config.verify_exports,
                iceberg_config=self.config.iceberg,
            )

            future = self.executor.submit(_execute_export_task, task)
            self.pending_futures.append(future)
            logging.debug(
                f"Submitted export: batch={batch_idx} {table} " f"{file_suffix}"
            )

    def _check_completed(self) -> None:
        """
        Check for completed export tasks and collect results.

        This is non-blocking and called periodically to prevent
        unbounded growth of pending futures.
        """
        # Block if we have too many pending tasks (backpressure)
        if len(self.pending_futures) > self.config.max_workers * 2:
            logging.debug(
                f"Backpressure: {len(self.pending_futures)} pending tasks, "
                f"waiting for completions (threshold: {self.config.max_workers * 2})"
            )
        while len(self.pending_futures) > self.config.max_workers * 2:
            done, _ = wait(self.pending_futures, return_when=FIRST_COMPLETED)
            for future in done:
                self._collect_and_register(future)
                self.pending_futures.remove(future)

        # Check remaining futures non-blocking
        completed = [f for f in self.pending_futures if f.done()]
        for future in completed:
            self._collect_and_register(future)
            self.pending_futures.remove(future)

    def _collect_result(self, future: Future[ExportResult]) -> Optional[ExportResult]:
        """Collect result from a completed future.

        Returns:
            ExportResult if successful, None if exception occurred
        """
        try:
            result = future.result()
            self.export_results.append(result)
            if not result.success:
                logging.error(
                    f"Export failed: {result.s3_path} - {result.error_message}"
                )
            return result
        except Exception as e:
            logging.error(f"Export task raised exception: {e}")
            # Create a failed result
            self.export_results.append(
                ExportResult(
                    table="unknown",
                    batch_id=-1,
                    time_start=0,
                    time_end=0,
                    s3_path="unknown",
                    rows_exported=0,
                    success=False,
                    error_message=str(e),
                )
            )
            return None

    def _collect_and_register(self, future: Future[ExportResult]) -> None:
        """Collect result and register with Iceberg if successful."""
        result = self._collect_result(future)
        if result and result.success and result.rows_exported > 0:
            if self.config.iceberg:
                if not self._add_file_to_iceberg(result.table, result.s3_path):
                    result.success = False
                    result.error_message = "Iceberg registration failed"

    def wait_next(self) -> Optional[ExportSummary]:
        """Wait for the next pending export to complete and return updated summary.

        Blocks until at least one future finishes, collects it, and returns
        the current ExportSummary.  Returns None when no futures remain.
        """
        if not self.pending_futures:
            return None
        done, _ = wait(self.pending_futures, return_when=FIRST_COMPLETED)
        for f in done:
            self._collect_and_register(f)
            self.pending_futures.remove(f)
        return self.get_summary()

    def join_all(self) -> int:
        """
        Wait for all pending exports to complete and register with Iceberg.

        Returns:
            0 if all exports succeeded, -1 if any failed
        """
        while self.wait_next() is not None:
            pass

        summary = self.get_summary()
        if summary.failed_count > 0:
            logging.error(f"{summary.failed_count} export(s) failed")
            return -1

        return 0

    def get_summary(self) -> ExportSummary:
        """
        Get summary of all export operations.

        Returns:
            ExportSummary with counts and statistics
        """
        success = [r for r in self.export_results if r.success]
        failed = [r for r in self.export_results if not r.success]

        return ExportSummary(
            total_files=len(self.export_results),
            success_count=len(success),
            failed_count=len(failed),
            total_rows=sum(r.rows_exported for r in success),
            total_time_ms=sum(r.elapsed_ms for r in self.export_results),
            failed_files=[r.s3_path for r in failed],
        )

    def export_tables(
        self,
        tables: Optional[List[str]] = None,
        time_indices: Optional[List[int]] = None,
    ) -> int:
        """Export data from ClickHouse tables to Parquet files on S3.

        On-demand export that does not depend on incremental tracking state.
        Queries ClickHouse to discover available data ranges, chunks them into
        files, and submits export tasks to the process pool.

        Args:
            tables: Table names to export. Falls back to self._tables if None.
            time_indices: Specific time_idx values to export. If None, exports
                all data present in each table.

        Returns:
            Total number of export tasks submitted.
        """
        export_tables = tables if tables else self._tables
        if not export_tables:
            logging.warning("export_tables: no tables specified, nothing to export")
            return 0

        s3_prefix = self.s3_config.get_s3_url_prefix()
        total_submitted = 0

        client = Client(
            host=self.db_settings.address,
            port=self.db_settings.port,
            database=self.db_settings.name,
        )

        for table in export_tables:
            if time_indices is not None:
                t_start = min(time_indices)
                t_end = max(time_indices) + 1
            else:
                result = client.execute(
                    f"SELECT min(time_idx), max(time_idx) FROM {table}"
                )
                if not result or result[0][0] is None:
                    logging.debug(f"export_tables: table {table} is empty, skipping")
                    continue
                t_start = result[0][0]
                t_end = result[0][1] + 1

            chunk_size = self.config.timesteps_per_file
            pos = t_start
            while pos < t_end:
                chunk_end = min(pos + chunk_size, t_end)
                s3_path = (
                    f"{self._sim_id}/{table}/data/"
                    f"{self.node_id}_t{pos}_t{chunk_end}.parquet"
                )
                s3_url = f"{s3_prefix}/{s3_path}"

                task = ExportTask(
                    table=table,
                    batch_id=0,  # not used for time_idx tables
                    time_start=pos,
                    time_end=chunk_end,
                    s3_url=s3_url,
                    s3_path=s3_path,
                    db_settings=self.db_settings,
                    s3_config=self.s3_config,
                    sim_id=self._sim_id,
                    worker_id=self.node_id,
                    compression=self.config.compression,
                    verify=self.config.verify_exports,
                    iceberg_config=self.config.iceberg,
                )

                future = self.executor.submit(_execute_export_task, task)
                self.pending_futures.append(future)
                total_submitted += 1

                logging.debug(
                    f"Submitted on-demand export: {table} " f"t{pos}-{chunk_end}"
                )
                pos = chunk_end

        logging.info(
            f"export_tables: submitted {total_submitted} tasks "
            f"for {len(export_tables)} tables"
        )
        return total_submitted

    def delete_exported_files(
        self,
        tables: Optional[List[str]] = None,
    ) -> int:
        """Delete exported Parquet files from S3 for specific tables.

        More targeted than cleanup_previous_run() which wipes everything
        for the sim_id.

        Args:
            tables: Table names whose exported files should be deleted.
                If None, deletes files for all tables (same as
                cleanup_previous_run but without Iceberg cleanup).

        Returns:
            Number of files deleted, or -1 on error.
        """
        try:
            import boto3

            access_key, secret_key = self.s3_config.get_credentials()

            s3_client_kwargs: Dict[str, str] = {}
            if self.s3_config.endpoint_url:
                s3_client_kwargs["endpoint_url"] = self.s3_config.endpoint_url
            if access_key and secret_key:
                s3_client_kwargs["aws_access_key_id"] = access_key
                s3_client_kwargs["aws_secret_access_key"] = secret_key

            s3 = boto3.client(
                "s3",
                region_name=self.s3_config.region,
                config=self.s3_config.boto3_client_config(),
                **s3_client_kwargs,
            )

            target_tables = tables if tables else self._tables
            deleted_count = 0

            for table in target_tables:
                prefix = f"{self._sim_id}/{table}/"
                paginator = s3.get_paginator("list_objects_v2")
                for page in paginator.paginate(
                    Bucket=self.s3_config.bucket, Prefix=prefix
                ):
                    objects = page.get("Contents", [])
                    if not objects:
                        continue
                    delete_keys = [{"Key": obj["Key"]} for obj in objects]
                    s3.delete_objects(
                        Bucket=self.s3_config.bucket,
                        Delete={"Objects": delete_keys},
                    )
                    deleted_count += len(delete_keys)

            if deleted_count > 0:
                logging.info(
                    f"Deleted {deleted_count} exported files "
                    f"for tables {target_tables} (sim_id={self._sim_id})"
                )
            else:
                logging.debug(
                    f"No exported files to delete "
                    f"for tables {target_tables} (sim_id={self._sim_id})"
                )

            return deleted_count

        except Exception as e:
            logging.error(f"Failed to delete exported files: {e}")
            return -1

    def shutdown(self) -> None:
        """Drain pending work and shutdown the process pool executor.

        Safe to call multiple times; subsequent calls are no-ops.
        """
        if self._shutdown:
            return

        # Drain any pending futures so results are not lost.
        if self.pending_futures:
            logging.info("shutdown: draining pending futures before exit")
            self.join_all()

        self.executor.shutdown(wait=True)
        self._shutdown = True
        logging.info(
            f"ParquetExportWorker shutdown. Summary: {self.get_summary().to_dict()}"
        )

    def __del__(self) -> None:
        """Safety guard: ensure executor is shut down if shutdown() was not called."""
        try:
            self.shutdown()
        except Exception:  # pylint: disable=broad-exception-caught
            pass
