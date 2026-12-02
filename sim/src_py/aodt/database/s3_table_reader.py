# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Query from S3 table to C++ objects for EM Solver.

The basic workflow is:
1. Resolve Iceberg table locations to S3 HTTP URLs for ClickHouse icebergS3().
    PyIceberg's table.location() returns s3:// paths, but ClickHouse's icebergS3()
    needs an HTTP URL to reach local S3 (or virtual-hosted for AWS). This module
    handles the conversion and provides helpers to populate DBSettings for S3 mode.
2. Load the data into a ClickHouse Memory table.
3. Query the memory table to get the data into C++ objects for EM Solver.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, TypeVar, List, cast, TypeAlias
from uuid import uuid4
from pyiceberg.catalog import load_catalog
from clickhouse_driver import Client as ch_Client
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.database import (  # type: ignore[attr-defined]
    DBSettings,
    read_ues,
    read_rus,
)
from aodt.database.parquet_export_worker import (
    ParquetExportWorker,
)
from aodt.database.parquet_config import (
    S3Config,
    IcebergConfig,
    ParquetExportConfig,
)

FilterScalar: TypeAlias = int | str | bool
FilterMap: TypeAlias = Dict[str, List[FilterScalar]]


def _is_valid_column_identifier(column: str) -> bool:
    """Return True when a filter column is a simple SQL identifier."""
    return column.isidentifier()


def s3_location_to_http_url(s3_location: str, s3_config: S3Config) -> Result[str]:
    """
    Convert an s3:// location to an HTTP URL for ClickHouse icebergS3().

    For S3-compatible endpoints: s3://bucket/path -> http://endpoint/bucket/path/
    For AWS:   s3://bucket/path -> https://bucket.s3.region.amazonaws.com/path/

    Args:
        s3_location: S3 location from Iceberg metadata (e.g., "s3://bucket/path")
        s3_config: S3 configuration with endpoint info

    Returns:
        Success(HTTP URL string) on success, Failure(-1) on failure.
    """
    try:
        path = s3_location
        if path.startswith("s3://"):
            path = path[5:]

        if not path.endswith("/"):
            path += "/"

        if s3_config.endpoint_url:
            endpoint = s3_config.endpoint_url.rstrip("/")
            res_url = f"{endpoint}/{path}"
        else:
            parts = path.split("/", 1)
            bucket = parts[0]
            key = parts[1] if len(parts) > 1 else ""
            res_url = f"https://{bucket}.s3.{s3_config.region}.amazonaws.com/{key}"
    except Exception as e:  # pylint: disable=broad-except
        logging.error(f"Failed to convert s3 location to http url: {e}")
        return Failure(-1)

    return Success(res_url)


def s3_file_path_to_http_url(s3_path: str, s3_config: S3Config) -> Result[str]:
    """
    Convert an s3:// file path to an HTTP URL for ClickHouse s3() function.

    Unlike s3_location_to_http_url (which adds trailing slash for directories),
    this preserves the exact path for individual Parquet files.

    For S3-compatible endpoints: s3://bucket/key -> http://endpoint/bucket/key
    For AWS:   s3://bucket/key -> https://bucket.s3.region.amazonaws.com/key
    """
    try:
        path = s3_path
        if path.startswith("s3://"):
            path = path[5:]

        if s3_config.endpoint_url:
            endpoint = s3_config.endpoint_url.rstrip("/")
            return Success(f"{endpoint}/{path}")

        parts = path.split("/", 1)
        bucket = parts[0]
        key = parts[1] if len(parts) > 1 else ""
        return Success(f"https://{bucket}.s3.{s3_config.region}.amazonaws.com/{key}")
    except Exception as e:  # pylint: disable=broad-except
        logging.error(f"Failed to convert s3 file path to http url: {e}")
        return Failure(-1)


def _format_filter_value(value: FilterScalar) -> Result[str]:
    """Format a typed scalar value for a generated ClickHouse filter clause."""
    if isinstance(value, bool):
        return Success("true" if value else "false")
    if isinstance(value, int):
        return Success(str(value))
    if isinstance(value, str):
        escaped_value = value.replace("'", "''")
        return Success(f"'{escaped_value}'")

    logging.error(f"Unsupported S3 table filter value type: {type(value)}")
    return Failure(-1)


def _build_filter_where_clause(filters: FilterMap) -> Result[str]:
    """Build a safe WHERE clause from typed equality-list filters."""
    if not filters:
        return Success("")

    clauses: List[str] = []
    for column, values in sorted(filters.items()):
        if not _is_valid_column_identifier(column):
            logging.error(f"Invalid S3 table filter column: {column}")
            return Failure(-1)

        if not values:
            return Success(" WHERE 0")

        formatted_values = []
        for value in values:
            match _format_filter_value(value):
                case Success(value=formatted):
                    formatted_values.append(formatted)
                case Failure(code=c):
                    return Failure(c)

        clauses.append(f"{column} IN ({', '.join(formatted_values)})")

    return Success(f" WHERE {' AND '.join(clauses)}")


def load_s3_table_to_clickhouse(
    s3_config: S3Config,
    catalog_properties: Dict[str, str],
    catalog_name: str,
    iceberg_table_name: str,
    local_dbs: DBSettings,
    table: str,
    filters: FilterMap | None = None,
) -> Result[DBSettings]:
    """
    Load an Iceberg table from S3 into a temporary ClickHouse Memory table.

    Resolves data file paths via PyIceberg, creates a temp database with a
    Memory-engine copy of the local table schema, and loads data via
    INSERT INTO ... (columns) SELECT columns FROM s3(). The columns are
    named explicitly so that a file written by an earlier build, which may
    carry columns the current schema no longer has, still loads; the extra
    columns are ignored.

    The ClickHouse server handles type conversion (e.g. Int32 -> UInt32,
    named tuples -> unnamed tuples) implicitly during INSERT.

    Args:
        s3_config: S3 connection config (for credentials and URL conversion).
        catalog_properties: Pre-built PyIceberg catalog properties dict,
            from ParquetExportWorker.build_catalog_properties().
        catalog_name: Logical catalog name for load_catalog().
        iceberg_table_name: Fully qualified Iceberg table name (e.g., "sim_id.ues").
        local_dbs: DBSettings pointing to a local database with the correct schema.
        table: Short table name (e.g., "ues").

    Returns:
        Success(DBSettings) pointing to the temp database, or Failure(-1).
        Caller must call drop_temp_database() when done.
    """
    temp_db = f"_s3_import_{uuid4().hex[:8]}"

    try:
        # 1. Resolve file paths from Iceberg metadata
        access_key, secret_key = s3_config.get_credentials()

        catalog = load_catalog(catalog_name, **catalog_properties)
        iceberg_table = catalog.load_table(iceberg_table_name)
        file_paths = [task.file.file_path for task in iceberg_table.scan().plan_files()]

        if not file_paths:
            logging.error(
                f"No data files found for Iceberg table '{iceberg_table_name}'"
            )
            return Failure(-1)

        # 2. Convert s3:// paths to HTTP URLs
        http_urls = []
        for fp in file_paths:
            match s3_file_path_to_http_url(fp, s3_config):
                case Success(value=url):
                    http_urls.append(url)
                case Failure(_):
                    return Failure(-1)

        match _build_filter_where_clause(filters or {}):
            case Success(value=where_clause):
                pass
            case Failure(code=c):
                return Failure(c)

        # 3. Create temp database and Memory table with local schema
        with ch_Client(host=local_dbs.address, port=local_dbs.port) as client:
            client.execute(f"CREATE DATABASE IF NOT EXISTS {temp_db}")
            client.execute(
                f"CREATE TABLE {temp_db}.{table} "
                f"AS {local_dbs.name}.{table} "
                f"ENGINE = Memory"
            )
            column_names = [
                str(row[0])
                for row in client.execute(f"DESCRIBE TABLE {temp_db}.{table}")
            ]
            if not column_names:
                logging.error(f"Table {local_dbs.name}.{table} has no columns")
                return Failure(-1)
            column_list = ", ".join(f"`{name}`" for name in column_names)

            # 4. Load data from each S3 file
            for url in http_urls:
                client.execute(
                    f"INSERT INTO {temp_db}.{table} ({column_list}) "
                    f"SELECT {column_list} FROM s3("
                    f"'{url}', '{access_key}', '{secret_key}', 'Parquet')"
                    f"{where_clause}"
                )

        temp_dbs = DBSettings(local_dbs.address, temp_db, local_dbs.port)
        logging.info(
            f"Loaded {len(file_paths)} file(s) from Iceberg table "
            f"'{iceberg_table_name}' into {temp_db}.{table}"
        )
        return Success(temp_dbs)

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to load S3 table into ClickHouse: {e}")
        # Best-effort cleanup on failure
        try:
            drop_temp_database(DBSettings(local_dbs.address, temp_db, local_dbs.port))
        except Exception as e_inner:  # pylint: disable=broad-exception-caught
            logging.error(f"Failed to drop temp database {temp_db}: {e_inner}")
        return Failure(-1)


def drop_temp_database(dbs: DBSettings) -> None:
    """Drop a temporary database created by load_s3_table_to_clickhouse."""
    try:
        with ch_Client(host=dbs.address, port=dbs.port) as client:
            client.execute(f"DROP DATABASE IF EXISTS {dbs.name}")
        logging.info(f"Dropped temp database {dbs.name}")
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning(f"Failed to drop temp database {dbs.name}: {e}")


T = TypeVar("T")


@dataclass
class ReadS3TableParams:
    """Context for reading an Iceberg table from S3."""

    s3_config: S3Config
    iceberg_config: IcebergConfig
    db_settings: DBSettings
    table: str
    scale: float  # 1.0 / meters_per_unit
    filters: FilterMap = field(default_factory=dict)


def read_s3_table(
    params: ReadS3TableParams,
) -> Result[T]:
    """Read a supported Iceberg setup table from S3 into binding objects."""
    table_handlers = {
        "ues": lambda dbs: read_ues(dbs, scale=params.scale),
        "rus": read_rus,
    }
    if params.table not in table_handlers:
        logging.error(
            f"Table '{params.table}' not supported for reading from S3: "
            f"supported tables: {list(table_handlers.keys())}"
        )
        return Failure(-1)

    read_func = table_handlers[params.table]
    # Reuse ParquetExportWorker's Iceberg/S3 helper methods to load an existing
    # table for reading. This path does not export new Parquet files.
    export_worker = ParquetExportWorker(
        config=ParquetExportConfig(
            node_id="node0",
            s3_config=params.s3_config,
            iceberg=params.iceberg_config,
            max_workers=1,
        ),
        db_settings=params.db_settings,
        tables=[params.table],
    )
    catalog_props = export_worker.build_catalog_properties(params.iceberg_config)

    try:
        match load_s3_table_to_clickhouse(
            s3_config=params.s3_config,
            catalog_properties=catalog_props,
            catalog_name=params.iceberg_config.catalog_name,
            iceberg_table_name=f"{params.iceberg_config.database}.{params.table}",
            local_dbs=params.db_settings,
            table=params.table,
            filters=params.filters,
        ):
            case Success(value=temp_dbs):
                try:
                    res = cast(T, read_func(temp_dbs))
                    return Success(res)
                except Exception as e_inner:  # pylint: disable=broad-exception-caught
                    logging.error(
                        f"Failed to read S3 table: {e_inner} "
                        f"after loading into ClickHouse temp database {temp_dbs.name}"
                    )
                    return Failure(-1)
                finally:
                    drop_temp_database(temp_dbs)
            case Failure(code):
                return Failure(code)
    except Exception as e:  # pylint: disable=broad-except
        logging.error(f"Failed to read S3 table: {e}")
        return Failure(-1)
    finally:
        export_worker.shutdown()
