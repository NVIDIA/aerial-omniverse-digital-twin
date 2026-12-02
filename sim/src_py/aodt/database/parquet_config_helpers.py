# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for converting YAML parquet export config to runtime config."""

import logging
import socket
from typing import Optional

from aodt.database.parquet_config import (
    IcebergCatalogType,
    IcebergConfig,
    ParquetExportConfig,
    S3Config,
    S3Provider,
)
from aodt.fetcher.sim_config_parser import SimConfigParquetExport
from aodt.utils.return_wrapper import Failure, Result, Success


def resolve_localhost_endpoint(url: str) -> str:
    """Replace localhost/127.0.0.1 with the host's IP address.

    ClickHouse runs in a Docker container with bridge networking, so
    'localhost' inside ClickHouse refers to itself, not the host.
    Resolving to the host's IP ensures ClickHouse can reach local S3.

    NOTE: This auto-resolution is a single-node convenience. In multi-node
    deployments each s3_configs entry should carry the real hostname/IP of
    the node's S3-compatible service (e.g. http://node1-s3:9002) so the Iceberg catalog
    stores an externally reachable address.
    """
    if "localhost" not in url and "127.0.0.1" not in url:
        return url

    logging.warning(
        f"S3 endpoint_url '{url}' contains localhost. This will be auto-resolved "
        f"to the host IP for single-node use, but will NOT work in multi-node "
        f"deployments — Iceberg catalog and other nodes won't be able to reach "
        f"this S3-compatible endpoint. Use an externally reachable hostname instead."
    )

    try:
        # Connect a UDP socket to a public address to determine the
        # host's outbound IP. No data is sent; this just lets the OS
        # pick the correct source interface.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            host_ip = s.getsockname()[0]
    except OSError:
        logging.warning(
            f"Could not determine host IP address. "
            f"Keeping endpoint_url as-is: {url}"
        )
        return url

    if host_ip.startswith("127."):
        logging.warning(
            f"Resolved host IP is still loopback ({host_ip}). "
            f"Keeping endpoint_url as-is: {url}"
        )
        return url

    resolved = url.replace("localhost", host_ip).replace("127.0.0.1", host_ip)
    logging.info(
        f"S3 endpoint_url resolved: {url} -> {resolved} "
        f"(for cross-container reachability)"
    )
    return resolved


def sim_config_parquet_to_parquet_export_config(
    sim_parquet: Optional[SimConfigParquetExport],
) -> Result[Optional[ParquetExportConfig]]:
    """Convert SimConfigParquetExport to ParquetExportConfig for the export worker.

    sim_id and tables are not set here; they come from the db context and are
    passed into ParquetExportWorker at construction (db_settings.name and
    opt_in_db_tables).

    Returns Success(None) if disabled/empty.
    Returns Success(config) on success, Failure on error.
    """
    if sim_parquet is None or not sim_parquet.s3_configs:
        return Success(None)

    try:
        # Build iceberg config (shared across nodes)
        iceberg_config: Optional[IcebergConfig] = None
        if sim_parquet.iceberg:
            try:
                ct = IcebergCatalogType.from_string(
                    sim_parquet.iceberg.catalog_type or "sql"
                )
            except ValueError:
                ct = IcebergCatalogType.SQL
            iceberg_config = IcebergConfig(
                catalog_name=sim_parquet.iceberg.catalog_name or "default",
                catalog_uri=sim_parquet.iceberg.catalog_uri
                or "sqlite:///iceberg_catalog.db",
                catalog_type=ct,
                database=sim_parquet.iceberg.database or "",
                aws_region=sim_parquet.iceberg.aws_region or "",
                nessie_ref=sim_parquet.iceberg.nessie_ref or "main",
            )

        # TODO(multi-node): Currently single-node only — uses s3_configs[0].
        # For multi-node, iterate s3_configs and match each entry's nodes list
        # to the current node. Each entry must carry the real endpoint_url
        # (not localhost) so the Iceberg catalog stores a reachable address.
        c = sim_parquet.s3_configs[0]
        try:
            p = (
                S3Provider(c.provider.lower())
                if c.provider
                else S3Provider.S3COMPATIBLE
            )
        except ValueError:
            logging.error(
                f"Unsupported S3 provider '{c.provider}'. "
                f"Supported providers: {[e.value for e in S3Provider]}"
            )
            return Failure(-1)
        endpoint_url = c.endpoint_url
        if endpoint_url:
            endpoint_url = resolve_localhost_endpoint(endpoint_url)
        s3_config = S3Config(
            endpoint_url=endpoint_url,
            bucket=c.bucket or "default",
            nodes=list(c.nodes),
            access_key=c.access_key,
            secret_key=c.secret_key,
            provider=p,
            region=c.region or "us-east-1",
            use_ssl=c.use_ssl,
        )
        node_id = c.nodes[0] if c.nodes else "node0"

        config = ParquetExportConfig(
            node_id=node_id,
            s3_config=s3_config,
            max_workers=sim_parquet.max_workers,
            compression=sim_parquet.compression or "zstd",
            timesteps_per_file=sim_parquet.timesteps_per_file,
            verify_exports=sim_parquet.verify_exports,
            iceberg=iceberg_config,
        )
        return Success(config)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to build parquet export config: {e}")
        return Failure(-1)
