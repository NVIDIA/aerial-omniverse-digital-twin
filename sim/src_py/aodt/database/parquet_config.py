# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration classes for Parquet export to S3."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import os
import re

import boto3
from botocore.client import BaseClient, Config


class S3Provider(Enum):
    """Supported S3-compatible storage providers."""

    AWS = "aws"
    S3COMPATIBLE = "s3compatible"


class IcebergCatalogType(Enum):
    """Supported Iceberg catalog types."""

    SQL = "sql"  # SQLite local file (single-node only)
    REST = "rest"  # Nessie, Polaris REST server (multi-node safe)
    GLUE = "glue"  # AWS Glue Data Catalog
    HIVE = "hive"  # Hive Metastore

    @classmethod
    def from_string(cls, value: str) -> "IcebergCatalogType":
        """Parse catalog type from string (case-insensitive)."""
        try:
            return cls(value.lower())
        except ValueError as e:
            valid = [t.value for t in cls]
            raise ValueError(
                f"Invalid catalog_type '{value}'. Must be one of: {valid}"
            ) from e


@dataclass
class IcebergConfig:
    """
    Configuration for Iceberg catalog integration.

    The catalog tracks which Parquet files belong to which tables. For single-node
    development, use SQLite (default). For multi-node deployments, use a shared
    REST catalog (e.g., Nessie, Polaris) so all nodes see the same table state.

    Catalog types:
        - sql: SQLite local file (single-node only)
              catalog_uri: "sqlite:////tmp/iceberg_catalog.db"

        - rest: REST catalog server (Nessie, Polaris - multi-node safe)
              catalog_uri: "http://nessie:19120/iceberg/" (Nessie)
              catalog_uri: "http://polaris:8181/api/catalog" (Polaris)

        - glue: AWS Glue Data Catalog (AWS only, uses IAM credentials)
              aws_region: "us-west-2"

        - hive: Hive Metastore
              catalog_uri: "thrift://hive-metastore:9083"

    Attributes:
        catalog_name: Logical name for this catalog instance
        catalog_uri: Connection URI (format depends on catalog_type)
        catalog_type: Type of catalog backend (sql, rest, glue, hive)
        database: Database/namespace name for tables
        aws_region: AWS region (required for glue catalog)
        nessie_ref: Branch or tag name for Nessie REST catalog (default: main)

    Note:
        - Warehouse path is derived from S3 config automatically
        - For multi-node: Use REST catalog (Nessie/Polaris) so all nodes
          share the same table metadata
    """

    catalog_name: str = "default"
    catalog_uri: str = "sqlite:///iceberg_catalog.db"  # Relative to cwd
    catalog_type: IcebergCatalogType = IcebergCatalogType.SQL  # SQL, REST, GLUE, HIVE
    database: str = "default"
    aws_region: str = ""  # Required for glue catalog
    nessie_ref: str = "main"  # Branch or tag name for Nessie

    def to_catalog_properties(self, warehouse: str) -> Dict[str, str]:
        """
        Convert to PyIceberg catalog properties dict.

        Args:
            warehouse: S3 path for data (derived from S3Config)
        """
        props = {
            "type": self.catalog_type.value,
        }

        if self.catalog_type == IcebergCatalogType.SQL:
            # SQLite local catalog
            props["warehouse"] = warehouse
            if self.catalog_uri:
                props["uri"] = self.catalog_uri

        elif self.catalog_type == IcebergCatalogType.REST:
            # REST catalog (Nessie, Polaris, etc.)
            # Do not set warehouse — the server returns its configured default
            # warehouse in /v1/config; overriding it with an S3 URI can cause
            # "warehouse not known" errors on strict catalog servers like Nessie.
            if self.catalog_uri:
                props["uri"] = self.catalog_uri
            # Nessie-specific: default branch
            if self.nessie_ref:
                props["ref"] = self.nessie_ref

        elif self.catalog_type == IcebergCatalogType.GLUE:
            # AWS Glue Data Catalog
            if self.aws_region:
                props["region_name"] = self.aws_region
            # Glue doesn't need uri - uses AWS credentials automatically

        elif self.catalog_type == IcebergCatalogType.HIVE:
            # Hive Metastore
            if self.catalog_uri:
                props["uri"] = self.catalog_uri

        return props


def resolve_credentials(
    access_key: Optional[str], secret_key: Optional[str]
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve S3 credentials: direct values, then AWS env vars, then none.

    Args:
        access_key: Configured access key, ``${VAR}`` placeholders already
            substituted by the caller.
        secret_key: Configured secret key, substituted the same way.

    Returns:
        Tuple of (access_key, secret_key), or (None, None) so boto3/ClickHouse
        fall back to an IAM role or their default chain.
    """
    if access_key and secret_key:
        return access_key, secret_key

    access_key = os.environ.get("AWS_ACCESS_KEY_ID")
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
    if access_key and secret_key:
        return access_key, secret_key

    return None, None


@dataclass
class S3Config:  # pylint: disable=too-many-instance-attributes
    """
    S3 configuration with associated compute nodes.

    Each S3 config can serve multiple compute nodes. Nodes are listed by ID,
    and each node uses this S3 endpoint for Parquet export. This allows:
    - Shared S3: All nodes in `nodes` list write to the same bucket
    - Per-cluster S3: Group nodes by their local/cluster storage
    - Per-node S3: One S3Config per node for local S3-compatible sidecars

    Attributes:
        endpoint_url: S3 endpoint URL (required for s3compatible, None for AWS)
        bucket: S3 bucket name
        nodes: List of node IDs that use this S3 config
        access_key: AWS access key (None to use IAM role or standard env vars)
        secret_key: AWS secret key (None to use IAM role or standard env vars)
        provider: S3Provider enum (aws or s3compatible)
        region: AWS region (default us-east-1)
        use_ssl: Whether to use SSL for S3 connection

    Credentials are resolved in this order:
        1. Direct values (access_key/secret_key fields, supports ${VAR} substitution)
        2. Standard AWS env vars: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
        3. IAM role (on AWS EC2/EKS, boto3 auto-discovers)

    Example YAML:
        s3_configs:
          - provider: s3compatible
            endpoint_url: "http://local-s3:9000"
            bucket: "sim-data"
            nodes: [node1, node2, node3]  # All use shared local S3
          - provider: s3compatible
            endpoint_url: "http://edge-s3:9000"
            bucket: "edge-data"
            nodes: [node4]  # Edge node with local storage
    """

    endpoint_url: Optional[str]
    bucket: str
    nodes: List[str] = field(default_factory=list)
    access_key: Optional[str] = None
    secret_key: Optional[str] = None
    provider: S3Provider = S3Provider.S3COMPATIBLE
    region: str = "us-east-1"
    use_ssl: bool = False

    def __post_init__(self) -> None:
        """Validate S3 config fields after init."""
        if self.provider == S3Provider.S3COMPATIBLE and not self.endpoint_url:
            raise ValueError("endpoint_url is required when provider is 's3compatible'")

    def get_credentials(self) -> Tuple[Optional[str], Optional[str]]:
        """
        Resolve credentials from configured source.

        Priority:
        1. Direct values (access_key/secret_key fields, with ${VAR} substitution)
        2. Standard AWS environment variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
        3. None (let boto3/ClickHouse use IAM role or other default methods)

        Returns:
            Tuple of (access_key, secret_key), or (None, None) for IAM/default
        """
        return resolve_credentials(
            self._substitute_env_vars(self.access_key),
            self._substitute_env_vars(self.secret_key),
        )

    @staticmethod
    def _substitute_env_vars(value: Optional[str]) -> Optional[str]:
        """Replace ${VAR} patterns with environment variable values."""
        if value is None:
            return None
        return re.sub(
            r"\$\{(\w+)\}",
            lambda m: os.environ.get(m.group(1), m.group(0)),
            value,
        )

    def get_boto3_client(self) -> BaseClient:
        """
        Create boto3 S3 client for this config.

        Returns:
            boto3.client for S3 operations
        """
        access_key, secret_key = self.get_credentials()

        kwargs = {"config": self.boto3_client_config()}
        if self.endpoint_url:
            kwargs["endpoint_url"] = self.endpoint_url
        if access_key:
            kwargs["aws_access_key_id"] = access_key
            kwargs["aws_secret_access_key"] = secret_key
        kwargs["region_name"] = self.region
        kwargs["use_ssl"] = self.use_ssl

        return boto3.client("s3", **kwargs)

    def boto3_client_config(self, **extra: object) -> Config:
        """Return botocore Config, forcing path-style addressing for S3-compatible endpoints."""
        kwargs: Dict[str, object] = {"signature_version": "s3v4", **extra}
        if self.provider == S3Provider.S3COMPATIBLE:
            kwargs["s3"] = {"addressing_style": "path"}
        return Config(**kwargs)

    def get_s3_url_prefix(self) -> str:
        """
        Get the S3 URL prefix for ClickHouse INSERT INTO FUNCTION s3().

        Returns:
            URL prefix like "http://localhost:9000/bucket" or "s3://bucket"
        """
        if self.provider == S3Provider.S3COMPATIBLE and self.endpoint_url:
            # S3-compatible endpoints use path-style URLs
            return f"{self.endpoint_url}/{self.bucket}"
        # AWS S3 uses s3:// protocol
        return f"s3://{self.bucket}"


@dataclass
class ParquetExportConfig:  # pylint: disable=too-many-instance-attributes
    """
    Per-node configuration for Parquet export.

    Attributes:
        node_id: Identity of the compute node this config belongs to
        s3_config: S3 configuration for this node
        max_workers: Maximum concurrent export processes per node
        compression: Parquet compression method (zstd, snappy, gzip, lz4)
        timesteps_per_file: Number of timesteps per Parquet file (triggers upload)
        verify_exports: Whether to verify row counts after export
        iceberg: Optional Iceberg catalog configuration for table registration
    """

    node_id: str
    s3_config: S3Config
    max_workers: int = 2
    compression: str = "zstd"
    timesteps_per_file: int = 100
    verify_exports: bool = True
    iceberg: Optional[IcebergConfig] = None
    clear_db_on_export_complete: bool = True
