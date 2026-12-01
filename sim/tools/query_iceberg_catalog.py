#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Query Iceberg tables via different catalog types.

Usage:
    # SQLite (local)
    python query_iceberg_catalog.py --catalog-type sql \
        --catalog-uri "sqlite:///iceberg_catalog.db" \
        --warehouse "s3://sim-data"

    # Nessie (REST)
    python query_iceberg_catalog.py --catalog-type rest \
        --catalog-uri "http://localhost:19120/api/v1" \
        --warehouse "s3://sim-data" \
        --s3-endpoint "http://localhost:9000" \
        --s3-access-key "aodtadmin" \
        --s3-secret-key "aodtadmin"

    # AWS Glue
    python query_iceberg_catalog.py --catalog-type glue \
        --aws-region "us-west-2" \
        --warehouse "s3://my-bucket"

    # List tables only
    python query_iceberg_catalog.py --catalog-type sql --list-only

    # Query specific table
    python query_iceberg_catalog.py --catalog-type sql --table "default.cirs" --limit 10
"""

import argparse
import sys
from typing import Optional


def parse_where_to_iceberg(where_clause: str) -> Optional[object]:
    """Parse simple SQL WHERE clause to PyIceberg expression for file-level filtering.
    
    Supports: =, !=, <, <=, >, >=, AND, OR
    Example: "ue_id = 3 AND t_start > 50"
    
    Returns PyIceberg expression or None if parsing fails.
    """
    if not where_clause:
        return None
    
    try:
        from pyiceberg.expressions import (
            EqualTo, NotEqualTo, GreaterThan, GreaterThanOrEqual,
            LessThan, LessThanOrEqual, And, Or
        )
    except ImportError:
        return None
    
    try:
        # Split by AND/OR (simplified - doesn't handle nested parens)
        parts = []
        operators = []
        
        # Simple tokenizer for AND/OR
        tokens = where_clause.replace(" AND ", " _AND_ ").replace(" OR ", " _OR_ ").split()
        current = []
        for token in tokens:
            if token == "_AND_":
                parts.append(" ".join(current))
                operators.append("AND")
                current = []
            elif token == "_OR_":
                parts.append(" ".join(current))
                operators.append("OR")
                current = []
            else:
                current.append(token)
        if current:
            parts.append(" ".join(current))
        
        def parse_condition(cond: str):
            """Parse single condition like 'ue_id = 3'"""
            cond = cond.strip()
            for op, expr_class in [
                (">=", GreaterThanOrEqual),
                ("<=", LessThanOrEqual),
                ("!=", NotEqualTo),
                ("<>", NotEqualTo),
                (">", GreaterThan),
                ("<", LessThan),
                ("=", EqualTo),
            ]:
                if op in cond:
                    col, val = cond.split(op, 1)
                    col = col.strip()
                    val = val.strip().strip("'\"")
                    # Try to convert to int/float
                    try:
                        val = int(val)
                    except ValueError:
                        try:
                            val = float(val)
                        except ValueError:
                            pass  # Keep as string
                    return expr_class(col, val)
            raise ValueError(f"Cannot parse condition: {cond}")
        
        # Parse all conditions
        expressions = [parse_condition(p) for p in parts]
        
        # Combine with AND/OR
        result = expressions[0]
        for i, op in enumerate(operators):
            if op == "AND":
                result = And(result, expressions[i + 1])
            else:
                result = Or(result, expressions[i + 1])
        
        return result
    except Exception as e:
        print(f"Warning: Could not parse WHERE for Iceberg filtering: {e}")
        print("  File-level filtering disabled, DuckDB will filter in-memory")
        return None


def check_s3_connection(args):
    """Check S3 connectivity before proceeding."""
    print("=" * 60)
    print("S3 CONNECTIVITY CHECK")
    print("=" * 60)

    # Parse bucket from warehouse (s3://bucket/path -> bucket)
    warehouse = args.warehouse
    if warehouse.startswith("s3://"):
        bucket = warehouse[5:].split("/")[0]
    else:
        bucket = warehouse.split("/")[0]

    print(f"  Endpoint: {args.s3_endpoint or 'AWS S3 (default)'}")
    print(f"  Bucket: {bucket}")

    try:
        import boto3
        from botocore.config import Config as BotoConfig
        from botocore.exceptions import ClientError, EndpointConnectionError
    except ImportError:
        print("  Status: SKIPPED - boto3 not installed")
        print("  Install with: pip install boto3")
        print()
        return True  # Continue anyway

    try:
        # Build S3 client
        client_kwargs = {
            "config": BotoConfig(signature_version="s3v4"),
        }
        if args.s3_endpoint:
            client_kwargs["endpoint_url"] = args.s3_endpoint
        if args.s3_access_key:
            client_kwargs["aws_access_key_id"] = args.s3_access_key
            client_kwargs["aws_secret_access_key"] = args.s3_secret_key
        if args.aws_region:
            client_kwargs["region_name"] = args.aws_region

        s3 = boto3.client("s3", **client_kwargs)

        # Test connection by checking if bucket exists
        s3.head_bucket(Bucket=bucket)
        print(f"  Status: OK - Bucket '{bucket}' is accessible")
        print()
        return True

    except EndpointConnectionError as e:
        print("  Status: FAILED - Cannot connect to S3 endpoint")
        print(f"  Error: {e}")
        print()
        print("  Troubleshooting:")
        print(f"    - Is the S3 server running at {args.s3_endpoint}?")
        print("    - Check network connectivity")
        return False

    except ClientError as e:
        error_code = e.response.get("Error", {}).get("Code", "")
        if error_code in ("404", "NoSuchBucket"):
            print(f"  Status: FAILED - Bucket '{bucket}' does not exist")
            print()
            print("  Troubleshooting:")
            print(f"    - Create the bucket: aws s3 mb s3://{bucket} --endpoint-url {args.s3_endpoint}")
        elif error_code in ("403", "AccessDenied"):
            print(f"  Status: FAILED - Access denied to bucket '{bucket}'")
            print()
            print("  Troubleshooting:")
            print("    - Check your S3 access key and secret key")
        else:
            print(f"  Status: FAILED - {e}")
        return False

    except Exception as e:
        print(f"  Status: FAILED - {e}")
        return False


def check_nessie_connection(args):
    """Check Nessie REST catalog connectivity."""
    if args.catalog_type.lower() != "rest":
        return True  # Skip for non-REST catalogs

    print("=" * 60)
    print("NESSIE CONNECTIVITY CHECK")
    print("=" * 60)
    print(f"  URI: {args.catalog_uri}")

    try:
        import urllib.request
        import urllib.error
        import json

        base_url = args.catalog_uri.rstrip("/")

        # Try Nessie native API first
        config_url = base_url + "/config"
        print(f"  Testing: {config_url}")

        try:
            req = urllib.request.Request(config_url)
            with urllib.request.urlopen(req, timeout=10) as response:
                data = json.loads(response.read().decode())
                print("  Status: OK - Nessie server is running")
                if "defaultBranch" in data:
                    print(f"  Default branch: {data['defaultBranch']}")

                # Check if this is Nessie and suggest the Iceberg endpoint
                if "/api/" in base_url:
                    iceberg_url = base_url.replace("/api/v1", "/iceberg").replace("/api/v2", "/iceberg")
                    print()
                    print("  NOTE: For PyIceberg, you may need to use the Iceberg REST endpoint:")
                    print(f"        --catalog-uri {iceberg_url}")
                print()
                return True

        except urllib.error.HTTPError as e:
            if e.code == 404:
                # Maybe it's already the iceberg endpoint, try iceberg config
                iceberg_config = base_url + "/v1/config"
                print(f"  Testing Iceberg REST: {iceberg_config}")
                req = urllib.request.Request(iceberg_config)
                with urllib.request.urlopen(req, timeout=10) as response:
                    print("  Status: OK - Iceberg REST endpoint is available")
                    print()
                    return True
            raise

    except urllib.error.HTTPError as e:
        print(f"  Status: FAILED - HTTP {e.code}: {e.reason}")
        print()
        print("  Troubleshooting:")
        print(f"    - Check if Nessie is running: curl {args.catalog_uri}/config")
        print("    - For Nessie 0.60+, try: --catalog-uri http://localhost:19120/iceberg/")
        return False

    except urllib.error.URLError as e:
        print("  Status: FAILED - Cannot connect to Nessie")
        print(f"  Error: {e.reason}")
        print()
        print("  Troubleshooting:")
        print(f"    - Is Nessie running at {args.catalog_uri}?")
        print("    - Start Nessie: docker run -p 19120:19120 projectnessie/nessie")
        return False

    except Exception as e:
        print(f"  Status: FAILED - {e}")
        return False


def get_catalog(args):
    """Load PyIceberg catalog client based on arguments."""
    from pyiceberg.catalog import load_catalog

    props = {
        "warehouse": args.warehouse,
    }

    catalog_type = args.catalog_type.lower()

    if catalog_type == "sql":
        props["type"] = "sql"
        props["uri"] = args.catalog_uri or "sqlite:///iceberg_catalog.db"

    elif catalog_type == "rest":
        props["type"] = "rest"
        props["uri"] = args.catalog_uri
        if args.nessie_ref:
            props["ref"] = args.nessie_ref

    elif catalog_type == "glue":
        props["type"] = "glue"
        if args.aws_region:
            props["region_name"] = args.aws_region

    elif catalog_type == "hive":
        props["type"] = "hive"
        props["uri"] = args.catalog_uri

    else:
        print(f"Error: Unknown catalog type '{catalog_type}'")
        print("Supported types: sql, rest, glue, hive")
        sys.exit(1)

    # Add S3 credentials if provided (for local S3 or another S3-compatible endpoint)
    # s3.* props are for S3 file I/O; client.* props are for the
    # catalog API client (e.g. Glue boto3 client in PyIceberg).
    if args.s3_endpoint:
        props["s3.endpoint"] = args.s3_endpoint
    if args.s3_access_key:
        props["s3.access-key-id"] = args.s3_access_key
        props["s3.secret-access-key"] = args.s3_secret_key
        props["client.access-key-id"] = args.s3_access_key
        props["client.secret-access-key"] = args.s3_secret_key
    if args.aws_region:
        props["client.region"] = args.aws_region

    print(f"Connecting to {catalog_type} catalog...")
    print(f"  URI: {props.get('uri', 'N/A')}")
    print(f"  Warehouse: {args.warehouse}")
    print()

    return load_catalog("default", **props)


def list_namespaces(catalog):
    """List all namespaces (databases)."""
    print("=" * 60)
    print("NAMESPACES (Databases)")
    print("=" * 60)
    try:
        namespaces = catalog.list_namespaces()
        if not namespaces:
            print("  (no namespaces found)")
        for ns in namespaces:
            print(f"  - {'.'.join(ns)}")
    except Exception as e:
        print(f"  Error listing namespaces: {e}")
    print()


def list_tables(catalog, namespace=None, show_rows=False):
    """List all tables, optionally filtered by namespace."""
    print("=" * 60)
    print("TABLES")
    print("=" * 60)

    try:
        if namespace:
            namespaces = [tuple(namespace.split("."))]
        else:
            namespaces = catalog.list_namespaces()

        total_tables = 0
        for ns in namespaces:
            tables = catalog.list_tables(ns)
            if tables:
                print(f"\n  Namespace: {'.'.join(ns)}")
                for table_id in tables:
                    table_name = ".".join(table_id)
                    if show_rows:
                        row_count = get_table_row_count(catalog, table_name)
                        print(f"    - {table_name}: {row_count} rows")
                    else:
                        print(f"    - {table_name}")
                    total_tables += 1

        if total_tables == 0:
            print("  (no tables found)")

    except Exception as e:
        print(f"  Error listing tables: {e}")
    print()


def get_table_row_count(catalog, table_name):
    """Get the row count for a table."""
    try:
        table = catalog.load_table(table_name)
        # Check for stale metadata
        try:
            snapshot = table.current_snapshot()
            if snapshot is None:
                return 0
        except FileNotFoundError:
            return "(stale metadata)"

        # Get row count from scan
        scan = table.scan()
        df = scan.to_pandas()
        return len(df)
    except Exception as e:
        return f"(error: {e})"


def describe_table(catalog, table_name):
    """Show table schema and metadata."""
    print("=" * 60)
    print(f"TABLE: {table_name}")
    print("=" * 60)

    try:
        table = catalog.load_table(table_name)

        print("\nSchema:")
        for field in table.schema().fields:
            print(f"  - {field.name}: {field.field_type} (nullable={field.optional})")

        print(f"\nLocation: {table.location()}")

        # Show snapshots
        print("\nSnapshots:")
        snapshots = list(table.snapshots())
        if not snapshots:
            print("  (no snapshots)")
        else:
            for snap in snapshots[-5:]:  # Show last 5
                print(f"  - ID: {snap.snapshot_id}, Time: {snap.timestamp_ms}")
            if len(snapshots) > 5:
                print(f"  ... and {len(snapshots) - 5} more")

        # Show current snapshot files
        print("\nData Files (current snapshot):")
        try:
            scan = table.scan()
            files = list(scan.plan_files())
            if not files:
                print("  (no data files)")
            else:
                for f in files[:10]:
                    print(f"  - {f.file.file_path}")
                if len(files) > 10:
                    print(f"  ... and {len(files) - 10} more")
        except Exception as e:
            print(f"  Error scanning files: {e}")

    except Exception as e:
        print(f"Error loading table: {e}")
    print()


def query_table(catalog, table_name, limit=10, s3_args=None, columns=None, where=None):
    """Query table using DuckDB.
    
    Args:
        catalog: PyIceberg catalog
        table_name: Full table name (namespace.table)
        limit: Max rows to return
        s3_args: S3 credentials from command line args
        columns: List of column names to select (None = all)
        where: SQL WHERE clause without 'WHERE' keyword
    """
    import duckdb

    print("=" * 60)
    print(f"QUERY: {table_name} (LIMIT {limit})")
    print("=" * 60)

    try:
        table = catalog.load_table(table_name)

        # Validate metadata is accessible
        try:
            _ = table.current_snapshot()
        except FileNotFoundError as e:
            print("Error: Table has stale metadata (S3 files missing)")
            print(f"  {e}")
            print("\nTo fix, drop the table:")
            print(f"  python {__file__} rest --drop {table_name}")
            return

        # Parse WHERE clause for Iceberg file-level filtering
        iceberg_filter = parse_where_to_iceberg(where)
        
        # Build scan with optional column selection and row filter
        scan_kwargs = {}
        if columns:
            scan_kwargs["selected_fields"] = tuple(columns)
        if iceberg_filter:
            scan_kwargs["row_filter"] = iceberg_filter
            print(f"Iceberg filter: {iceberg_filter}")
        
        scan = table.scan(**scan_kwargs)
        files = [task.file.file_path for task in scan.plan_files()]

        if not files:
            print("  (no data files)")
            return

        print(f"Data files: {len(files)}")

        # Configure DuckDB with S3 credentials
        conn = duckdb.connect()
        conn.execute("INSTALL httpfs; LOAD httpfs;")

        if s3_args:
            if s3_args.s3_access_key:
                conn.execute(f"SET s3_access_key_id='{s3_args.s3_access_key}'")
            if s3_args.s3_secret_key:
                conn.execute(f"SET s3_secret_access_key='{s3_args.s3_secret_key}'")
            if s3_args.s3_endpoint:
                endpoint = s3_args.s3_endpoint.replace("http://", "").replace("https://", "")
                conn.execute(f"SET s3_endpoint='{endpoint}'")
                conn.execute("SET s3_use_ssl=false")
                conn.execute("SET s3_url_style='path'")

        # Build query
        files_str = ", ".join(f"'{f}'" for f in files)
        select_cols = ", ".join(columns) if columns else "*"
        query = f"SELECT {select_cols} FROM parquet_scan([{files_str}])"
        if where:
            query += f" WHERE {where}"
        query += f" LIMIT {limit}"

        print(f"Query: {query[:200]}{'...' if len(query) > 200 else ''}")
        result = conn.execute(query).fetchdf()

        if result.empty:
            print("  (no data)")
        else:
            print(f"Rows: {len(result)}")
            print(f"Columns: {list(result.columns)}")
            print("\nSample data:")
            print(result.to_string(max_rows=limit, max_cols=10))

    except Exception as e:
        print(f"Error querying table: {e}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Query Iceberg tables via different catalog types",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # SQLite catalog (local testing)
  %(prog)s --catalog-type sql --catalog-uri "sqlite:///iceberg_catalog.db"

  # Nessie REST catalog
  %(prog)s --catalog-type rest --catalog-uri "http://localhost:19120/api/v1" \\
      --s3-endpoint "http://localhost:9000" \\
      --s3-access-key aodtadmin --s3-secret-key aodtadmin

  # AWS Glue catalog
  %(prog)s --catalog-type glue --aws-region us-west-2

  # Query specific table
  %(prog)s --catalog-type sql --table default.cirs --limit 5
        """,
    )

    # Catalog type
    parser.add_argument(
        "--catalog-type",
        choices=["sql", "rest", "glue", "hive"],
        default="rest",
        help="Catalog type (default: rest)",
    )
    parser.add_argument(
        "--catalog-uri",
        help="Catalog URI (e.g., sqlite:///..., http://nessie:19120/api/v1)",
    )
    parser.add_argument(
        "--warehouse",
        default="s3://sim-data",
        help="Warehouse path (default: s3://sim-data)",
    )

    # AWS/Glue options
    parser.add_argument("--aws-region", help="AWS region (for Glue)")

    # Nessie options
    parser.add_argument(
        "--nessie-ref", default="main", help="Nessie branch/tag (default: main)"
    )

    # S3 options
    parser.add_argument("--s3-endpoint", help="S3 endpoint URL (for s3compatible endpoints)")
    parser.add_argument("--s3-access-key", help="S3 access key")
    parser.add_argument("--s3-secret-key", help="S3 secret key")

    # Query options
    parser.add_argument("--list-only", action="store_true", help="Only list tables")
    parser.add_argument(
        "--summary", action="store_true",
        help="Show summary with database, tables, and row counts"
    )
    parser.add_argument("--namespace", help="Filter by namespace")
    parser.add_argument("--table", help="Specific table to query (e.g., default.cirs)")
    parser.add_argument(
        "--limit", type=int, default=10, help="Row limit for queries (default: 10)"
    )
    parser.add_argument(
        "--describe", action="store_true", help="Show table schema and metadata"
    )
    parser.add_argument(
        "--columns",
        help="Comma-separated column names to select (e.g., 'ue_id,cir,t_start')"
    )
    parser.add_argument(
        "--where",
        help="SQL WHERE clause for filtering (e.g., 'ue_id = 3 AND t_start > 50')"
    )
    parser.add_argument(
        "--skip-s3-check", action="store_true", help="Skip S3 connectivity check"
    )
    parser.add_argument(
        "--drop",
        metavar="TABLE",
        help="Drop a table (use to clean up stale metadata)",
    )
    parser.add_argument(
        "--drop-namespace",
        metavar="NAMESPACE",
        help="Drop all tables in a namespace then drop the namespace itself",
    )

    args = parser.parse_args()

    # Validate required args
    if args.catalog_type == "rest" and not args.catalog_uri:
        parser.error("--catalog-uri is required for REST catalog")
    if args.catalog_type == "glue" and not args.aws_region:
        parser.error("--aws-region is required for Glue catalog")

    try:
        # Check S3 connectivity first
        if not args.skip_s3_check:
            if not check_s3_connection(args):
                print("S3 connectivity check failed. Use --skip-s3-check to bypass.")
                sys.exit(1)

        # Check Nessie connectivity for REST catalog
        if not args.skip_s3_check:  # Reuse same flag for simplicity
            if not check_nessie_connection(args):
                print("Nessie connectivity check failed. Use --skip-s3-check to bypass.")
                sys.exit(1)

        catalog = get_catalog(args)

        # Handle --drop option
        if args.drop:
            try:
                print(f"Dropping table: {args.drop}")
                catalog.drop_table(args.drop)
                print(f"  Successfully dropped {args.drop}")
            except Exception as e:
                print(f"  Error dropping table: {e}")
            return

        # Handle --drop-namespace option
        if args.drop_namespace:
            ns = args.drop_namespace
            ns_tuple = tuple(ns.split("."))
            try:
                tables = catalog.list_tables(ns_tuple)
                for table_id in tables:
                    full_name = ".".join(table_id)
                    print(f"  Dropping table: {full_name}")
                    try:
                        catalog.drop_table(full_name)
                        print(f"    Dropped {full_name}")
                    except Exception as e:
                        print(f"    Error dropping {full_name}: {e}")
                # Drop the namespace itself
                print(f"  Dropping namespace: {ns}")
                try:
                    catalog.drop_namespace(ns_tuple)
                    print(f"    Dropped namespace {ns}")
                except Exception as e:
                    print(f"    Error dropping namespace {ns}: {e}")
                print(f"  Successfully dropped namespace '{ns}' and its tables")
            except Exception as e:
                print(f"  Error dropping namespace '{ns}': {e}")
            return

        # List namespaces
        list_namespaces(catalog)

        # List tables (with row counts if --summary)
        list_tables(catalog, args.namespace, show_rows=args.summary)

        if args.list_only or args.summary:
            return

        # Parse columns if provided
        columns = [c.strip() for c in args.columns.split(",")] if args.columns else None

        # If specific table requested
        if args.table:
            if args.describe:
                describe_table(catalog, args.table)
            query_table(catalog, args.table, args.limit, args, columns, args.where)
        else:
            # Query first table found
            namespaces = catalog.list_namespaces()
            for ns in namespaces:
                tables = catalog.list_tables(ns)
                if tables:
                    first_table = ".".join(tables[0])
                    print(f"Querying first table found: {first_table}")
                    if args.describe:
                        describe_table(catalog, first_table)
                    query_table(catalog, first_table, args.limit, args, columns, args.where)
                    break

    except ImportError as e:
        print(f"Error: Missing dependency - {e}")
        print("\nInstall required packages:")
        print("  pip install 'pyiceberg[sql-sqlite,s3fs]'  # For SQLite + S3")
        print("  pip install 'pyiceberg[glue]'             # For AWS Glue")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
