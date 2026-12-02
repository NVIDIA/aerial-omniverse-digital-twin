#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Quick start (local Nessie + local S3):
#   python3 extract_CFR_sample.py --database basic6 --ru_id 1 --ue_id 1 --sample 0
#
# Add --s3_endpoint, --s3_access_key, --s3_secret_key, or --iceberg_uri when
# connecting to non-default storage/catalog services.
#
# This script reads CFR rows for one sample/RU/UE tuple from the Iceberg cfrs
# table and packs them into antenna-indexed complex frequency response buffers.
# It writes the extracted data to a sample-cfr-XXXXXX.dat pickle file.



from __future__ import annotations
import re
from typing import Optional
import duckdb
from duckdb import DuckDBPyConnection
import numpy as np
from pyiceberg.catalog import load_catalog
from pyiceberg.catalog import Catalog
import argparse
import sys
import pickle


def connect_catalog(
    catalog_type: str,
    catalog_uri: Optional[str],
    aws_region: Optional[str] = None,
    s3_access_key: Optional[str] = None,
    s3_secret_key: Optional[str] = None,
):
    """Build and return a PyIceberg catalog.

    For REST catalogs, warehouse and S3 file I/O settings are owned by the
    catalog service and returned through the catalog configuration.
    """
    from pyiceberg.catalog import load_catalog

    if catalog_type == "rest":
        props = {"type": "rest", "uri": catalog_uri}
    elif catalog_type == "glue":
        props = {"type": "glue"}
        if aws_region:
            props["region_name"] = aws_region
            props["s3.region"] = aws_region
    else:
        print(f"Error: Unsupported catalog type '{catalog_type}'")
        print("  Supported types: rest, glue")
        sys.exit(1)

    if s3_access_key and s3_secret_key:
        # Credentials are still client-side: the catalog points at the object
        # store, but PyIceberg needs permission to read metadata and data files.
        props["s3.access-key-id"] = s3_access_key
        props["s3.secret-access-key"] = s3_secret_key
        props["client.access-key-id"] = s3_access_key
        props["client.secret-access-key"] = s3_secret_key

    label = catalog_uri if catalog_type == "rest" else f"AWS Glue ({aws_region})"
    print(f"Connecting to {catalog_type.upper()} catalog at {label} ...")

    catalog = load_catalog("default", **props)
    print()
    return catalog


def load_iceberg_catalog(
    warehouse: str = "s3://aerial-data",
    endpoint: str = "http://localhost:9000",
    access_key: str = "aodtadmin",
    secret_key: str = "aodtadmin",
    rest_uri: str = "http://localhost:19120/iceberg/",
    catalog_name: str = "default",
) -> Catalog:
    props = {
        "warehouse": warehouse,
        "type": "rest",
        "uri": rest_uri,
        "s3.endpoint": endpoint,
        "s3.access-key-id": access_key,
        "s3.secret-access-key": secret_key,
        "client.access-key-id": access_key,
        "client.secret-access-key": secret_key,
    }
    return load_catalog(catalog_name, **props)


def connect_duckdb_s3(
    endpoint: str = "http://localhost:9000",
    access_key: str = "aodtadmin",
    secret_key: str = "aodtadmin",
    region: str = "us-east-1",
) -> DuckDBPyConnection:
    host = endpoint.replace("http://", "").replace("https://", "")
    ssl = endpoint.startswith("https://")
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(f"SET s3_endpoint = {host!r}")
    con.execute("SET s3_url_style = 'path'")
    con.execute("SET s3_use_ssl = " + ("true" if ssl else "false"))
    con.execute("SET s3_access_key_id = " + repr(access_key))
    con.execute("SET s3_secret_access_key = " + repr(secret_key))
    con.execute(f"SET s3_region = {region!r}")
    return con

def load_table(
    con: DuckDBPyConnection,
    s3_bucket: str,
    catalog: Catalog,
    database: tuple[str, ...] | str,
    table_name: str,
    columns: list[str] | None = None,
    sample: int | None = 0,
    ru_id: int | None = 0,
    ue_id: int | None = 0,
):
    namespace = (
        tuple(p for p in database.split("/") if p)
        if isinstance(database, str)
        else database
    )
    iceberg_table = catalog.load_table((*namespace, table_name))
    scan = iceberg_table.scan()
    files = [task.file.file_path for task in scan.plan_files()]
    files_str = ", ".join(
        "'" + re.sub(r"^s3://[^/]+", f"s3://{s3_bucket}", f) + "'" for f in files
    )
    cols = ["*"] if columns is None else columns
    select_cols = ", ".join(cols) if cols else "*"
    filters = []
    if sample is not None:
        filters.append(f"time_idx ={sample}")
    if ru_id is not None:
        filters.append(f"ru_id={ru_id}")
    if ue_id is not None:
        filters.append(f"ue_id={ue_id}")
    where_clause = f" where {' and '.join(filters)}" if filters else ""
    query = f"SELECT {select_cols} FROM parquet_scan([{files_str}]){where_clause}"
    return con.execute(query).fetchdf()

def build_cfrs_buffers(
    cfrs,
    con: DuckDBPyConnection,
    s3_bucket: str,
    namespace_path: str,
    max_subcarriers: int = 4096,
):
    ues_panel = con.execute(
        f"SELECT panel FROM parquet_scan(['s3://{s3_bucket}/{namespace_path}/ues/data/ues.parquet'])"
    ).fetchdf()
    ue_panel_id = ues_panel.iloc[0]["panel"][0]

    rus_panel = con.execute(
        f"SELECT panel FROM parquet_scan(['s3://{s3_bucket}/{namespace_path}/rus/data/rus.parquet'])"
    ).fetchdf()
    ru_panel_id = rus_panel.iloc[0]["panel"][0]

    panels = con.execute(
        "SELECT panel_id, dual_polarized, num_loc_antenna_horz, num_loc_antenna_vert,frequencies "
        f"FROM parquet_scan(['s3://{s3_bucket}/{namespace_path}/panels/data/panels.parquet'])"
    ).fetchdf()

    rus=con.execute(
        f"SELECT fft_size,subcarrier_spacing FROM parquet_scan(['s3://{s3_bucket}/{namespace_path}/rus/data/rus.parquet'])"
    ).fetchdf()
    fft_size=rus.iloc[0]["fft_size"]
    scs=rus.iloc[0]["subcarrier_spacing"]
    ue_fc=panels.iloc[0]["frequencies"]
    ru_fc=panels.iloc[0]["frequencies"]

    p_ue = panels.loc[panels["panel_id"] == ue_panel_id].iloc[0]
    p_ru = panels.loc[panels["panel_id"] == ru_panel_id].iloc[0]
    n_ue_h = p_ue["num_loc_antenna_horz"]
    n_ue_v = p_ue["num_loc_antenna_vert"]
    n_ue_p = int(p_ue["dual_polarized"]) + 1  # Boolean to int for Polarization
    n_ru_h = p_ru["num_loc_antenna_horz"]
    n_ru_v = p_ru["num_loc_antenna_vert"]
    n_ru_p = int(p_ru["dual_polarized"]) + 1
    data = {}
    for idx in range(len(cfrs)):
        row = cfrs.iloc[idx]
        sample_idx = row["time_idx"]

        ru_id = row["ru_id"]
        ue_id = row["ue_id"]
        ru_ant_el = row["ru_ant_el"]
        ue_ant_el = row["ue_ant_el"]
        cfr_re = row["cfr_re"]
        cfr_im = row["cfr_im"]

        ru_h = ru_ant_el["1"]
        ru_v = ru_ant_el["2"]
        ru_pol_idx = ru_ant_el["3"]

        ue_h = ue_ant_el["1"]
        ue_v = ue_ant_el["2"]
        ue_pol_idx = ue_ant_el["3"]

        if sample_idx not in data:
            data[sample_idx] = {}

        ru_cm_idx = (n_ru_v * ru_h + ru_v) * n_ru_p + ru_pol_idx
        ue_cm_idx = (n_ue_v * ue_h + ue_v) * n_ue_p + ue_pol_idx

        buffer_ru = data[sample_idx].get(ru_id, {})

        buffer_ue = buffer_ru.get(
            ue_id,
            np.zeros(
                (
                    max_subcarriers,
                    n_ue_h * n_ue_v * n_ue_p,
                    n_ru_h * n_ru_v * n_ru_p,
                ),
                dtype=complex,
            ),
        )

        for k in np.arange(0, len(cfr_re)):
            buffer_ue[k, ue_cm_idx, ru_cm_idx] = complex(cfr_re[k], cfr_im[k])

        buffer_ru[ue_id] = buffer_ue
        data[sample_idx][ru_id] = buffer_ru

    return fft_size, scs, ue_fc,ru_fc,data


def import_data(args):
    catalog = load_iceberg_catalog(endpoint=args.s3_endpoint, access_key=args.s3_access_key, secret_key=args.s3_secret_key, rest_uri=args.iceberg_uri, catalog_name="default")
    con = connect_duckdb_s3(endpoint=args.s3_endpoint, access_key=args.s3_access_key, secret_key=args.s3_secret_key)

    cfrs = load_table(con, args.s3_bucket, catalog, args.database, table_name="cfrs", sample=args.sample, ru_id=args.ru_id, ue_id=args.ue_id)
    fft_size, scs, ue_fc,ru_fc,data = build_cfrs_buffers(cfrs, con, args.s3_bucket, args.database)
    return fft_size, scs, ue_fc,ru_fc,data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Digital Twin Client - Full Simulation Example",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract one CFRS sample for a specific RU/UE pair
  python extract_CFR_sample.py --database db_name --ru_id 1 --ue_id 1 --sample 0
        """
    )

    parser.add_argument("--s3_endpoint", type=str, default="http://localhost:9000", help="S3 endpoint URL. Required for s3compatible; leave empty for AWS.")
    parser.add_argument("--s3_bucket", type=str, default="aerial-data", help="S3 bucket name")
    parser.add_argument("--s3_provider", type=str, default="s3compatible", choices=["s3compatible", "aws"], help="S3 provider.")
    parser.add_argument("--s3_access_key", type=str, default="aodtadmin", help="S3 access key (s3compatible only)")
    parser.add_argument("--s3_secret_key", type=str, default="aodtadmin", help="S3 secret key (s3compatible only)")
    parser.add_argument("--iceberg_uri", type=str, default="http://localhost:19120/iceberg", help="Iceberg catalog URI. Needs to be running and reachable.")
    parser.add_argument("--iceberg_catalog_type", type=str, default="rest", choices=["sql", "rest", "glue"], help="Iceberg catalog type")
    parser.add_argument("--database", type=str, dest="database", help="Specifies the database to use", required=True)
    parser.add_argument("--ru_id", type=int, dest="ru_id", help="Specifies the RU ID", required=True)
    parser.add_argument("--ue_id", type=int, dest="ue_id", help="Specifies the UE ID", required=True)
    parser.add_argument("--sample", type=int, dest="sample", help="Specifies the sample to extract", required=True)

    args = parser.parse_args()

    fft_size, scs, ue_fc,ru_fc,data = import_data(args)

    if len(data.keys()) > 0:
        with open(f"sample-cfr-{str(args.sample).zfill(6)}.dat", "wb") as ofile:
            pickle.dump((fft_size, scs, ue_fc,ru_fc, data), ofile, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        print(f"No data found in the {args.database}.cfrs!")
