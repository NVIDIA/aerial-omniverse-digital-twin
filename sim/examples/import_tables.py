#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import subprocess
import logging
from pathlib import Path
try:
    from chapi_bindings import create_clickhouse_db
except Exception as e:
    logging.error(f"Error importing chapi_bindings: {e}.  Please make sure it is in your PYTHONPATH.")
    raise

def import_table(database: str, parquet_file: Path, host: str = 'localhost') -> None:
    """Import a single parquet file into clickhouse using client."""
    table_name = parquet_file.stem
    
    try:
        cmd = [
            'clickhouse',
            'client',
            '--host', host,
            '--query', f"INSERT INTO {database}.{table_name} FROM INFILE '{parquet_file}' FORMAT Parquet"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise Exception(f"Import failed: {result.stderr}")
        
        logging.info(f"Successfully imported {parquet_file} into {database}.{table_name}")
        
    except Exception as e:
        logging.error(f"Error importing {table_name}: {str(e)}")
        raise

def get_parquet_files(input_dir: str, table_filter: str = None) -> list:
    """Get list of parquet files to import."""
    parquet_files = list(Path(input_dir).rglob("*.parquet"))
    if table_filter:
        parquet_files = [f for f in parquet_files if table_filter in f.stem]
    return parquet_files

def parse_args():
    parser = argparse.ArgumentParser(description='Import parquet files into clickhouse database')
    parser.add_argument('--host', default='localhost', help='clickhouse host address')
    parser.add_argument('--database', required=True, help='Target database name')
    parser.add_argument('--input-dir', required=True, help='Input directory containing parquet files')
    parser.add_argument('--table', help='Optional table name filter')
    return parser.parse_args()

def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    
    try:
        port = 9000
        ret = create_clickhouse_db(args.host, args.database, port)
        if ret != 0:
            logging.error(f"Failed to create database {args.database} using host {args.host} and port {port}")
            return
        
        parquet_files = get_parquet_files(args.input_dir, args.table)
        logging.info(f"Found {len(parquet_files)} parquet files to import")
        
        for parquet_file in parquet_files:
            import_table(
                database=args.database,
                parquet_file=parquet_file,
                host=args.host
            )
            
        logging.info("Database import completed successfully")
        
    except Exception as e:
        logging.error(f"Database import failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
