#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from clickhouse_driver import Client
import subprocess
import logging
import os
import argparse
from pathlib import Path

def get_all_tables(client, database, table_filter=None):
    """Get list of all tables in the database."""
    try:
        query = f"""
            SELECT name 
            FROM system.tables 
            WHERE database = '{database}'
        """
        if table_filter:
            query += f" AND name LIKE '{table_filter}'"
        tables = client.execute(query)
        return [table[0] for table in tables]
    except Exception as e:
        raise Exception(f"Failed to get table list: {str(e)}")

def export_table_to_parquet(client, host, database, table_name, output_dir):
    """Export a single table to parquet file."""
    try:
        # make the output directory if does not already exist
        table_output_dir = os.path.join(output_dir, database)
        os.makedirs(table_output_dir, exist_ok=True)
        
        row_count = client.execute(f"SELECT count() FROM {database}.{table_name}")[0][0]
        output_file = os.path.join(table_output_dir, f"{table_name}.parquet")
        
        # export directly to parquet using clickhouse client
        cmd = [
            'clickhouse',
            'client',
            '--host', host,
            '--query', f"SELECT * FROM {database}.{table_name} FORMAT Parquet",
        ]
        
        with open(output_file, 'wb') as f:
            subprocess.run(cmd, stdout=f, check=True)
            
        return output_file, row_count
    
    except Exception as e:
        logging.error(f"Error exporting {table_name}: {str(e)}")
        raise

def export_database(config):
    """Export all tables from a database to parquet files."""
    try:
        client = Client(host=config['host'])
        tables = get_all_tables(client, config['database'], config.get('table_filter'))
        logging.info(f"Found {len(tables)} tables in database {config['database']}")
        
        for table in tables:
            try:
                output_file, row_count = export_table_to_parquet(
                    client=client,
                    host=config['host'],
                    database=config['database'],
                    table_name=table,
                    output_dir=config.get('output_dir', 'exports'),
                )
                logging.info(f"Exported table {table} ({row_count} rows) to {output_file}")
            except Exception as e:
                logging.error(f"Failed to export {table}: {str(e)}")
                raise
                
    except Exception as e:
        logging.error(f"Database export failed: {str(e)}")
        raise

def parse_args():
    parser = argparse.ArgumentParser(description='Export clickhouse database tables to parquet files')
    parser.add_argument('--host', default='localhost', help='clickhouse host address')
    parser.add_argument('--database', required=True, help='Database name to export')
    parser.add_argument('--output-dir', default='exports', help='Output directory for exported parquet files')
    parser.add_argument('--table', help='Optional table name filter')
    return parser.parse_args()

def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    
    config = {
        'host': args.host,
        'database': args.database,
        'output_dir': args.output_dir,
        'table_filter': args.table
    }
    
    try:
        export_database(config)
        logging.info("Database export completed successfully")
    except Exception as e:
        logging.error(f"Database export failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()