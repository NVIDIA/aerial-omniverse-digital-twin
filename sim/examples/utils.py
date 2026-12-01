# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
from pathlib import Path
from clickhouse_driver.errors import ServerException, Error
from typing import Dict, Tuple, List
from clickhouse_driver import Client

def handle_calls_query_clickhouse(func):
    ''''a decorator for handling exceptions if func contains clickhouse query'''
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except ServerException as e:
            print(f"Server error occurred: {e}")
        except Error as e:
            print(f"An error occurred with ClickHouse: {e}")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
    return wrapper

def helper_check_and_create_dict(D: dict, keys: list, val: any):
    '''Recursively create a dict entry to avoid non-existing key error
    e.g., For a nested dict in the form of D[keys[0]][keys[1]][keys[2]] = val,
    this function can be called before assigning value for D[keys[0]][keys[1]][keys[2]]
    '''
    if not keys:
        raise ValueError("Keys list cannot be empty")
    if len(keys) == 1:
        if keys[0] not in D:
            D[keys[0]] = val
            return
    else:
        if keys[0] not in D:
            D[keys[0]] = {}
    helper_check_and_create_dict(D=D[keys[0]], keys=keys[1:], val= val)

@handle_calls_query_clickhouse
def get_database_schema(client:Client) -> Dict[Dict[str, Dict[str, int]], Dict[str, Dict[str, str]]]:
    tables = client.execute("SHOW TABLES") # Get all table names in the database

    db_ind: Dict[str, Dict[str, int]] = {} # {table_name: {column_name: index} }
    db_type: Dict[str, Dict[str, int]] = {} # {table_name: {column_name: type} }

    for (table_name,) in tables:
        # Get column information for the current table
        columns = client.execute(f"DESCRIBE {table_name}")

        # Create a dictionary for the current table's columns
        table_dict_index = {column_name: index for index, (column_name, *_) in enumerate(columns)}
        table_dict_type = {column_name: data_type for _, (column_name, data_type, *_) in enumerate(columns)}


        # Add the table dictionary to the main dictionary
        db_ind[table_name] = table_dict_index
        db_type[table_name] = table_dict_type

    return {'col_index': db_ind, 'col_type': db_type}

def test_get_database_schema(hostname:str, database:str):
    client = Client(host=hostname, database=database)
    db_ind = get_database_schema(client= client)
    return 0

if __name__ == "__main__":
    base = argparse.ArgumentParser()

    base.add_argument(
        "--hostname",
        type=str,
        dest="hostname",
        help="Specifies the clickhouse host to use",
        required=True,
    )

    base.add_argument(
        "--database",
        type=str,
        dest="database",
        help="Specifies the database to use",
        required=True,
    )

    args = base.parse_args()

    test_get_database_schema(hostname = args.hostname, database = args.database)