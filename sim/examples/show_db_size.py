# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import pickle
import gc
import numpy as np
import pandas as pd
from clickhouse_driver import Client


def show_size(host, pattern):

    client = Client(host=host)
    databases = client.execute("show databases")
    dfs = []

    for db in databases:
        if pattern in db[0]:
            res, columns = client.execute(f"""SELECT table_schema \"DB Name\", 
                            ROUND(SUM(data_length) / 1024 / 1024, 1) 
                            \"DB Size in MB\"
                            FROM information_schema.tables 
                            WHERE table_schema='{db[0]}'
                            GROUP BY table_schema;""",
                            with_column_types=True)
            dfs.append(pd.DataFrame(res, columns=[tuple[0] for tuple in columns]))

    if len(dfs) > 0:
        print(pd.concat(dfs, ignore_index=True).to_markdown())
    else:
        print(f"no databases found that match the pattern {pattern}")

if __name__ == "__main__":
    base = argparse.ArgumentParser()

    base.add_argument(
        "--db_hostname",
        type=str,
        dest="hostname",
        required=True)
    base.add_argument(
        "--pattern",
        type=str,
        dest="pattern",
        required=True,
    )

    args = base.parse_args()

    show_size(args.hostname, args.pattern)
