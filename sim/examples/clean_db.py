# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import pickle
import gc
import numpy as np
from clickhouse_driver import Client


def clean(host, pattern):

    client = Client(host=host)

    databases = client.execute("show databases")

    for db in databases:

        if pattern in db[0]:
            print(f"dropping database {db[0]}")
            client.execute(f"drop database {db[0]}")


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

    clean(args.hostname, args.pattern)
