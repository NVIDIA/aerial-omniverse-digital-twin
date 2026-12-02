# SPDX-FileCopyrightText: Copyright (c) 2023-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import pickle
import gc
import numpy as np
import time
from chapi_bindings import read_cirs_db

if __name__ == "__main__":
    base = argparse.ArgumentParser()

    base.add_argument(
        "--database",
        type=str,
        dest="database",
        help="Specifies the database to use",
        required=True,
    )

    base.add_argument(
        "--hostname",
        type=str,
        dest="hostname",
        help="Specifies the database to use",
        required=True,
    )

    args = base.parse_args()

    tic = time.perf_counter()
    port = 9000
    data,delays = read_cirs_db(args.hostname, args.database, port)
    toc1 = time.perf_counter()

    print(f'Import: {toc1-tic:04f} seconds')

    if len(data.keys()) > 0:
        ofile = open(f"cfrs.dat", "wb")
        pickle.dump((data,delays), ofile, protocol=pickle.HIGHEST_PROTOCOL)
        ofile.close()
    else:
        print(f"No data found in {args.database}.cfrs")

    toc2 = time.perf_counter()

    print(f'Export: {toc2-toc1:04f} seconds')
    print(f'Total: {toc2-tic:04f} seconds')
