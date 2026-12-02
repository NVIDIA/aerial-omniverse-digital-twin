#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


# read from parqet
clickhouse client --query "INSERT INTO asim_test.db_info FROM INFILE 'asim_db_info.parquet' FORMAT Parquet;"
clickhouse client --query "INSERT INTO asim_test.time_info FROM INFILE 'asim_time_info.parquet' FORMAT Parquet;"
clickhouse client --query "INSERT INTO asim_test.materials FROM INFILE 'asim_materials.parquet' FORMAT Parquet;"
clickhouse client --query "INSERT INTO asim_test.world FROM INFILE 'asim_world.parquet' FORMAT Parquet;"
clickhouse client --query "INSERT INTO asim_test.scenario FROM INFILE 'asim_scenario.parquet' FORMAT Parquet;"
clickhouse client --query "INSERT INTO asim_test.raypaths FROM INFILE 'asim_raypaths.parquet' FORMAT Parquet;"
clickhouse client --query "INSERT INTO asim_test.cirs FROM INFILE 'asim_cirs.parquet' FORMAT Parquet;"
clickhouse client --query "INSERT INTO asim_test.cfrs FROM INFILE 'asim_cfrs.parquet' FORMAT Parquet;"
clickhouse client --query "INSERT INTO asim_test.ues FROM INFILE 'asim_ues.parquet' FORMAT Parquet;"
clickhouse client --query "INSERT INTO asim_test.rus FROM INFILE 'asim_rus.parquet' FORMAT Parquet;"
clickhouse client --query "INSERT INTO asim_test.panels FROM INFILE 'asim_panels.parquet' FORMAT Parquet;"
clickhouse client --query "INSERT INTO asim_test.patterns FROM INFILE 'asim_patterns.parquet' FORMAT Parquet;"
