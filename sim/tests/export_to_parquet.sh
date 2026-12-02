#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


# export into parquet
clickhouse client --query "SELECT * FROM asim_test.db_info" --format Parquet > asim_db_info.parquet
clickhouse client --query "SELECT * FROM asim_test.time_info" --format Parquet > asim_time_info.parquet
clickhouse client --query "SELECT * FROM asim_test.materials" --format Parquet > asim_materials.parquet
clickhouse client --query "SELECT * FROM asim_test.world" --format Parquet > asim_world.parquet
clickhouse client --query "SELECT * FROM asim_test.scenario" --format Parquet > asim_scenario.parquet
clickhouse client --query "SELECT * FROM asim_test.raypaths" --format Parquet > asim_raypaths.parquet
clickhouse client --query "SELECT * FROM asim_test.cirs" --format Parquet > asim_cirs.parquet
clickhouse client --query "SELECT * FROM asim_test.cfrs" --format Parquet > asim_cfrs.parquet
clickhouse client --query "SELECT * FROM asim_test.ues" --format Parquet > asim_ues.parquet
clickhouse client --query "SELECT * FROM asim_test.rus" --format Parquet > asim_rus.parquet
clickhouse client --query "SELECT * FROM asim_test.panels" --format Parquet > asim_panels.parquet
clickhouse client --query "SELECT * FROM asim_test.patterns" --format Parquet > asim_patterns.parquet
