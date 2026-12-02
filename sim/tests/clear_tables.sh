#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

_ch_url=${CLICKHOUSE_URL:-localhost:9000}
_ch_host=${_ch_url%%:*}
_ch_port=${_ch_url##*:}
CH="clickhouse client --host ${_ch_host} --port ${_ch_port}"

# export into parquet
$CH --query "TRUNCATE TABLE IF EXISTS asim_test.db_info"
$CH --query "TRUNCATE TABLE IF EXISTS asim_test.time_info"
$CH --query "TRUNCATE TABLE IF EXISTS asim_test.materials"
$CH --query "TRUNCATE TABLE IF EXISTS asim_test.world"
$CH --query "TRUNCATE TABLE IF EXISTS asim_test.scenario"
$CH --query "TRUNCATE TABLE IF EXISTS asim_test.raypaths"
$CH --query "TRUNCATE TABLE IF EXISTS asim_test.cirs"
$CH --query "TRUNCATE TABLE IF EXISTS asim_test.cfrs"
$CH --query "TRUNCATE TABLE IF EXISTS asim_test.ues"
$CH --query "TRUNCATE TABLE IF EXISTS asim_test.rus"
$CH --query "TRUNCATE TABLE IF EXISTS asim_test.panels"
$CH --query "TRUNCATE TABLE IF EXISTS asim_test.patterns"
