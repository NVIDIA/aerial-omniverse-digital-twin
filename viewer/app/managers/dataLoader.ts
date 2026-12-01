/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Data Loader Utility
 * Loads table data from S3 (Iceberg catalog or legacy Parquet files).
 */

import { s3Client } from "@/services/database";
import type { QueryResult } from "@/services/database/s3Client";
import type { DataSourceType } from "@/store/slices/dataSourceSlice";
import { useViewerStore } from "@/store/viewerStore";
import { GLOBAL_RAY_BUDGET } from "@/utils/rayBudget";

const RAYPATH_ANT_FILTER =
  `ru_ant_el = {'1': 0, '2': 0} AND ue_ant_el = {'1': 0, '2': 0}` as const;

export interface DataFetchOptions {
  where?: string;
  /** Raypaths only; defaults to GLOBAL_RAY_BUDGET. */
  rayBudget?: number;
  /** With `rayBudget`: fraction (0, 1) of the matching rays to keep. */
  rayFraction?: number;
}

/**
 * Fetch data from the active S3 / Iceberg connection.
 * @param tableName The table/file name (without .parquet extension for legacy Parquet mode)
 * @param _database Namespace or prefix (used by S3 client state)
 */
export async function fetchFromDataSource(
  tableName: string,
  _database?: string,
  options?: DataFetchOptions,
): Promise<QueryResult> {
  if (s3Client.hasCatalog()) {
    if (tableName !== "raypaths") {
      return await s3Client.queryViaCatalog(tableName, options);
    }

    const where = options?.where
      ? `${RAYPATH_ANT_FILTER} AND (${options.where})`
      : RAYPATH_ANT_FILTER;

    return await s3Client.queryViaCatalog(tableName, {
      where,
      rayBudget: options?.rayBudget ?? GLOBAL_RAY_BUDGET,
      rayFraction: options?.rayFraction,
    });
  }

  if (tableName === "raypaths") {
    return await s3Client.fetchRaypathsSharded({
      maxRaypaths: 50000,
      skipOnError: true,
    });
  }

  const filename = `${tableName}.parquet`;
  return await s3Client.fetchParquetFile(filename);
}

/**
 * Get the current data source type (always S3 in this viewer).
 */
export function getCurrentDataSourceType(): DataSourceType {
  return useViewerStore.getState().dataSourceType;
}
