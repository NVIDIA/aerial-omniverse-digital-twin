/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Data Source Slice
 * The viewer uses S3 / Iceberg for data (S3-compatible storage and catalog).
 */

export type DataSourceType = "s3";

const STORAGE_KEY_DATA_SOURCE = "data_source_type";

export interface DataSourceSlice {
  dataSourceType: DataSourceType;
  setDataSourceType: (type: DataSourceType) => void;
}

/**
 * Create data source slice
 */
export const createDataSourceSlice = (
  set: any,
  _get: any,
): DataSourceSlice => ({
  // S3 is the only data source type, so the saved value is not consulted.
  dataSourceType: "s3",

  setDataSourceType: (type: DataSourceType) => {
    set({ dataSourceType: type });

    if (typeof window !== "undefined") {
      try {
        localStorage.setItem(STORAGE_KEY_DATA_SOURCE, type);
      } catch (error) {
        console.error(
          "[DataSource Slice] Failed to save data source type:",
          error,
        );
      }
    }
  },
});
