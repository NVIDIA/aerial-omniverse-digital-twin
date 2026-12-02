/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Unit tests for dataLoader (fetchFromDataSource, getCurrentDataSourceType)
 */
import { describe, it, expect, vi, beforeEach } from "vitest";
import { fetchFromDataSource, getCurrentDataSourceType } from "./dataLoader";

vi.mock("@/store/viewerStore", () => ({
  useViewerStore: {
    getState: vi.fn(),
  },
}));

vi.mock("@/services/database", () => ({
  s3Client: {
    hasCatalog: vi.fn(),
    queryViaCatalog: vi.fn(),
    fetchRaypathsSharded: vi.fn(),
    fetchParquetFile: vi.fn(),
  },
}));

import { useViewerStore } from "@/store/viewerStore";
import { s3Client } from "@/services/database";

describe("dataLoader", () => {
  beforeEach(() => {
    vi.mocked(useViewerStore.getState).mockReturnValue({
      dataSourceType: "s3",
    } as any);
    vi.mocked(s3Client.hasCatalog).mockReturnValue(false);
  });

  describe("getCurrentDataSourceType", () => {
    it("should return s3 from the store", () => {
      vi.mocked(useViewerStore.getState).mockReturnValue({
        dataSourceType: "s3",
      } as any);
      expect(getCurrentDataSourceType()).toBe("s3");
    });
  });

  describe("fetchFromDataSource", () => {
    it("should use s3 catalog when hasCatalog", async () => {
      vi.mocked(s3Client.hasCatalog).mockReturnValue(true);
      vi.mocked(s3Client.queryViaCatalog).mockResolvedValue({
        data: [{ x: 1 }],
        rows: 1,
      });
      const result = await fetchFromDataSource("my_table");
      expect(s3Client.queryViaCatalog).toHaveBeenCalledWith(
        "my_table",
        undefined,
      );
      expect(result).toEqual({ data: [{ x: 1 }], rows: 1 });
    });

    it("should query raypaths with an 800 rayBudget when hasCatalog", async () => {
      vi.mocked(s3Client.hasCatalog).mockReturnValue(true);
      vi.mocked(s3Client.queryViaCatalog).mockResolvedValue({
        data: [],
        rows: 0,
      });
      await fetchFromDataSource("raypaths");
      expect(s3Client.queryViaCatalog).toHaveBeenCalledWith("raypaths", {
        where: `ru_ant_el = {'1': 0, '2': 0} AND ue_ant_el = {'1': 0, '2': 0}`,
        rayBudget: 800,
      });
    });

    it("should combine a detail time window with the antenna filter", async () => {
      vi.mocked(s3Client.hasCatalog).mockReturnValue(true);
      vi.mocked(s3Client.queryViaCatalog).mockResolvedValue({
        data: [],
        rows: 0,
      });
      await fetchFromDataSource("raypaths", "db", {
        where: "time_idx BETWEEN 2 AND 8",
        rayBudget: 1300,
      });
      expect(s3Client.queryViaCatalog).toHaveBeenCalledWith("raypaths", {
        where: `ru_ant_el = {'1': 0, '2': 0} AND ue_ant_el = {'1': 0, '2': 0} AND (time_idx BETWEEN 2 AND 8)`,
        rayBudget: 1300,
      });
    });
    it("should use fetchRaypathsSharded for raypaths in legacy mode", async () => {
      vi.mocked(s3Client.hasCatalog).mockReturnValue(false);
      vi.mocked(s3Client.fetchRaypathsSharded).mockResolvedValue({
        data: [],
        rows: 0,
      });
      await fetchFromDataSource("raypaths");
      expect(s3Client.fetchRaypathsSharded).toHaveBeenCalledWith({
        maxRaypaths: 50000,
        skipOnError: true,
      });
    });

    it("should use fetchParquetFile for other tables in legacy mode", async () => {
      vi.mocked(s3Client.hasCatalog).mockReturnValue(false);
      vi.mocked(s3Client.fetchParquetFile).mockResolvedValue({
        data: [{ a: 1 }],
        rows: 1,
      });
      const result = await fetchFromDataSource("radio_units");
      expect(s3Client.fetchParquetFile).toHaveBeenCalledWith(
        "radio_units.parquet",
      );
      expect(result).toEqual({ data: [{ a: 1 }], rows: 1 });
    });
  });
});
