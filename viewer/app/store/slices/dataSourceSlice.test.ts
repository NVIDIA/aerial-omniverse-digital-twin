/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, it, expect, beforeEach, vi } from "vitest";
import { createDataSourceSlice, type DataSourceSlice } from "./dataSourceSlice";

const STORAGE_KEY = "data_source_type";

describe("createDataSourceSlice", () => {
  let mockSet: ReturnType<typeof vi.fn>;
  let slice: DataSourceSlice;

  beforeEach(() => {
    localStorage.clear();
    mockSet = vi.fn();
    const result = createDataSourceSlice(mockSet, null);
    slice = result;
  });

  describe("Initial state (getInitialDataSourceType)", () => {
    it("should default to s3 when no value in localStorage", () => {
      expect(slice.dataSourceType).toBe("s3");
    });

    it("should use saved s3 from localStorage", () => {
      localStorage.setItem(STORAGE_KEY, "s3");
      const s = createDataSourceSlice(mockSet, null);
      expect(s.dataSourceType).toBe("s3");
    });

    it("should default to s3 when saved value is invalid", () => {
      localStorage.setItem(STORAGE_KEY, "invalid");
      const s = createDataSourceSlice(mockSet, null);
      expect(s.dataSourceType).toBe("s3");
    });

    it("should default to s3 when localStorage throws", () => {
      const spy = vi
        .spyOn(Storage.prototype, "getItem")
        .mockImplementation(() => {
          throw new Error("fail");
        });
      const s = createDataSourceSlice(mockSet, null);
      expect(s.dataSourceType).toBe("s3");
      spy.mockRestore();
    });
  });

  describe("setDataSourceType", () => {
    it("should call set with s3", () => {
      slice.setDataSourceType("s3");
      expect(mockSet).toHaveBeenCalledWith({ dataSourceType: "s3" });
    });

    it("should persist s3 to localStorage", () => {
      slice.setDataSourceType("s3");
      expect(localStorage.getItem(STORAGE_KEY)).toBe("s3");
    });

    it("should handle localStorage errors gracefully", () => {
      const spy = vi.spyOn(localStorage, "setItem").mockImplementation(() => {
        throw new Error("fail");
      });
      const consoleSpy = vi
        .spyOn(console, "error")
        .mockImplementation(() => {});
      slice.setDataSourceType("s3");
      expect(consoleSpy).toHaveBeenCalled();
      spy.mockRestore();
      consoleSpy.mockRestore();
    });
  });
});
