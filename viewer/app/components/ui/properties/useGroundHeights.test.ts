/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Unit tests for useGroundHeights hook
 */
import { describe, it, expect, beforeEach, vi } from "vitest";
import { renderHook, waitFor } from "@testing-library/react";
import { useGroundHeights } from "./useGroundHeights";

vi.mock("~/managers/ymlConfigLoader", () => ({
  groundPointKey: (lon: number, lat: number) =>
    `${lat.toFixed(9)}|${lon.toFixed(9)}`,
  sampleGroundHeights: vi.fn(),
}));

describe("useGroundHeights", () => {
  let sampleGroundHeights: any;

  beforeEach(async () => {
    vi.clearAllMocks();
    const module = await import("~/managers/ymlConfigLoader");
    sampleGroundHeights = module.sampleGroundHeights;
    sampleGroundHeights.mockImplementation(
      async (points: { lon: number; lat: number }[]) =>
        points.map((p) => p.lon * 10),
    );
  });

  it("returns undefined while pending, then the sampled height", async () => {
    const { result } = renderHook(() => useGroundHeights([{ lon: 1, lat: 2 }]));

    expect(result.current(1, 2)).toBeUndefined();
    await waitFor(() => expect(result.current(1, 2)).toBe(10));
  });

  it("samples each distinct point once and does not re-sample for a new array with the same points", async () => {
    const { result, rerender } = renderHook(
      ({ pts }) => useGroundHeights(pts),
      {
        initialProps: {
          pts: [
            { lon: 1, lat: 2 },
            { lon: 1, lat: 2 },
          ],
        },
      },
    );
    await waitFor(() => expect(result.current(1, 2)).toBe(10));

    rerender({ pts: [{ lon: 1, lat: 2 }] });

    expect(sampleGroundHeights).toHaveBeenCalledTimes(1);
    expect(sampleGroundHeights.mock.calls[0][0]).toHaveLength(1);
  });

  it("re-samples when the points change and ignores stale results", async () => {
    let resolveFirst!: (h: (number | undefined)[]) => void;
    sampleGroundHeights.mockImplementationOnce(
      () => new Promise((r) => (resolveFirst = r)),
    );
    const { result, rerender } = renderHook(
      ({ pts }) => useGroundHeights(pts),
      { initialProps: { pts: [{ lon: 1, lat: 2 }] } },
    );

    rerender({ pts: [{ lon: 3, lat: 4 }] });
    await waitFor(() => expect(result.current(3, 4)).toBe(30));

    resolveFirst([999]);
    await Promise.resolve();
    expect(result.current(1, 2)).toBeUndefined();
    expect(result.current(3, 4)).toBe(30);
    expect(sampleGroundHeights).toHaveBeenCalledTimes(2);
  });
});
