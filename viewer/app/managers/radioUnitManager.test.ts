/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { beforeEach, describe, expect, it, vi } from "vitest";
import type { RadioUnit } from "@/types";
import { panelManager } from "./panelManager";
import { RadioUnitManager } from "./radioUnitManager";

vi.mock("./dataLoader", () => ({
  fetchFromDataSource: vi.fn(),
}));

vi.mock("@/services/cesium", () => ({
  localToCartographic: vi.fn(() => ({
    longitude: 0,
    latitude: 0,
    height: 0,
  })),
}));

function createRadioUnit(id = 1): RadioUnit {
  return {
    id,
    position: {
      cartographic: {} as RadioUnit["position"]["cartographic"],
      terrainHeight: 0,
    },
    orientation: {} as RadioUnit["orientation"],
    cellId: id,
    enableRays: true,
    fftSize: 4096,
    subcarrierSpacingKHz: 30,
    height: 10,
    mechAzimuth: 0,
    mechTilt: 0,
    panelType: "panel_01",
    radiatedPower: 43,
  };
}

describe("RadioUnitManager", () => {
  let manager: RadioUnitManager;

  beforeEach(() => {
    vi.clearAllMocks();
    panelManager.clear();
    manager = new RadioUnitManager();
  });

  it("adds, gets, updates, and removes radio units", () => {
    const ru = createRadioUnit();
    manager.add(ru);

    expect(manager.get(1)).toEqual(ru);

    manager.update(1, {
      fftSize: 256,
      subcarrierSpacingKHz: 60,
      radiatedPower: 30,
    });
    expect(manager.get(1)).toMatchObject({
      fftSize: 256,
      subcarrierSpacingKHz: 60,
      radiatedPower: 30,
    });

    manager.remove(1);
    expect(manager.get(1)).toBeUndefined();
  });

  it("derives the orientation when only the mechanical angles change", () => {
    manager.add(createRadioUnit());

    manager.update(1, { mechAzimuth: 90, mechTilt: 10 });

    const ru = manager.get(1)!;
    expect(ru.orientation.heading).toBeCloseTo(Math.PI / 2, 9);
    expect(ru.orientation.pitch).toBeCloseTo((10 * Math.PI) / 180, 9);
    expect(ru.orientation.roll).toBe(0);
  });

  it("keeps an explicitly supplied orientation", () => {
    manager.add(createRadioUnit());
    const orientation = {
      heading: 1,
      pitch: 2,
      roll: 3,
    } as RadioUnit["orientation"];

    manager.update(1, { mechAzimuth: 90, orientation });

    expect(manager.get(1)!.orientation).toBe(orientation);
  });

  it("notifies subscribers and supports unsubscribe", () => {
    const callback = vi.fn();
    const unsubscribe = manager.subscribe(callback);

    manager.add(createRadioUnit());
    expect(callback).toHaveBeenCalledTimes(1);

    unsubscribe();
    manager.add(createRadioUnit(2));
    expect(callback).toHaveBeenCalledTimes(1);
  });

  it("replaces and clears all radio units", () => {
    manager.add(createRadioUnit());
    manager.setAll(new Map([[2, createRadioUnit(2)]]));

    expect(manager.getAll().size).toBe(1);
    expect(manager.get(2)).toBeDefined();

    manager.clear();
    expect(manager.getAll().size).toBe(0);
  });

  it("loads the exact fresh rus schema and converts database units", async () => {
    const { fetchFromDataSource } = await import("./dataLoader");

    vi.mocked(fetchFromDataSource)
      .mockResolvedValueOnce({
        data: [
          {
            panel_name: "panel_03",
            name: "panel_03",
            antenna_names: ["infinitesimal_dipole"],
            frequencies: [3600000000],
            reference_freq: 3600000000,
            dual_polarized: false,
            num_loc_antenna_horz: 1,
            num_loc_antenna_vert: 2,
            antenna_spacing_horz: 4.16,
            antenna_spacing_vert: 4.16,
            antenna_roll_angle_first_polz: 0,
            antenna_roll_angle_second_polz: 0,
          },
        ],
        rows: 1,
      })
      .mockResolvedValueOnce({
        data: [
          {
            ID: 7,
            subcarrier_spacing: 60000,
            fft_size: 256,
            radiated_power: 19.9526231496888,
            height: 10,
            mech_azimuth: 45,
            mech_tilt: 5,
            panel: [0],
            position: [100, 200, 300],
          },
        ],
        rows: 1,
      });

    await panelManager.load("test_db");
    await manager.load("test_db");

    const ru = manager.get(7);
    expect(ru).toMatchObject({
      id: 7,
      cellId: 7,
      fftSize: 256,
      subcarrierSpacingKHz: 60,
      height: 10,
      mechAzimuth: 45,
      mechTilt: 5,
      panelType: "panel_03",
      carrierFreqMHz: 3600,
    });
    expect(ru?.radiatedPower).toBeCloseTo(43);
    expect(fetchFromDataSource).toHaveBeenNthCalledWith(2, "rus", "test_db");
    expect(fetchFromDataSource).not.toHaveBeenCalledWith(
      "dus",
      expect.anything(),
    );
  });

  describe("database position height", () => {
    async function loadSingleRu(row: Record<string, unknown>) {
      const { fetchFromDataSource } = await import("./dataLoader");
      const { localToCartographic } = await import("@/services/cesium");
      vi.mocked(localToCartographic).mockImplementationOnce(
        (p: number[]) =>
          ({
            longitude: 0,
            latitude: 0,
            height: p[2] * 0.01,
          }) as ReturnType<typeof localToCartographic>,
      );
      vi.mocked(fetchFromDataSource).mockResolvedValueOnce({
        data: [
          {
            ID: 1,
            subcarrier_spacing: 30000,
            fft_size: 4096,
            radiated_power: 1,
            mech_azimuth: 0,
            mech_tilt: 0,
            panel: [],
            ...row,
          },
        ],
        rows: 1,
      });
      await manager.load("test_db");
      return manager.get(1);
    }

    it("stores the mount point, height below the panel centre", async () => {
      const ru = await loadSingleRu({
        position: [10, 20, 7810.859375],
        height: 2.5,
      });

      expect(ru?.position.cartographic.height).toBeCloseTo(75.61, 2);
      expect(ru?.position.terrainHeight).toBe(0);
      expect(ru?.height).toBe(2.5);
    });

    it.each([
      ["missing", undefined],
      ["NaN", Number.NaN],
    ])("keeps the panel height when height is %s", async (_label, height) => {
      const ru = await loadSingleRu({
        position: [10, 20, 7810.859375],
        height,
      });

      expect(Number.isNaN(ru?.position.cartographic.height)).toBe(false);
      expect(ru?.position.cartographic.height).toBeCloseTo(78.10859375, 6);
      expect(ru?.position.terrainHeight).toBe(0);
    });
  });

  it("handles query errors without replacing state", async () => {
    const { fetchFromDataSource } = await import("./dataLoader");
    const consoleError = vi
      .spyOn(console, "error")
      .mockImplementation(() => {});
    manager.add(createRadioUnit());
    vi.mocked(fetchFromDataSource).mockResolvedValue({
      data: [],
      rows: 0,
      error: "Query failed",
    });

    await manager.load("test_db");

    expect(manager.getAll().size).toBe(1);
    expect(consoleError).toHaveBeenCalled();
    consoleError.mockRestore();
  });
});
