/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Unit tests for userEquipmentManager
 */
import { describe, it, expect, beforeEach, vi } from "vitest";
import { UserEquipmentManager } from "./userEquipmentManager";
import type { UserEquipment, Waypoint } from "@/types";

// Mock dependencies
vi.mock("./dataLoader", () => ({
  fetchFromDataSource: vi.fn(),
}));

vi.mock("@/services/database", () => ({
  s3Client: {
    hasCatalog: () => false,
    getCurrentDatabase: () => "",
    getTablesFromCatalog: vi.fn(async () => []),
  },
}));

vi.mock("@/services/cesium", () => ({
  localToCartographicBatched: vi.fn((positions: number[][]) =>
    positions.map((pos) => ({
      longitude: 0,
      latitude: 0,
      height: pos[2] / 100,
    })),
  ),
}));

describe("UserEquipmentManager", () => {
  let manager: UserEquipmentManager;

  beforeEach(() => {
    vi.clearAllMocks();
    manager = new UserEquipmentManager();
  });

  describe("Initial State", () => {
    it("should start with empty map", () => {
      expect(manager.getAll().size).toBe(0);
    });
  });

  describe("get", () => {
    it("should return undefined for non-existent id", () => {
      expect(manager.get(999)).toBeUndefined();
    });

    it("should return user equipment for existing id", () => {
      const ue: UserEquipment = {
        id: 1,
        isManual: false,
        isManualMobility: false,
        isIndoorMobility: false,
        radiatedPower: 20,
        height: 1.5,
        mechTilt: 0,
        panel: [0],
        positions: [],
        waypoints: [],
      };

      const ueMap = new Map<number, UserEquipment>();
      ueMap.set(1, ue);
      manager.setAll(ueMap);

      expect(manager.get(1)).toEqual(ue);
    });
  });

  describe("isProcedural", () => {
    it("is true only for a known UE that is not manual", () => {
      const base: UserEquipment = {
        id: 1,
        isManual: false,
        isManualMobility: false,
        isIndoorMobility: false,
        radiatedPower: 20,
        height: 1.5,
        mechTilt: 0,
        panel: [0],
        positions: [],
        waypoints: [],
      };
      manager.setAll(
        new Map([
          [1, base],
          [2, { ...base, id: 2, isManual: true }],
        ]),
      );

      expect(manager.isProcedural(1)).toBe(true);
      expect(manager.isProcedural(2)).toBe(false);
      expect(manager.isProcedural(999)).toBe(false);
    });
  });

  describe("canDrag", () => {
    it("is true only for a known outdoor manual UE", () => {
      const base: UserEquipment = {
        id: 1,
        isManual: true,
        isManualMobility: true,
        isIndoorMobility: false,
        radiatedPower: 20,
        height: 1.5,
        mechTilt: 0,
        panel: [0],
        positions: [],
        waypoints: [],
      };
      manager.setAll(
        new Map([
          [1, base],
          [2, { ...base, id: 2, isManual: false }],
          [3, { ...base, id: 3, isIndoorMobility: true }],
          [4, { ...base, id: 4, isManual: false, isIndoorMobility: true }],
        ]),
      );

      expect(manager.canDrag(1)).toBe(true);
      expect(manager.canDrag(2)).toBe(false);
      expect(manager.canDrag(3)).toBe(false);
      expect(manager.canDrag(4)).toBe(false);
      expect(manager.canDrag(999)).toBe(false);
    });
  });

  describe("add", () => {
    it("should add a user equipment", () => {
      const ue: UserEquipment = {
        id: 1,
        isManual: false,
        isManualMobility: false,
        isIndoorMobility: false,
        radiatedPower: 20,
        height: 1.5,
        mechTilt: 0,
        panel: [0],
        positions: [],
        waypoints: [],
      };

      manager.add(ue);

      expect(manager.getAll().size).toBe(1);
      expect(manager.get(1)).toEqual(ue);
    });

    it("should notify subscribers", () => {
      const callback = vi.fn();
      manager.subscribe(callback);

      const ue: UserEquipment = {
        id: 1,
        isManual: false,
        isManualMobility: false,
        isIndoorMobility: false,
        radiatedPower: 20,
        height: 1.5,
        mechTilt: 0,
        panel: [0],
        positions: [],
        waypoints: [],
      };

      manager.add(ue);

      expect(callback).toHaveBeenCalledWith(manager.getAll());
    });
  });

  describe("remove", () => {
    it("should remove a user equipment", () => {
      const ue: UserEquipment = {
        id: 1,
        isManual: false,
        isManualMobility: false,
        isIndoorMobility: false,
        radiatedPower: 20,
        height: 1.5,
        mechTilt: 0,
        panel: [0],
        positions: [],
        waypoints: [],
      };

      manager.add(ue);
      manager.remove(1);

      expect(manager.getAll().size).toBe(0);
    });

    it("should notify subscribers", () => {
      const callback = vi.fn();
      const ue: UserEquipment = {
        id: 1,
        isManual: false,
        isManualMobility: false,
        isIndoorMobility: false,
        radiatedPower: 20,
        height: 1.5,
        mechTilt: 0,
        panel: [0],
        positions: [],
        waypoints: [],
      };

      manager.add(ue);
      manager.subscribe(callback);
      manager.remove(1);

      expect(callback).toHaveBeenCalled();
    });
  });

  describe("update", () => {
    it("should update a user equipment", () => {
      const ue: UserEquipment = {
        id: 1,
        isManual: false,
        isManualMobility: false,
        isIndoorMobility: false,
        radiatedPower: 20,
        height: 1.5,
        mechTilt: 0,
        panel: [0],
        positions: [],
        waypoints: [],
      };

      manager.add(ue);
      manager.update(1, { height: 2.0, radiatedPower: 30 });

      const updated = manager.get(1);
      expect(updated?.height).toBe(2.0);
      expect(updated?.radiatedPower).toBe(30);
    });

    it("should not update non-existent user equipment", () => {
      const callback = vi.fn();
      manager.subscribe(callback);

      manager.update(999, { height: 2.0 });

      expect(callback).not.toHaveBeenCalled();
    });
  });

  describe("waypoint edits", () => {
    const waypoint = (id: number, lon: number): Waypoint => ({
      id,
      position: {
        cartographic: { longitude: lon, latitude: 0, height: 0 } as any,
        terrainHeight: 10,
      },
      speed: 1.5,
      stop: 0,
      azimuth_offset: 0,
      arrival_time: -1,
    });
    const simulated = (): UserEquipment => ({
      id: 1,
      isManual: true,
      isManualMobility: false,
      isIndoorMobility: false,
      radiatedPower: 20,
      height: 1.5,
      mechTilt: 0,
      panel: [0],
      positions: [
        {
          timeIdx: 0,
          position: {
            cartographic: { longitude: 0, latitude: 0, height: 10 } as any,
            terrainHeight: 0,
          },
        },
      ],
      waypoints: [waypoint(0, 0)],
    });

    it("adding a waypoint drops the simulated route and makes mobility manual", () => {
      manager.add(simulated());

      manager.addWaypoint(1, waypoint(1, 0.001));

      const ue = manager.get(1)!;
      expect(ue.waypoints).toHaveLength(2);
      expect(ue.positions).toEqual([]);
      expect(ue.isManualMobility).toBe(true);
    });

    it("replacing the waypoints drops the simulated route", () => {
      manager.add(simulated());

      manager.setWaypoints(1, [waypoint(0, 0), waypoint(1, 0.001)]);

      expect(manager.get(1)!.positions).toEqual([]);
      expect(manager.get(1)!.isManualMobility).toBe(true);
    });

    it("editing a waypoint drops the simulated route", () => {
      manager.add(simulated());

      manager.updateWaypoint(1, 0, { speed: 3 });

      const ue = manager.get(1)!;
      expect(ue.waypoints[0].speed).toBe(3);
      expect(ue.positions).toEqual([]);
    });

    it("removing the last waypoint leaves a UE whose mobility is not manual", () => {
      manager.add(simulated());

      manager.removeWaypoint(1, 0);

      const ue = manager.get(1)!;
      expect(ue.waypoints).toEqual([]);
      expect(ue.isManualMobility).toBe(false);
    });

    it("leaves a procedural UE's generated route and status alone", () => {
      const procedural = { ...simulated(), isManual: false };
      manager.add(procedural);
      const callback = vi.fn();
      manager.subscribe(callback);

      manager.addWaypoint(1, waypoint(1, 0.001));
      manager.setWaypoints(1, [waypoint(0, 0.5)]);
      manager.updateWaypoint(1, 0, { speed: 3 });
      manager.removeWaypoint(1, 0);

      expect(manager.get(1)).toBe(procedural);
      expect(callback).not.toHaveBeenCalled();
    });

    it("a plain update keeps the route (used by the move gizmo)", () => {
      manager.add(simulated());
      const moved = simulated().positions;

      manager.update(1, { positions: moved, waypoints: [waypoint(0, 0.5)] });

      expect(manager.get(1)!.positions).toBe(moved);
      expect(manager.get(1)!.waypoints[0].position.cartographic.longitude).toBe(
        0.5,
      );
    });
  });

  describe("setAll", () => {
    it("should replace all user equipments", () => {
      const ue1: UserEquipment = {
        id: 1,
        isManual: false,
        isManualMobility: false,
        isIndoorMobility: false,
        radiatedPower: 20,
        height: 1.5,
        mechTilt: 0,
        panel: [0],
        positions: [],
        waypoints: [],
      };

      const ue2: UserEquipment = { ...ue1, id: 2 };

      manager.add(ue1);

      const newMap = new Map<number, UserEquipment>();
      newMap.set(2, ue2);

      manager.setAll(newMap);

      expect(manager.getAll().size).toBe(1);
      expect(manager.get(1)).toBeUndefined();
      expect(manager.get(2)).toEqual(ue2);
    });
  });

  describe("clear", () => {
    it("should clear all user equipments", () => {
      const ue: UserEquipment = {
        id: 1,
        isManual: false,
        isManualMobility: false,
        isIndoorMobility: false,
        radiatedPower: 20,
        height: 1.5,
        mechTilt: 0,
        panel: [0],
        positions: [],
        waypoints: [],
      };

      manager.add(ue);
      manager.clear();

      expect(manager.getAll().size).toBe(0);
    });
  });

  describe("subscribe", () => {
    it("should return unsubscribe function", () => {
      const callback = vi.fn();
      const unsubscribe = manager.subscribe(callback);

      manager.clear();
      expect(callback).toHaveBeenCalledTimes(1);

      unsubscribe();
      manager.clear();

      // Should not be called again after unsubscribe
      expect(callback).toHaveBeenCalledTimes(1);
    });
  });

  describe("load", () => {
    it("should load user equipments from database", async () => {
      const { fetchFromDataSource } = await import("./dataLoader");

      vi.mocked(fetchFromDataSource).mockResolvedValue({
        data: [
          {
            id: 1,
            is_manual: false,
            is_manual_mobility: false,
            is_indoor_mobility: false,
            radiated_power: 20,
            height: 1.5,
            mech_tilt: 0,
            panel: ["panel_01"],
            batch_indices: [0],
            route_positions: [[[100, 200, 300]]],
          },
        ],
        rows: 1,
      });

      await manager.load("test_db");

      expect(manager.getAll().size).toBe(1);
      expect(manager.get(1)).toBeDefined();
      expect(manager.get(1)?.positions[0].position.cartographic.height).toBe(3);
      expect(manager.get(1)?.positions[0].position.terrainHeight).toBe(0);
    });

    it("should handle query errors", async () => {
      const { fetchFromDataSource } = await import("./dataLoader");
      const consoleErrorSpy = vi
        .spyOn(console, "error")
        .mockImplementation(() => {});

      vi.mocked(fetchFromDataSource).mockResolvedValue({
        data: [],
        rows: 0,
        error: "Query failed",
      });

      await manager.load("test_db");

      expect(consoleErrorSpy).toHaveBeenCalled();
      consoleErrorSpy.mockRestore();
    });

    it("should handle empty results", async () => {
      const { fetchFromDataSource } = await import("./dataLoader");

      vi.mocked(fetchFromDataSource).mockResolvedValue({
        data: [],
        rows: 0,
      });

      await manager.load("test_db");

      expect(manager.getAll().size).toBe(0);
    });

    it("should handle exceptions", async () => {
      const { fetchFromDataSource } = await import("./dataLoader");
      const consoleErrorSpy = vi
        .spyOn(console, "error")
        .mockImplementation(() => {});

      vi.mocked(fetchFromDataSource).mockRejectedValue(
        new Error("Network error"),
      );

      await manager.load("test_db");

      expect(consoleErrorSpy).toHaveBeenCalled();
      consoleErrorSpy.mockRestore();
    });
  });

  describe("Singleton instance", () => {
    it("should export a singleton instance", async () => {
      const { userEquipmentManager } = await import("./userEquipmentManager");

      expect(userEquipmentManager).toBeInstanceOf(UserEquipmentManager);
    });
  });
});
