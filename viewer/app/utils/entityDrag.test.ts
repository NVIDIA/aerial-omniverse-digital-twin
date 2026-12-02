/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, expect, it } from "vitest";
import * as Cesium from "cesium";
import type { Position, RadioUnit, UserEquipment } from "@/types";
import {
  RADIO_UNIT_MIN_HEIGHT_M,
  cartographicDelta,
  isZeroDelta,
  storedBaseHeight,
  translatePosition,
  translateRadioUnit,
  translateUserEquipment,
  userEquipmentAnchor,
} from "./entityDrag";

const LON = Cesium.Math.toRadians(10);
const LAT = Cesium.Math.toRadians(20);

function position(
  lon: number,
  lat: number,
  offset: number,
  terrain: number,
): Position {
  return {
    cartographic: new Cesium.Cartographic(lon, lat, offset),
    terrainHeight: terrain,
  };
}

describe("cartographicDelta", () => {
  const from = new Cesium.Cartographic(LON, LAT, 100);
  const to = new Cesium.Cartographic(LON + 1e-5, LAT + 2e-5, 103);

  it("keeps every component for a free drag", () => {
    const d = cartographicDelta(from, to);
    expect(d.dLon).toBeCloseTo(1e-5, 12);
    expect(d.dLat).toBeCloseTo(2e-5, 12);
    expect(d.dHeight).toBeCloseTo(3, 9);
  });

  it("locks a horizontal axis move to lon/lat", () => {
    for (const axis of ["x", "y"] as const) {
      const d = cartographicDelta(from, to, axis);
      expect(d.dLon).toBeCloseTo(1e-5, 12);
      expect(d.dLat).toBeCloseTo(2e-5, 12);
      expect(d.dHeight).toBe(0);
    }
  });

  it("locks a vertical axis move to height", () => {
    const d = cartographicDelta(from, to, "z");
    expect(d.dLon).toBe(0);
    expect(d.dLat).toBe(0);
    expect(d.dHeight).toBeCloseTo(3, 9);
  });

  it("treats sub-micrometre height residue as no change", () => {
    // Moving along a local East/North axis leaves the point a hair above the
    // ellipsoid (chord vs. arc); that must not register as a height change.
    const nearly = new Cesium.Cartographic(LON, LAT, 100 + 1e-9);
    expect(isZeroDelta(cartographicDelta(from, nearly))).toBe(true);
  });
});

describe("translatePosition", () => {
  const p = position(LON, LAT, 2, 60);
  const delta = { dLon: 1e-5, dLat: -1e-5, dHeight: 5 };

  it("moves the offset for an explicit vertical move", () => {
    const t = translatePosition(p, delta, "offset");
    expect(t.cartographic.longitude).toBeCloseTo(LON + 1e-5, 12);
    expect(t.cartographic.latitude).toBeCloseTo(LAT - 1e-5, 12);
    expect(t.cartographic.height).toBe(7);
    expect(t.terrainHeight).toBe(60);
  });

  it("moves the terrain and keeps the offset for a surface move", () => {
    const t = translatePosition(p, delta, "terrain");
    expect(t.cartographic.height).toBe(2);
    expect(t.terrainHeight).toBe(65);
    expect(storedBaseHeight(t)).toBe(67);
  });

  it("drops pending terrain / roof sampling flags", () => {
    const flagged: Position = {
      ...p,
      needsTerrainSample: true,
      needsRoofSample: true,
    };
    const t = translatePosition(flagged, delta, "offset");
    expect(t.needsTerrainSample).toBeUndefined();
    expect(t.needsRoofSample).toBeUndefined();
  });

  it("does not mutate the input", () => {
    translatePosition(p, delta, "offset");
    expect(p.cartographic.height).toBe(2);
    expect(p.terrainHeight).toBe(60);
  });
});

function makeRU(overrides: Partial<RadioUnit> = {}): RadioUnit {
  return {
    id: 1,
    position: position(LON, LAT, 0, 60),
    orientation: new Cesium.HeadingPitchRoll(0, 0, 0),
    cellId: 1,
    enableRays: true,
    fftSize: 4096,
    subcarrierSpacingKHz: 30,
    height: 2.5,
    mechAzimuth: 0,
    mechTilt: 0,
    panelType: "panel_01",
    radiatedPower: 43,
    ...overrides,
  };
}

describe("translateRadioUnit", () => {
  it("moves the mount point in lon/lat for a horizontal move", () => {
    const ru = makeRU();
    for (const axis of ["x", "y"] as const) {
      const t = translateRadioUnit(
        ru,
        { dLon: 1e-5, dLat: -2e-5, dHeight: 0 },
        axis,
      );
      expect(t.position.cartographic.longitude).toBeCloseTo(LON + 1e-5, 12);
      expect(t.position.cartographic.latitude).toBeCloseTo(LAT - 2e-5, 12);
      expect(t.position.cartographic.height).toBe(0);
      expect(t.position.terrainHeight).toBe(60);
      expect(t.height).toBe(2.5);
    }
  });

  it("changes the RU height, not the mount point, for a vertical move", () => {
    const ru = makeRU();
    const t = translateRadioUnit(ru, { dLon: 0, dLat: 0, dHeight: 7.5 }, "z");
    expect(t.height).toBe(10);
    expect(t.position).toBe(ru.position);
  });

  it("does not shrink the RU below the minimum height", () => {
    const t = translateRadioUnit(
      makeRU(),
      { dLon: 0, dLat: 0, dHeight: -20 },
      "z",
    );
    expect(t.height).toBe(RADIO_UNIT_MIN_HEIGHT_M);
  });

  it("treats a non-finite height as zero before applying the move", () => {
    const t = translateRadioUnit(
      makeRU({ height: Number.NaN }),
      { dLon: 0, dLat: 0, dHeight: 3 },
      "z",
    );
    expect(t.height).toBe(3);
  });
});

function makeUE(overrides: Partial<UserEquipment> = {}): UserEquipment {
  return {
    id: 1,
    isManual: true,
    isManualMobility: true,
    isIndoorMobility: false,
    radiatedPower: 23,
    height: 1.5,
    mechTilt: 0,
    panel: [0],
    positions: [
      { timeIdx: 0, position: position(LON, LAT, 62, 0) },
      { timeIdx: 1, position: position(LON + 1e-4, LAT, 63, 0) },
    ],
    waypoints: [
      {
        id: 0,
        position: position(LON, LAT, 2, 60),
        speed: 1.5,
        stop: 0,
        azimuth_offset: 0,
        arrival_time: -1,
      },
      {
        id: 1,
        position: position(LON + 1e-4, LAT, 0, 63),
        speed: 1.5,
        stop: 0,
        azimuth_offset: 0,
        arrival_time: -1,
      },
    ],
    ...overrides,
  };
}

describe("userEquipmentAnchor", () => {
  it("uses the route sample at the current time index", () => {
    const ue = makeUE();
    expect(userEquipmentAnchor(ue, 1)).toBe(ue.positions[1].position);
  });

  it("falls back to the first sample when the time index has none", () => {
    const ue = makeUE();
    expect(userEquipmentAnchor(ue, 7)).toBe(ue.positions[0].position);
  });

  it("uses the first waypoint when there is no simulated route", () => {
    const ue = makeUE({ positions: [] });
    expect(userEquipmentAnchor(ue, 0)).toBe(ue.waypoints[0].position);
  });

  it("is undefined for a UE with neither", () => {
    expect(
      userEquipmentAnchor(makeUE({ positions: [], waypoints: [] }), 0),
    ).toBeUndefined();
  });
});

describe("translateUserEquipment", () => {
  it("shifts every waypoint and route sample by the same horizontal delta", () => {
    const ue = makeUE();
    const { positions, waypoints } = translateUserEquipment(
      ue,
      { dLon: 2e-5, dLat: 3e-5, dHeight: 0 },
      "offset",
    );
    expect(positions).toHaveLength(2);
    expect(waypoints).toHaveLength(2);
    for (let i = 0; i < 2; i++) {
      expect(positions[i].position.cartographic.longitude).toBeCloseTo(
        ue.positions[i].position.cartographic.longitude + 2e-5,
        12,
      );
      expect(waypoints[i].position.cartographic.latitude).toBeCloseTo(
        ue.waypoints[i].position.cartographic.latitude + 3e-5,
        12,
      );
      // Heights untouched by a horizontal move.
      expect(positions[i].position.cartographic.height).toBe(
        ue.positions[i].position.cartographic.height,
      );
      expect(waypoints[i].position.cartographic.height).toBe(
        ue.waypoints[i].position.cartographic.height,
      );
      expect(waypoints[i].position.terrainHeight).toBe(
        ue.waypoints[i].position.terrainHeight,
      );
    }
    // Waypoint metadata is preserved.
    expect(waypoints[0].id).toBe(0);
    expect(waypoints[0].speed).toBe(1.5);
  });

  it("raises waypoint offsets and absolute route heights for a vertical move", () => {
    const ue = makeUE();
    const { positions, waypoints } = translateUserEquipment(
      ue,
      { dLon: 0, dLat: 0, dHeight: 4 },
      "offset",
    );
    expect(waypoints[0].position.cartographic.height).toBe(6);
    expect(waypoints[0].position.terrainHeight).toBe(60);
    expect(waypoints[1].position.cartographic.height).toBe(4);
    expect(positions[0].position.cartographic.height).toBe(66);
    expect(positions[1].position.cartographic.height).toBe(67);
  });

  it("does not push a waypoint offset below its ground", () => {
    const ue = makeUE();
    const { positions, waypoints } = translateUserEquipment(
      ue,
      { dLon: 0, dLat: 0, dHeight: -10 },
      "offset",
    );
    // Waypoint 1 is on the ground (offset 0): the whole move is clamped so
    // it stays there, and the route samples follow the clamped move.
    expect(waypoints[1].position.cartographic.height).toBe(0);
    expect(waypoints[0].position.cartographic.height).toBe(2);
    expect(positions[0].position.cartographic.height).toBe(62);
  });

  it("moves the ground under the waypoints for a surface move", () => {
    const ue = makeUE();
    const { positions, waypoints } = translateUserEquipment(
      ue,
      { dLon: 0, dLat: 0, dHeight: 8 },
      "terrain",
    );
    expect(waypoints[0].position.terrainHeight).toBe(68);
    expect(waypoints[0].position.cartographic.height).toBe(2);
    expect(waypoints[1].position.terrainHeight).toBe(71);
    // Route samples are absolute heights.
    expect(positions[0].position.cartographic.height).toBe(70);
    expect(positions[0].position.terrainHeight).toBe(0);
  });

  it("leaves the input UE untouched", () => {
    const ue = makeUE();
    translateUserEquipment(
      ue,
      { dLon: 1e-3, dLat: 1e-3, dHeight: 9 },
      "offset",
    );
    expect(ue.positions[0].position.cartographic.longitude).toBe(LON);
    expect(ue.waypoints[0].position.cartographic.height).toBe(2);
  });
});
