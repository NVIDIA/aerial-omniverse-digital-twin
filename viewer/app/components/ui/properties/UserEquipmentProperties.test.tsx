/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Unit tests for UserEquipmentProperties altitude fields
 */
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import * as Cesium from "cesium";
import { UserEquipmentProperties } from "./UserEquipmentProperties";
import { useUserEquipments } from "@/hooks/entities";
import { getEntityIdByType } from "@/services/cesium";
import { useGroundHeights } from "./useGroundHeights";
import { userEquipmentManager } from "~/managers/userEquipmentManager";

const mockGetWaypoints = vi.hoisted(() => vi.fn());
const mockUpdateWaypoint = vi.hoisted(() => vi.fn());

vi.mock("../../../store/viewerStore", () => ({
  useViewerStore: () => ({
    selectedObject: { id: "ue-1" },
    setSelectedObject: vi.fn(),
    zoomTo: vi.fn(),
    startEditingWaypoints: vi.fn(),
    waypointEditingId: null,
    commitWaypoints: vi.fn(),
    cancelWaypoints: vi.fn(),
  }),
}));

vi.mock("@/hooks/entities", () => ({
  useUserEquipments: vi.fn(() => new Map()),
  usePanels: vi.fn(() => new Map()),
}));

vi.mock("@/services/cesium", () => ({
  getEntityIdByType: vi.fn(() => null),
}));

vi.mock("~/managers/userEquipmentManager", () => ({
  userEquipmentManager: {
    getWaypoints: mockGetWaypoints,
    updateWaypoint: mockUpdateWaypoint,
    update: vi.fn(),
    remove: vi.fn(),
    removeWaypoint: vi.fn(),
  },
}));

vi.mock("./useGroundHeights", () => ({
  useGroundHeights: vi.fn(),
}));

const LON = Cesium.Math.toRadians(10);
const LAT = Cesium.Math.toRadians(20);

// Offset 1.5 m on a 60 m base: 61.5 m above the ellipsoid.
const position = {
  cartographic: new Cesium.Cartographic(LON, LAT, 1.5),
  terrainHeight: 60,
};

function makeUE() {
  return {
    id: 1,
    isManual: true,
    isManualMobility: false,
    isIndoorMobility: false,
    panel: [],
    radiatedPower: 20,
    mechTilt: 0,
    height: 1.5,
    positions: [{ timeIdx: 0, position }],
    waypoints: [],
  };
}

describe("UserEquipmentProperties altitude fields", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(getEntityIdByType).mockReturnValue(1);
    vi.mocked(useUserEquipments).mockReturnValue(
      new Map([[1, makeUE()]]) as any,
    );
    mockGetWaypoints.mockReturnValue([
      {
        id: 7,
        // Offset 2 m on a 70 m base: 72 m above the ellipsoid.
        position: {
          cartographic: new Cesium.Cartographic(LON, LAT, 2),
          terrainHeight: 70,
        },
        speed: 1,
        stop: 0,
        azimuth_offset: 0,
      },
    ]);
  });

  it("shows height above the ellipsoid and above the sampled terrain", () => {
    vi.mocked(useGroundHeights).mockReturnValue(() => 58);
    render(<UserEquipmentProperties />);

    const ellipsoidLabels = screen.getAllByText(
      "Alt above WGS84 ellipsoid [m]",
    );
    expect(ellipsoidLabels).toHaveLength(2);
    expect(screen.getAllByText("Alt above terrain [m]")).toHaveLength(2);

    // First position: editable ellipsoid value, read-only above-terrain value.
    expect(screen.getAllByDisplayValue("61.50").length).toBeGreaterThan(0);
    // 61.5 − 58 in the panel and the route table.
    expect(screen.getAllByText("3.50")).toHaveLength(2);
    // Waypoint: 72 above the ellipsoid, 72 − 58 above terrain.
    expect(screen.getByDisplayValue("72.00")).toBeInTheDocument();
    expect(screen.getByText("14.00")).toBeInTheDocument();

    // Route table shows the ellipsoid height, not the offset alone.
    expect(screen.getByText("Alt ellipsoid (m)")).toBeInTheDocument();
    expect(screen.getByText("Alt terrain (m)")).toBeInTheDocument();
    expect(screen.getByText("61.50")).toBeInTheDocument();
  });

  it("shows a dash while the terrain height is unknown", () => {
    vi.mocked(useGroundHeights).mockReturnValue(() => undefined);
    render(<UserEquipmentProperties />);

    // First position, waypoint and route row.
    expect(screen.getAllByText("—")).toHaveLength(3);
  });

  it("looks up ground for the first position, waypoints and visible rows", () => {
    vi.mocked(useGroundHeights).mockReturnValue(() => undefined);
    render(<UserEquipmentProperties />);

    // Positions are loaded in an effect, so the last render has them all.
    const points = vi.mocked(useGroundHeights).mock.lastCall![0];
    expect(points).toHaveLength(3);
    for (const p of points) {
      expect(p.lon).toBeCloseTo(LON);
      expect(p.lat).toBeCloseTo(LAT);
    }
  });

  it("waypoint edit keeps the offset and moves the base", () => {
    vi.mocked(useGroundHeights).mockReturnValue(() => undefined);
    render(<UserEquipmentProperties />);

    const input = screen.getByDisplayValue("72.00");
    fireEvent.change(input, { target: { value: "80" } });
    fireEvent.blur(input);

    expect(mockUpdateWaypoint).toHaveBeenCalledTimes(1);
    const [ueId, index, update] = mockUpdateWaypoint.mock.calls[0];
    expect(ueId).toBe(1);
    expect(index).toBe(0);
    expect(update.position.cartographic.height).toBe(2);
    expect(update.position.terrainHeight).toBe(78);
  });

  it("shows a procedural UE's waypoints read-only", () => {
    vi.mocked(useGroundHeights).mockReturnValue(() => undefined);
    vi.mocked(useUserEquipments).mockReturnValue(
      new Map([[1, { ...makeUE(), isManual: false }]]) as any,
    );
    render(<UserEquipmentProperties />);

    expect(screen.queryByRole("button", { name: "Edit" })).toBeNull();
    expect(screen.queryByTitle("Remove waypoint")).toBeNull();
    expect(screen.getByText("Read-only")).toBeInTheDocument();
    const input = screen.getByDisplayValue("72.00");
    expect(input).toBeDisabled();
    // Start position and waypoint fields alike.
    const fields = [
      "Lat [°]",
      "Lon [°]",
      "Alt above WGS84 ellipsoid [m]",
    ].flatMap((label) =>
      screen
        .getAllByText(label)
        .map((el) => el.parentElement!.querySelector("input"))
        .filter((el) => el != null),
    );
    expect(fields.length).toBeGreaterThanOrEqual(3);
    for (const field of fields) expect(field).toBeDisabled();
  });

  it("lets a manual UE's waypoints be edited", () => {
    vi.mocked(useGroundHeights).mockReturnValue(() => undefined);
    render(<UserEquipmentProperties />);

    expect(screen.getByRole("button", { name: "Edit" })).toBeInTheDocument();
    expect(screen.getByTitle("Remove waypoint")).toBeInTheDocument();
    expect(screen.getByDisplayValue("72.00")).not.toBeDisabled();
  });

  it.each([
    ["26.1", 26.1],
    ["0", 0],
    ["60", 60],
  ])("saves in-range UE power %s", (typed, expected) => {
    vi.mocked(useGroundHeights).mockReturnValue(() => undefined);
    render(<UserEquipmentProperties />);
    const input = screen
      .getByText("Radiated Power [dBm]")
      .parentElement!.querySelector("input")!;

    fireEvent.change(input, { target: { value: typed } });

    expect(userEquipmentManager.update).toHaveBeenCalledWith(1, {
      radiatedPower: expected,
    });
  });

  it.each(["61", "-500", ""])(
    "flags invalid UE power %j without saving",
    (typed) => {
      vi.mocked(useGroundHeights).mockReturnValue(() => undefined);
      render(<UserEquipmentProperties />);
      const input = screen
        .getByText("Radiated Power [dBm]")
        .parentElement!.querySelector("input")!;

      fireEvent.change(input, { target: { value: typed } });

      expect(userEquipmentManager.update).not.toHaveBeenCalled();
      expect(
        screen.getByText("Valid range: number from -20 to 60"),
      ).toBeInTheDocument();
    },
  );
});
