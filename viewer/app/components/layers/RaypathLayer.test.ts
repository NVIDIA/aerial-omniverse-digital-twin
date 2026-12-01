/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, it, expect, beforeEach, vi } from "vitest";

const mocks = vi.hoisted(() => {
  const ray = (time_idx: number, ue_id: number) => ({
    time_idx,
    ru_id: 1,
    ue_id,
    points: [
      [0.1, 0.2, 10],
      [0.3, 0.4, 20],
    ],
    power_dB: -80,
  });
  const raypaths = [ray(0, 1), ray(0, 2), ray(1, 1)];

  const tickListeners: Array<(clock: unknown) => void> = [];
  const added: unknown[] = [];
  const viewer = {
    terrainProvider: null,
    clock: {
      currentTime: { dayNumber: 1, secondsOfDay: 0 },
      onTick: {
        addEventListener: vi.fn((cb: (clock: unknown) => void) => {
          tickListeners.push(cb);
          return () => {};
        }),
      },
    },
    scene: {
      requestRender: vi.fn(),
      primitives: {
        add: vi.fn((p: unknown) => {
          added.push(p);
          return p;
        }),
        remove: vi.fn(() => true),
        isDestroyed: vi.fn(() => false),
      },
    },
  };

  return {
    added,
    raypaths,
    tickListeners,
    viewer,
    getState: vi.fn(() => ({
      cesiumViewer: viewer,
      rayPathsVisible: true,
      scenarioParams: {
        maxDynamicRangeDB: 50,
      },
    })),
    storeSubscribe: vi.fn(() => vi.fn()),
    raypathSubscribe: vi.fn(() => vi.fn()),
    raypathSubscribeToFilters: vi.fn(() => vi.fn()),
    isRuEnabled: vi.fn(() => true),
    isUeEnabled: vi.fn(() => true),
  };
});

// The few Cesium pieces the layer uses; the global mock lacks primitives.
vi.mock("cesium", () => {
  class PolylineCollection {
    show = true;
    private items: Array<{ show: boolean }> = [];
    add(options: object) {
      const polyline = { show: true, ...options };
      this.items.push(polyline);
      return polyline;
    }
    get(i: number) {
      return this.items[i];
    }
    get length() {
      return this.items.length;
    }
    isDestroyed() {
      return false;
    }
    destroy() {}
  }
  return {
    PolylineCollection,
    Material: { fromType: vi.fn((type: string) => ({ type })) },
    Color: class {},
    Cartesian3: { fromRadians: vi.fn(() => ({})) },
    JulianDate: {
      secondsDifference: (
        a: { dayNumber: number; secondsOfDay: number },
        b: { dayNumber: number; secondsOfDay: number },
      ) =>
        (a.dayNumber - b.dayNumber) * 86400 + a.secondsOfDay - b.secondsOfDay,
    },
  };
});

vi.mock("@/store/viewerStore", () => ({
  useViewerStore: {
    getState: mocks.getState,
    subscribe: mocks.storeSubscribe,
  },
}));

vi.mock("~/managers/raypathManager", () => ({
  raypathManager: {
    getAll: vi.fn(() => mocks.raypaths),
    subscribe: mocks.raypathSubscribe,
    subscribeToFilters: mocks.raypathSubscribeToFilters,
    isRuEnabled: mocks.isRuEnabled,
    isUeEnabled: mocks.isUeEnabled,
  },
}));

vi.mock("@/services/cesium", () => ({
  canSampleTerrain: vi.fn(() => false),
  localToCartographicBatched: vi.fn((points: number[][]) =>
    points.map(([longitude, latitude, height]) => ({
      longitude,
      latitude,
      height,
    })),
  ),
}));

vi.mock("@/services/visualization", () => ({
  getViridisColor: vi.fn(() => [68, 1, 84]),
}));

vi.mock("@/constants", () => ({
  TIMELINE_CONFIG: {
    baseTime: {
      dayNumber: 1,
      secondsOfDay: 0,
    },
    timeStep: 1,
  },
}));

describe("RaypathLayer", () => {
  beforeEach(async () => {
    vi.clearAllMocks();
    // The viewer's runtime Cesium (the CDN build) is what the layer uses.
    (window as any).Cesium = await import("cesium");
    mocks.viewer.clock.currentTime = { dayNumber: 1, secondsOfDay: 0 };
    // The layer is a singleton: start each test with nothing built.
    const { raypathLayer } = await import("./RaypathLayer");
    raypathLayer.clear();
    mocks.added.length = 0;
    vi.mocked(mocks.viewer.scene.primitives.remove).mockClear();
  });

  it("builds and shows only the current time step's rays", async () => {
    const { raypathLayer } = await import("./RaypathLayer");

    await raypathLayer.visualize();

    expect(mocks.added).toHaveLength(1);
    const collection = mocks.added[0] as {
      length: number;
      show: boolean;
    };
    expect(collection.length).toBe(2);
    expect(collection.show).toBe(true);
  });

  it("switches time steps on clock ticks and reuses built ones", async () => {
    const { raypathLayer } = await import("./RaypathLayer");
    await raypathLayer.visualize();
    const tick = mocks.tickListeners[mocks.tickListeners.length - 1];
    const step0 = mocks.added[0] as { show: boolean };

    tick({ currentTime: { dayNumber: 1, secondsOfDay: 1 } });
    expect(mocks.added).toHaveLength(2);
    const step1 = mocks.added[1] as { length: number; show: boolean };
    expect(step1.length).toBe(1);
    expect(step1.show).toBe(true);
    expect(step0.show).toBe(false);

    tick({ currentTime: { dayNumber: 1, secondsOfDay: 0.5 } });
    expect(mocks.added).toHaveLength(2);
    expect(step0.show).toBe(true);
    expect(step1.show).toBe(false);
  });

  it("hides the rays of disabled UEs", async () => {
    mocks.isUeEnabled.mockImplementation(((ueId: number) => ueId !== 2) as any);
    const { raypathLayer } = await import("./RaypathLayer");

    await raypathLayer.visualize();

    const collection = mocks.added[0] as {
      get: (i: number) => { show: boolean };
    };
    expect(collection.get(0).show).toBe(true);
    expect(collection.get(1).show).toBe(false);
    mocks.isUeEnabled.mockImplementation(() => true);
  });

  it("keeps a built time step when new rays only add other time steps", async () => {
    const { raypathManager } = await import("~/managers/raypathManager");
    const { raypathLayer } = await import("./RaypathLayer");
    await raypathLayer.visualize();
    const step0 = mocks.added[0] as { show: boolean };

    const later = {
      ...mocks.raypaths[2],
      time_idx: 2,
    };
    vi.mocked(raypathManager.getAll).mockReturnValueOnce([
      ...mocks.raypaths,
      later,
    ]);
    await raypathLayer.visualize();

    expect(mocks.added).toHaveLength(1);
    expect(mocks.viewer.scene.primitives.remove).not.toHaveBeenCalled();
    expect(step0.show).toBe(true);
  });

  it("rebuilds the shown time step when its rays change", async () => {
    const { raypathManager } = await import("~/managers/raypathManager");
    const { raypathLayer } = await import("./RaypathLayer");
    await raypathLayer.visualize();
    const step0 = mocks.added[0];

    vi.mocked(raypathManager.getAll).mockReturnValueOnce(
      mocks.raypaths.slice(1),
    );
    await raypathLayer.visualize();

    expect(mocks.viewer.scene.primitives.remove).toHaveBeenCalledWith(step0);
    expect(mocks.added).toHaveLength(2);
    expect((mocks.added[1] as { length: number }).length).toBe(1);
  });

  it("forgets the rays on clear, so a later tick draws nothing stale", async () => {
    const { raypathLayer } = await import("./RaypathLayer");
    await raypathLayer.visualize();
    const tick = mocks.tickListeners[mocks.tickListeners.length - 1];

    raypathLayer.clear();
    mocks.added.length = 0;
    tick({ currentTime: { dayNumber: 1, secondsOfDay: 1 } });

    expect(mocks.added).toHaveLength(0);
  });

  it("builds primitives with the viewer's runtime Cesium, not the bundled one", async () => {
    const bundled = await import("cesium");
    class RuntimePolylineCollection
      extends (bundled as any).PolylineCollection {}
    (window as any).Cesium = {
      ...bundled,
      PolylineCollection: RuntimePolylineCollection,
    };
    const { raypathLayer } = await import("./RaypathLayer");

    await raypathLayer.visualize();

    expect(mocks.added[0]).toBeInstanceOf(RuntimePolylineCollection);
  });
});
