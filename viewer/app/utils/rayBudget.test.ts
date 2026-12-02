/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, it, expect } from "vitest";
import {
  applyRayLimits,
  orderRaysByPriority,
  selectRaysForBudget,
  sparseTimeSteps,
  GLOBAL_RAY_BUDGET,
} from "./rayBudget";

function ray(
  ue_id: number,
  time_idx: number,
  power_dB: number,
  ru_id = 1,
  points: number[][] = [
    [0, 0, 0],
    [1, 1, 1],
  ],
) {
  return { ue_id, time_idx, power_dB, ru_id, points };
}

describe("selectRaysForBudget", () => {
  it("exports an 800-ray global budget", () => {
    expect(GLOBAL_RAY_BUDGET).toBe(800);
  });

  it("returns all rays when under budget", () => {
    const rays = [ray(1, 0, -50), ray(2, 1, -60)];
    expect(selectRaysForBudget(rays, 10)).toEqual(rays);
  });

  it("prefers higher power within the same UE and timestep", () => {
    const rays = [
      ray(1, 0, -90),
      ray(1, 0, -40),
      ray(1, 0, -70),
      ray(1, 1, -80),
      ray(1, 1, -30),
    ];
    const selected = selectRaysForBudget(rays, 2);
    expect(selected).toEqual([ray(1, 0, -40), ray(1, 1, -30)]);
  });

  it("covers every timestep before spending budget on a second ray per group", () => {
    const rays = [];
    for (const ue of [1, 2]) {
      for (const t of [0, 1, 2]) {
        rays.push(ray(ue, t, -100));
        rays.push(ray(ue, t, -10));
      }
    }

    const selected = selectRaysForBudget(rays, 6);
    expect(selected).toHaveLength(6);
    expect(selected.map((r) => [r.ue_id, r.time_idx, r.power_dB])).toEqual([
      [1, 0, -10],
      [1, 1, -10],
      [1, 2, -10],
      [2, 0, -10],
      [2, 1, -10],
      [2, 2, -10],
    ]);

    const times = new Set(selected.map((r) => r.time_idx));
    expect(times).toEqual(new Set([0, 1, 2]));
  });

  it("does not spend the whole budget on early timesteps when UEs×times exceeds budget", () => {
    const rays = [];
    for (const ue of [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) {
      for (const t of [0, 1, 2, 3, 4]) {
        rays.push(ray(ue, t, -50 - ue));
      }
    }

    const selected = selectRaysForBudget(rays, 10);
    expect(selected).toHaveLength(10);

    const times = new Set(selected.map((r) => r.time_idx));
    expect(times.size).toBe(5);
    expect(selected.filter((r) => r.ue_id === 1)).toHaveLength(5);
    expect(selected.filter((r) => r.ue_id === 2)).toHaveLength(5);
  });
});

describe("orderRaysByPriority", () => {
  it("orders every ray as the budget would pick them", () => {
    const rays = [
      { ue_id: 2, time_idx: 0, power_dB: -50 },
      { ue_id: 1, time_idx: 1, power_dB: -20 },
      { ue_id: 1, time_idx: 0, power_dB: -40 },
      { ue_id: 1, time_idx: 0, power_dB: -10 },
    ];

    const ordered = orderRaysByPriority(rays);

    expect(ordered).toEqual([
      { ue_id: 1, time_idx: 0, power_dB: -10 },
      { ue_id: 1, time_idx: 1, power_dB: -20 },
      { ue_id: 2, time_idx: 0, power_dB: -50 },
      { ue_id: 1, time_idx: 0, power_dB: -40 },
    ]);
    expect(selectRaysForBudget(rays, 3)).toEqual(ordered.slice(0, 3));
  });
});

describe("sparseTimeSteps", () => {
  it("keeps every Nth time step, ascending", () => {
    expect([...sparseTimeSteps([5, 0, 1, 2, 3, 4, 3], 2)]).toEqual([0, 2, 4]);
  });

  it("keeps every time step for a sparsity of 1 or less", () => {
    expect([...sparseTimeSteps([2, 1], 1)]).toEqual([1, 2]);
    expect([...sparseTimeSteps([2, 1], 0)]).toEqual([1, 2]);
  });
});

describe("applyRayLimits", () => {
  const rays = [
    ray(1, 0, -30),
    ray(1, 0, -10),
    ray(1, 1, -10),
    ray(1, 2, -20),
    ray(1, 2, -10, 2),
  ];

  it("returns the rays unchanged without limits", () => {
    expect(
      applyRayLimits(rays, { raysSparsity: 1, maxVisibleRayPaths: 0 }),
    ).toBe(rays);
  });

  it("keeps the strongest rays of each RU, UE and time step", () => {
    const kept = applyRayLimits(rays, {
      raysSparsity: 1,
      maxVisibleRayPaths: 1,
    });
    expect(kept).toHaveLength(4);
    expect(kept).not.toContain(rays[0]);
  });

  it("picks sparse time steps from the rays unless given", () => {
    const limits = { raysSparsity: 2, maxVisibleRayPaths: 0 };
    expect(applyRayLimits(rays, limits).map((r) => r.time_idx)).toEqual([
      0, 0, 2, 2,
    ]);
    expect(
      applyRayLimits(rays, limits, new Set([1])).map((r) => r.time_idx),
    ).toEqual([1]);
  });
});
