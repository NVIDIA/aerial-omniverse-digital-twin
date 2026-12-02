/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

export const GLOBAL_RAY_BUDGET = 800;
/** Default share of the database's rays loaded and drawn, in percent. */
export const DEFAULT_RAY_DISPLAY_PERCENT = 10;
/**
 * Rows one ray query may return: the Iceberg route materializes every row in
 * memory (NVBug 6861526). Matches the route's MAX_UNBOUNDED_ROWS.
 */
export const MAX_ROWS_PER_RAY_QUERY = 100_000;
/** Time steps per ray query when loading a run in chunks. */
export const RAY_LOAD_CHUNK_TIMESTEPS = 16;

export interface RayBudgetCandidate {
  ue_id: number;
  time_idx: number;
  power_dB: number;
}

/**
 * Every ray, in the order a budget picks them: the strongest ray of each
 * (UE, time step) first, round-robin over UEs then time steps, then the
 * second strongest of each, and so on. Any prefix is a good spread.
 */
export function orderRaysByPriority<T extends RayBudgetCandidate>(
  rays: T[],
): T[] {
  const groups = new Map<string, T[]>();
  for (const ray of rays) {
    const key = `${ray.ue_id}\0${ray.time_idx}`;
    const list = groups.get(key);
    if (list) list.push(ray);
    else groups.set(key, [ray]);
  }
  const rank = new Map<T, number>();
  for (const list of groups.values()) {
    list.sort((a, b) => b.power_dB - a.power_dB);
    list.forEach((ray, i) => rank.set(ray, i));
  }
  return [...rays].sort(
    (a, b) =>
      rank.get(a)! - rank.get(b)! ||
      a.ue_id - b.ue_id ||
      a.time_idx - b.time_idx,
  );
}

/** Limits on the rays kept when a database's rays are loaded. */
export interface RayLimits {
  /** Keep every Nth time step; 1 keeps them all. */
  raysSparsity: number;
  /** Most rays per (RU, UE, time step), strongest first; 0 for no cap. */
  maxVisibleRayPaths: number;
}

/** The time steps `raysSparsity` keeps: every Nth of them, ascending. */
export function sparseTimeSteps(
  timeIdxs: Iterable<number>,
  raysSparsity: number,
): Set<number> {
  const sorted = [...new Set(timeIdxs)].sort((a, b) => a - b);
  return new Set(
    raysSparsity > 1 ? sorted.filter((_, i) => i % raysSparsity === 0) : sorted,
  );
}

/**
 * The rays `limits` keep. `keptTimes` are the time steps sparsity keeps;
 * without it they are picked from the rays' own time steps. Each
 * (RU, UE, time step) keeps its strongest rays, so applying this to separate
 * time-step ranges gives the same rays as applying it to all of them.
 */
export function applyRayLimits<
  T extends RayBudgetCandidate & { ru_id: number },
>(rays: T[], limits: RayLimits, keptTimes?: Set<number>): T[] {
  let kept = rays;
  if (limits.raysSparsity > 1) {
    const times =
      keptTimes ??
      sparseTimeSteps(
        rays.map((r) => r.time_idx),
        limits.raysSparsity,
      );
    kept = kept.filter((r) => times.has(r.time_idx));
  }
  if (limits.maxVisibleRayPaths > 0) {
    const counts = new Map<string, number>();
    kept = orderRaysByPriority(kept).filter((r) => {
      const key = `${r.ru_id}-${r.ue_id}-${r.time_idx}`;
      const count = counts.get(key) ?? 0;
      if (count >= limits.maxVisibleRayPaths) return false;
      counts.set(key, count + 1);
      return true;
    });
  }
  return kept;
}

/** Highest-power per (ue, time), round-robin UEs→timesteps up to `budget`. */
export function selectRaysForBudget<T extends RayBudgetCandidate>(
  rays: T[],
  budget: number = GLOBAL_RAY_BUDGET,
): T[] {
  if (!(budget > 0) || rays.length === 0) return [];
  if (rays.length <= budget) return rays;
  return orderRaysByPriority(rays).slice(0, Math.floor(budget));
}
