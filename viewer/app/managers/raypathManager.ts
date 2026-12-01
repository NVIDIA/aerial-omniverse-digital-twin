/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Raypath } from "@/types";
import {
  loadRaypathFilters,
  saveRaypathFilters,
  type RaypathFilterState,
} from "@/store/utils/localStorage";
import { fetchFromDataSource } from "./dataLoader";
import { s3Client } from "@/services/database";
import {
  DEFAULT_RAY_DISPLAY_PERCENT,
  MAX_ROWS_PER_RAY_QUERY,
  RAY_LOAD_CHUNK_TIMESTEPS,
  applyRayLimits,
  orderRaysByPriority,
  sparseTimeSteps,
  type RayLimits,
} from "@/utils/rayBudget";

type Subscriber = (raypaths: Raypath[]) => void;
type FilterSubscriber = (filters: RaypathFilterState) => void;

/**
 * Manager class for raypaths
 * Handles loading raypath data from the database and managing state
 */
class RaypathManager {
  /** The rays drawn: the first `displayPercent` share of the cache. */
  private raypaths: Raypath[] = [];
  /** Every loaded ray, strongest first (see orderRaysByPriority). */
  private cachedRays: Raypath[] = [];
  /** Share (%) of the database's rays the cache holds. */
  private loadedPercent = 0;
  /** Share (%) of the database's rays to draw. */
  private displayPercent = DEFAULT_RAY_DISPLAY_PERCENT;
  private loadGeneration = 0;
  private loadState: RayLoadState = { ...IDLE_LOAD_STATE };
  private subscribers: Set<Subscriber> = new Set();
  private filterSubscribers: Set<FilterSubscriber> = new Set();

  // Filter state
  private filters: RaypathFilterState = {
    enabledRuIds: [],
    enabledUeIds: [],
    allRuEnabled: true,
    allUeEnabled: true,
  };
  private currentDatabase: string = "";

  // Available IDs (populated after loading)
  private availableRuIds: Set<number> = new Set();
  private availableUeIds: Set<number> = new Set();
  /**
   * Subscribe to state changes
   */
  subscribe(callback: Subscriber): () => void {
    this.subscribers.add(callback);
    return () => this.subscribers.delete(callback);
  }

  /**
   * Subscribe to filter changes
   */
  subscribeToFilters(callback: FilterSubscriber): () => void {
    this.filterSubscribers.add(callback);
    return () => this.filterSubscribers.delete(callback);
  }

  /**
   * Notify all subscribers of state change (sends ALL raypaths, not filtered)
   */
  private notify() {
    this.subscribers.forEach((callback) => callback(this.raypaths));
  }

  /**
   * Notify filter subscribers of filter change
   * Creates a new object to ensure React detects the state change
   */
  private notifyFilterChange() {
    const filtersCopy: RaypathFilterState = {
      ...this.filters,
      enabledRuIds: [...this.filters.enabledRuIds],
      enabledUeIds: [...this.filters.enabledUeIds],
    };
    this.filterSubscribers.forEach((callback) => callback(filtersCopy));
  }

  /**
   * Get all raypaths (unfiltered)
   */
  getAllUnfiltered(): Raypath[] {
    return this.raypaths;
  }

  /**
   * Get filtered raypaths based on current filter settings
   */
  getFilteredRaypaths(): Raypath[] {
    return this.raypaths.filter((raypath) => {
      const ruEnabled =
        this.filters.allRuEnabled ||
        this.filters.enabledRuIds.includes(raypath.ru_id);
      const ueEnabled =
        this.filters.allUeEnabled ||
        this.filters.enabledUeIds.includes(raypath.ue_id);
      return ruEnabled && ueEnabled;
    });
  }

  /**
   * Get all raypaths (unfiltered - for rendering all entities)
   */
  getAll(): Raypath[] {
    return this.raypaths;
  }

  /**
   * Get available RU IDs from loaded raypaths
   */
  getAvailableRuIds(): number[] {
    return Array.from(this.availableRuIds).sort((a, b) => a - b);
  }

  /**
   * Get available UE IDs from loaded raypaths
   */
  getAvailableUeIds(): number[] {
    return Array.from(this.availableUeIds).sort((a, b) => a - b);
  }

  /**
   * Get current filter state
   */
  getFilters(): RaypathFilterState {
    return { ...this.filters };
  }

  /**
   * Set RU filter (only notifies filter subscribers, not main subscribers)
   */
  setRuFilter(ruId: number, enabled: boolean): void {
    // If transitioning from "all enabled" to individual selection,
    // first populate enabledRuIds with all available IDs
    if (this.filters.allRuEnabled) {
      this.filters.enabledRuIds = Array.from(this.availableRuIds);
      this.filters.allRuEnabled = false;
    }

    if (enabled) {
      if (!this.filters.enabledRuIds.includes(ruId)) {
        this.filters.enabledRuIds = [...this.filters.enabledRuIds, ruId];
      }
    } else {
      this.filters.enabledRuIds = this.filters.enabledRuIds.filter(
        (id) => id !== ruId,
      );
    }
    this.saveFilters();
    this.notifyFilterChange();
  }

  /**
   * Set UE filter (only notifies filter subscribers, not main subscribers)
   */
  setUeFilter(ueId: number, enabled: boolean): void {
    // If transitioning from "all enabled" to individual selection,
    // first populate enabledUeIds with all available IDs
    if (this.filters.allUeEnabled) {
      this.filters.enabledUeIds = Array.from(this.availableUeIds);
      this.filters.allUeEnabled = false;
    }

    if (enabled) {
      if (!this.filters.enabledUeIds.includes(ueId)) {
        this.filters.enabledUeIds = [...this.filters.enabledUeIds, ueId];
      }
    } else {
      this.filters.enabledUeIds = this.filters.enabledUeIds.filter(
        (id) => id !== ueId,
      );
    }
    this.saveFilters();
    this.notifyFilterChange();
  }

  /**
   * Toggle all RUs enabled/disabled (only notifies filter subscribers)
   */
  setAllRuEnabled(enabled: boolean): void {
    this.filters.allRuEnabled = enabled;
    if (enabled) {
      // When enabling all, populate with all available IDs
      this.filters.enabledRuIds = Array.from(this.availableRuIds);
    } else {
      this.filters.enabledRuIds = [];
    }
    this.saveFilters();
    this.notifyFilterChange();
  }

  /**
   * Toggle all UEs enabled/disabled (only notifies filter subscribers)
   */
  setAllUeEnabled(enabled: boolean): void {
    this.filters.allUeEnabled = enabled;
    if (enabled) {
      // When enabling all, populate with all available IDs
      this.filters.enabledUeIds = Array.from(this.availableUeIds);
    } else {
      this.filters.enabledUeIds = [];
    }
    this.saveFilters();
    this.notifyFilterChange();
  }

  /**
   * Check if a specific RU is enabled
   */
  isRuEnabled(ruId: number): boolean {
    return (
      this.filters.allRuEnabled || this.filters.enabledRuIds.includes(ruId)
    );
  }

  /**
   * Check if a specific UE is enabled
   */
  isUeEnabled(ueId: number): boolean {
    return (
      this.filters.allUeEnabled || this.filters.enabledUeIds.includes(ueId)
    );
  }

  /**
   * Save filters to localStorage (uses stable key even when database is empty)
   */
  private saveFilters(): void {
    saveRaypathFilters(this.currentDatabase, this.filters);
  }

  /**
   * Load filters from localStorage for current database
   */
  private loadFilters(): void {
    const savedFilters = loadRaypathFilters(this.currentDatabase);
    if (savedFilters) {
      this.filters = {
        ...savedFilters,
        enabledRuIds: [...savedFilters.enabledRuIds],
        enabledUeIds: [...savedFilters.enabledUeIds],
      };
    } else {
      // Default: all enabled
      this.filters = {
        enabledRuIds: Array.from(this.availableRuIds),
        enabledUeIds: Array.from(this.availableUeIds),
        allRuEnabled: true,
        allUeEnabled: true,
      };
    }
    this.notifyFilterChange();
  }

  /**
   * Replace the cached rays. They hold `loadedPercent` of the database's
   * rays; the drawn share follows the display percentage.
   */
  setAll(
    raypaths: Raypath[],
    loadedPercent: number = this.loadedPercent,
  ): void {
    this.cachedRays = orderRaysByPriority(raypaths);
    this.loadedPercent = loadedPercent;
    this.publish();
  }

  /** Every cached ray, strongest first (not only the drawn share). */
  getCached(): Raypath[] {
    return this.cachedRays;
  }

  /** Share (%) of the database's rays held in memory; 0 before a load. */
  getLoadedPercent(): number {
    return this.loadedPercent;
  }

  /**
   * Draw `percent` of the database's rays from the cache, without reloading.
   * Above the loaded share, everything loaded is drawn; the caller offers a
   * reload for the rest.
   */
  setDisplayPercent(percent: number): void {
    const next = sanitizePercent(percent);
    if (next === this.displayPercent) return;
    this.displayPercent = next;
    this.publish();
  }

  private publish(): void {
    const share =
      this.loadedPercent > 0
        ? Math.min(1, this.displayPercent / this.loadedPercent)
        : 1;
    this.raypaths = this.cachedRays.slice(
      0,
      Math.ceil(this.cachedRays.length * share),
    );

    this.availableRuIds.clear();
    this.availableUeIds.clear();
    for (const raypath of this.raypaths) {
      this.availableRuIds.add(raypath.ru_id);
      this.availableUeIds.add(raypath.ue_id);
    }

    this.loadFilters();
    this.notify();
  }

  /**
   * Clear all raypaths
   */
  clear(): void {
    this.loadGeneration += 1;
    this.loadState = { ...IDLE_LOAD_STATE };
    this.cachedRays = [];
    this.loadedPercent = 0;
    this.raypaths = [];
    this.availableRuIds.clear();
    this.availableUeIds.clear();
    this.notify();
  }

  isLoadCurrent(generation: number): boolean {
    return generation === this.loadGeneration;
  }

  /** Progress of the current ray load, and whether the database has rays. */
  getLoadState(): RayLoadState {
    return this.loadState;
  }

  private processRawRows(data: any[]): Raypath[] {
    const toNumber = (val: any): number => {
      if (typeof val === "number") return val;
      if (typeof val === "bigint") return Number(val);
      const num = Number(val);
      return isNaN(num) ? 0 : num;
    };

    const normalizePoint = (point: any): number[] => {
      if (!point) return [0, 0, 0];
      if (Array.isArray(point)) {
        return [toNumber(point[0]), toNumber(point[1]), toNumber(point[2])];
      }
      if (typeof point === "object") {
        if ("1" in point) {
          return [
            toNumber(point["1"]),
            toNumber(point["2"]),
            toNumber(point["3"]),
          ];
        }
        if ("0" in point) {
          return [
            toNumber(point["0"]),
            toNumber(point["1"]),
            toNumber(point["2"]),
          ];
        }
        if ("x" in point) {
          return [toNumber(point.x), toNumber(point.y), toNumber(point.z)];
        }
      }
      const arr = Array.from(point);
      return [toNumber(arr[0]), toNumber(arr[1]), toNumber(arr[2])];
    };

    const computePowerDbm = (row: any): number => {
      const powerDb = row.power_dB ?? row.power_db;
      if (powerDb !== undefined && powerDb !== null) {
        return toNumber(powerDb);
      }
      const amplReArray = Array.isArray(row.ampl_re)
        ? row.ampl_re
        : Array.from(row.ampl_re || []);
      const amplImArray = Array.isArray(row.ampl_im)
        ? row.ampl_im
        : Array.from(row.ampl_im || []);
      const amplRe = Number(amplReArray[0] ?? 0);
      const amplIm = Number(amplImArray[0] ?? 0);
      const tapPower = amplRe * amplRe + amplIm * amplIm;
      return tapPower > 0 ? 10 * Math.log10(tapPower) + 30 : -200;
    };

    const firstRowPoints = data[0]?.points;
    const isCompleteRayFormat =
      Array.isArray(firstRowPoints) &&
      firstRowPoints.length >= 2 &&
      typeof firstRowPoints[0] === "object" &&
      !Array.isArray(firstRowPoints[0]);

    let processedData: Raypath[];

    if (isCompleteRayFormat) {
      processedData = [];
      for (const row of data) {
        const points = Array.isArray(row.points)
          ? row.points.map(normalizePoint)
          : [normalizePoint(row.points)];
        if (points.length < 2) continue;
        processedData.push({
          time_idx: toNumber(row.time_idx),
          ru_id: toNumber(row.ru_id),
          ue_id: toNumber(row.ue_id),
          points,
          power_dB: computePowerDbm(row),
        });
      }
    } else {
      const raypathMap = new Map<string, Raypath>();
      for (const row of data) {
        const key = `${row.ru_id}-${row.ue_id}-${row.time_idx}`;
        const singlePoint =
          Array.isArray(row.points) && row.points.length > 0
            ? normalizePoint(row.points[0])
            : normalizePoint(row.points);
        if (!raypathMap.has(key)) {
          raypathMap.set(key, {
            time_idx: toNumber(row.time_idx),
            ru_id: toNumber(row.ru_id),
            ue_id: toNumber(row.ue_id),
            points: [],
            power_dB: computePowerDbm(row),
          });
        }
        raypathMap.get(key)!.points.push(singlePoint);
      }
      processedData = Array.from(raypathMap.values());
    }

    return processedData.filter((r) => r.points.length >= 2);
  }

  /**
   * Load `percent` (1-100) of the database's rays into memory, strongest
   * first, keep those `limits` allow, and draw them. Returns the load
   * generation so callers can ignore stale completions.
   */
  async load(
    database: string,
    percent: number = DEFAULT_RAY_DISPLAY_PERCENT,
    limits: RayLimits = NO_RAY_LIMITS,
  ): Promise<number> {
    const generation = ++this.loadGeneration;
    this.currentDatabase = database;
    const share = sanitizePercent(percent);
    this.displayPercent = share;
    // Start empty; catalog loads draw each chunk as it arrives.
    this.loadState = { ...IDLE_LOAD_STATE, loading: true };
    this.cachedRays = [];
    this.loadedPercent = share;
    this.publish();
    try {
      const rays = s3Client.hasCatalog()
        ? await this.fetchCatalogRays(database, generation, share, limits)
        : await this.fetchParquetRays(database, generation, share, limits);
      if (rays === null || generation !== this.loadGeneration) {
        return generation;
      }
      this.loadState = { ...this.loadState, loading: false };
      this.setAll(rays, share);
    } catch (error) {
      console.error("[RaypathManager] Failed to load raypaths:", error);
      if (generation === this.loadGeneration) {
        this.loadState = { ...this.loadState, loading: false, failed: true };
        this.publish();
      }
    }
    return generation;
  }

  /**
   * Catalog: query the rays a few time steps at a time, each query asking
   * the database for `percent` of that chunk's rays, so no single query
   * holds more than MAX_ROWS_PER_RAY_QUERY rows. A chunk that hits the cap
   * is split and queried again. Each chunk is limited and drawn as it
   * arrives; the caller orders the whole set at the end. Null when a newer
   * load started.
   */
  private async fetchCatalogRays(
    database: string,
    generation: number,
    percent: number,
    limits: RayLimits,
  ): Promise<Raypath[] | null> {
    const fraction = percent / 100;
    const timeIdxs = await this.fetchTimeIndices(database);
    if (generation !== this.loadGeneration) return null;

    const query = (where?: string) =>
      fetchFromDataSource("raypaths", database, {
        where,
        rayBudget: MAX_ROWS_PER_RAY_QUERY,
        rayFraction: fraction,
      });

    if (timeIdxs.length === 0) {
      // No time steps listed: a single capped query.
      const result = await query();
      if (generation !== this.loadGeneration) return null;
      if (result.error && isMissingTable(result.error)) {
        this.loadState = { ...this.loadState, noRayPaths: true };
        return [];
      }
      if (result.error) throw new Error(result.error);
      const rows = result.data ?? [];
      if (rows.length >= MAX_ROWS_PER_RAY_QUERY) this.markTruncated();
      return applyRayLimits(this.processRawRows(rows), limits);
    }

    // Sparsity keeps every Nth of the run's time steps, whichever chunk
    // they fall in.
    const keptTimes = sparseTimeSteps(timeIdxs, limits.raysSparsity);

    const pending: number[][] = [];
    for (let i = 0; i < timeIdxs.length; i += RAY_LOAD_CHUNK_TIMESTEPS) {
      pending.push(timeIdxs.slice(i, i + RAY_LOAD_CHUNK_TIMESTEPS));
    }

    const rays: Raypath[] = [];
    this.setChunkProgress(0, pending.length);
    while (pending.length > 0) {
      const chunk = pending.shift()!;
      const first = chunk[0];
      const last = chunk[chunk.length - 1];
      const result = await query(`time_idx BETWEEN ${first} AND ${last}`);
      if (generation !== this.loadGeneration) return null;
      if (result.error && isMissingTable(result.error)) {
        // The run exported no rays; no other chunk will find any.
        this.loadState = { ...this.loadState, noRayPaths: true };
        return [];
      }
      if (result.error) {
        // The rest of the run still loads; the panel offers a reload.
        this.loadState = { ...this.loadState, failed: true };
        this.setChunkProgress(this.loadState.chunksDone + 1);
        console.warn(
          `[RaypathManager] Rays for time steps ${first}-${last} failed:`,
          result.error,
        );
        continue;
      }
      const rows = result.data ?? [];
      if (rows.length >= MAX_ROWS_PER_RAY_QUERY && chunk.length > 1) {
        // The cap may have cut this chunk short: query each half instead.
        const mid = Math.ceil(chunk.length / 2);
        pending.unshift(chunk.slice(0, mid), chunk.slice(mid));
        this.setChunkProgress(
          this.loadState.chunksDone,
          this.loadState.chunksTotal + 1,
        );
        continue;
      }
      if (rows.length >= MAX_ROWS_PER_RAY_QUERY) {
        console.warn(
          `[RaypathManager] Time step ${first} has more rays than one query ` +
            `returns; kept the strongest ${MAX_ROWS_PER_RAY_QUERY} rows.`,
        );
        this.markTruncated();
      }
      const chunkRays = applyRayLimits(
        this.processRawRows(rows),
        limits,
        keptTimes,
      );
      for (const ray of chunkRays) rays.push(ray);
      // Draw what has arrived so far (ordered once the load completes).
      this.cachedRays = rays;
      this.setChunkProgress(this.loadState.chunksDone + 1);
    }
    return rays;
  }

  /** Fewer rays were read than the requested share: a source cap cut them. */
  private markTruncated() {
    this.loadState = { ...this.loadState, truncated: true };
  }

  /** Record chunk progress and redraw (the cached rays may have grown). */
  private setChunkProgress(
    chunksDone: number,
    chunksTotal: number = this.loadState.chunksTotal,
  ) {
    this.loadState = { ...this.loadState, chunksDone, chunksTotal };
    this.publish();
  }

  /** The run's time steps, ascending, from the time_info table. */
  private async fetchTimeIndices(database: string): Promise<number[]> {
    const result = await fetchFromDataSource("time_info", database);
    if (result.error || !result.data) return [];
    const idxs = new Set<number>();
    for (const row of result.data) {
      const t = Number(row.time_idx);
      if (Number.isInteger(t)) idxs.add(t);
    }
    return [...idxs].sort((a, b) => a - b);
  }

  /**
   * Parquet files: the source returns the rays it reads, up to its row cap;
   * keep `percent` of them, strongest first, then apply `limits`. Sparsity
   * picks its time steps from every ray read, not only the kept share.
   * Null when a newer load started.
   */
  private async fetchParquetRays(
    database: string,
    generation: number,
    percent: number,
    limits: RayLimits,
  ): Promise<Raypath[] | null> {
    const result = await fetchFromDataSource("raypaths", database);
    if (generation !== this.loadGeneration) return null;
    if (result.error) throw new Error(result.error);
    if (result.truncated) this.markTruncated();
    const ordered = orderRaysByPriority(this.processRawRows(result.data ?? []));
    const keptTimes = sparseTimeSteps(
      ordered.map((r) => r.time_idx),
      limits.raysSparsity,
    );
    return applyRayLimits(
      ordered.slice(0, Math.ceil((ordered.length * percent) / 100)),
      limits,
      keptTimes,
    );
  }
}

/** Progress of a ray load. */
export interface RayLoadState {
  loading: boolean;
  /** Catalog loads: time-step chunks queried so far, of chunksTotal. */
  chunksDone: number;
  chunksTotal: number;
  /** The database has no raypaths table (the run exported no rays). */
  noRayPaths: boolean;
  /** Some or all of the rays failed to load; the cache is missing them. */
  failed: boolean;
  /**
   * A source row cap stopped the load short, so the cache holds less than
   * the requested share of the database's rays.
   */
  truncated: boolean;
}

const IDLE_LOAD_STATE: RayLoadState = {
  loading: false,
  chunksDone: 0,
  chunksTotal: 0,
  noRayPaths: false,
  failed: false,
  truncated: false,
};

const NO_RAY_LIMITS: RayLimits = { raysSparsity: 1, maxVisibleRayPaths: 0 };

/** Whether a query error says the table does not exist. */
function isMissingTable(error: string): boolean {
  return /table not found/i.test(error);
}

/** A display or load share as a whole percent in 1-100. */
function sanitizePercent(percent: number): number {
  if (!Number.isFinite(percent)) return DEFAULT_RAY_DISPLAY_PERCENT;
  return Math.min(100, Math.max(1, Math.round(percent)));
}

// Export singleton instance
export const raypathManager = new RaypathManager();
