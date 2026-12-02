/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import * as Cesium from "cesium";
import { localToCartographicBatched } from "@/services/cesium";
import { getViridisColor } from "@/services/visualization";
import { TIMELINE_CONFIG } from "@/constants";
import { useViewerStore } from "@/store/viewerStore";
import { raypathManager } from "~/managers/raypathManager";
import type { Raypath } from "@/types";

/**
 * The Cesium build the viewer runs (loaded from the CDN in root.tsx). Scene
 * primitives must come from it: a PolylineCollection from the bundled npm
 * copy never sees the scene's WebGL context and fails to render.
 */
function runtimeCesium(): typeof Cesium {
  return (typeof window !== "undefined" && window.Cesium) || Cesium;
}

/** Built time steps kept on the GPU; older ones are rebuilt when revisited. */
const MAX_BUILT_TIME_STEPS = 32;

/** One time step's rays, drawn as a single batched primitive. */
interface TimeStepBatch {
  collection: Cesium.PolylineCollection;
  /** The ray each polyline draws, in the same order. */
  rays: Raypath[];
  polylines: Cesium.Polyline[];
}

/**
 * Draws the raypaths of the current time step.
 *
 * Rays are grouped by time step. A time step's rays become one
 * PolylineCollection the first time it is shown, and only the current time
 * step's collection is shown. Unlike one Entity per ray, the per-frame cost
 * does not grow with the number of rays loaded, so large ray shares stay
 * usable; building a busy time step is what may slow playback down.
 */
class RaypathLayer {
  private viewer: Cesium.Viewer | null = null;
  private isVisible: boolean = true;

  private colorCache: Map<number, Cesium.Color> = new Map();

  /** Rays to draw, by time step. */
  private raysByTime: Map<number, Raypath[]> = new Map();
  /** Built time steps, oldest use first (Map keeps insertion order). */
  private batches: Map<number, TimeStepBatch> = new Map();
  /** Time step whose batch is shown, if any. */
  private shownTimeIdx: number | null = null;
  private removeTickListener: (() => void) | null = null;

  // Max power (dB) across current raypaths; used for min_visible_power = maxPowerDb - maxDynamicRangeDB
  private maxPowerDb: number = -Infinity;

  constructor() {
    this.setupSubscriptions();
  }

  /**
   * Subscribe to viewer and manager changes
   */
  private setupSubscriptions() {
    // Initialise from current store state (handles HMR / late instantiation)
    this.attachViewer(useViewerStore.getState().cesiumViewer ?? null);

    let prevViewer = this.viewer;
    let prevRayPathsVisible = useViewerStore.getState().rayPathsVisible;
    let prevMaxDynamicRangeDB =
      useViewerStore.getState().scenarioParams.maxDynamicRangeDB;
    this.isVisible = prevRayPathsVisible;

    useViewerStore.subscribe((state) => {
      if (state.cesiumViewer !== prevViewer) {
        this.clear();
        this.attachViewer(state.cesiumViewer ?? null);
        prevViewer = this.viewer;

        // If viewer just became available and manager already has data, visualize
        if (this.viewer && raypathManager.getAll().length > 0) {
          this.visualize();
        }
      }

      // React to rayPathsVisible toggle
      if (state.rayPathsVisible !== prevRayPathsVisible) {
        prevRayPathsVisible = state.rayPathsVisible;
        this.setVisibility(state.rayPathsVisible);
      }

      // React to max dynamic range (power visibility threshold)
      if (state.scenarioParams.maxDynamicRangeDB !== prevMaxDynamicRangeDB) {
        prevMaxDynamicRangeDB = state.scenarioParams.maxDynamicRangeDB;
        this.updateEntityVisibility();
      }
    });

    // Subscribe to raypath manager changes (when raypaths are loaded)
    raypathManager.subscribe(() => {
      if (this.viewer) {
        this.visualize();
      }
    });

    // Subscribe to filter changes (update visibility without rebuilding)
    raypathManager.subscribeToFilters(() => {
      this.updateEntityVisibility();
    });
  }

  /** Follow the viewer's clock to show the current time step's rays. */
  private attachViewer(viewer: Cesium.Viewer | null) {
    this.removeTickListener?.();
    this.removeTickListener = null;
    this.viewer = viewer;
    if (!viewer) return;
    this.removeTickListener = viewer.clock.onTick.addEventListener((clock) =>
      this.showTimeStep(timeIdxAt(clock.currentTime)),
    );
  }

  /**
   * Remove every built time step from the viewer and forget the rays, so a
   * later viewer only draws what the manager holds then.
   */
  clear() {
    for (const batch of this.batches.values()) {
      this.destroyBatch(batch);
    }
    this.batches.clear();
    this.raysByTime = new Map();
    this.shownTimeIdx = null;
    this.viewer?.scene.requestRender();
  }

  private destroyBatch(batch: TimeStepBatch) {
    const primitives = this.viewer?.scene.primitives;
    if (primitives && !primitives.isDestroyed()) {
      // remove() destroys the collection (primitives.destroyPrimitives).
      primitives.remove(batch.collection);
    }
    if (!batch.collection.isDestroyed()) batch.collection.destroy();
  }

  /**
   * Re-apply the RU/UE filters and the power threshold to the shown rays
   */
  private updateEntityVisibility() {
    if (!this.viewer) return;
    const batch =
      this.shownTimeIdx === null
        ? undefined
        : this.batches.get(this.shownTimeIdx);
    if (batch) this.applyFilters(batch);
    this.viewer.scene.requestRender();
  }

  private applyFilters(batch: TimeStepBatch) {
    const maxDynamicRangeDB =
      useViewerStore.getState().scenarioParams.maxDynamicRangeDB;
    const minVisiblePower = this.maxPowerDb - maxDynamicRangeDB;
    batch.rays.forEach((ray, i) => {
      batch.polylines[i].show =
        raypathManager.isRuEnabled(ray.ru_id) &&
        raypathManager.isUeEnabled(ray.ue_id) &&
        ray.power_dB >= minVisiblePower;
    });
  }

  /**
   * Set visibility of all raypaths
   */
  setVisibility(visible: boolean) {
    this.isVisible = visible;
    for (const [timeIdx, batch] of this.batches) {
      batch.collection.show = visible && timeIdx === this.shownTimeIdx;
    }
    this.viewer?.scene.requestRender();
  }

  /**
   * Get cached color for power value
   */
  private getColorForPower(powerDb: number): Cesium.Color {
    // Handle invalid power values
    if (powerDb === undefined || powerDb === null || isNaN(powerDb)) {
      powerDb = -100; // Default fallback value
    }

    // Round to reduce cache misses while maintaining visual quality
    const key = Math.round(powerDb);

    if (!this.colorCache.has(key)) {
      const [r, g, b] = getViridisColor(powerDb);
      this.colorCache.set(
        key,
        new (runtimeCesium().Color)(r / 255, g / 255, b / 255, 1.0),
      );
    }

    return this.colorCache.get(key)!;
  }

  /**
   * Take the manager's rays: regroup them by time step and redraw the
   * current one. A built time step whose rays did not change is kept (a
   * load in progress adds time steps without touching earlier ones); the
   * others are built again when they are next shown.
   */
  async visualize() {
    if (!this.viewer) {
      console.error("[RaypathLayer] No viewer available");
      return;
    }

    const raypaths = raypathManager.getAll();

    // For power-based visibility: min_visible_power = max(power_dB) - max_dynamic_range
    // Avoid spreading large ray arrays into Math.max; it can exceed the JS call stack.
    this.maxPowerDb = raypaths.reduce(
      (max, r) =>
        Math.max(max, Number.isFinite(r.power_dB) ? r.power_dB : -Infinity),
      -Infinity,
    );

    this.raysByTime = new Map();
    for (const ray of raypaths) {
      const list = this.raysByTime.get(ray.time_idx);
      if (list) list.push(ray);
      else this.raysByTime.set(ray.time_idx, [ray]);
    }

    for (const [timeIdx, batch] of this.batches) {
      if (sameRays(batch.rays, this.raysByTime.get(timeIdx))) continue;
      this.destroyBatch(batch);
      this.batches.delete(timeIdx);
    }
    if (this.shownTimeIdx !== null) {
      const shown = this.batches.get(this.shownTimeIdx);
      // The power threshold follows the strongest ray, which may have changed.
      if (shown) this.applyFilters(shown);
      else this.shownTimeIdx = null;
    }

    this.showTimeStep(timeIdxAt(this.viewer.clock.currentTime));
    this.viewer.scene.requestRender();
  }

  /** Show `timeIdx`'s rays (building them if needed) and hide the others. */
  private showTimeStep(timeIdx: number) {
    if (!this.viewer || timeIdx === this.shownTimeIdx) return;

    const previous =
      this.shownTimeIdx === null
        ? undefined
        : this.batches.get(this.shownTimeIdx);
    if (previous) previous.collection.show = false;
    this.shownTimeIdx = timeIdx;

    let batch = this.batches.get(timeIdx);
    if (batch) {
      // Mark as most recently used.
      this.batches.delete(timeIdx);
      this.batches.set(timeIdx, batch);
    } else {
      const rays = this.raysByTime.get(timeIdx);
      if (rays && rays.length > 0) {
        batch = this.buildBatch(rays);
        this.batches.set(timeIdx, batch);
        this.evictOldBatches();
      }
    }

    if (batch) {
      this.applyFilters(batch);
      batch.collection.show = this.isVisible;
    }
    this.viewer.scene.requestRender();
  }

  private evictOldBatches() {
    for (const [timeIdx, batch] of this.batches) {
      if (this.batches.size <= MAX_BUILT_TIME_STEPS) break;
      if (timeIdx === this.shownTimeIdx) continue;
      this.destroyBatch(batch);
      this.batches.delete(timeIdx);
    }
  }

  /** One time step's rays as a single polyline collection. */
  private buildBatch(rays: Raypath[]): TimeStepBatch {
    const allPoints: number[][] = [];
    for (const ray of rays) {
      for (const point of ray.points) allPoints.push(point);
    }
    const cartographics = localToCartographicBatched(allPoints);

    const C = runtimeCesium();
    const collection = new C.PolylineCollection();
    collection.show = false;
    const drawn: Raypath[] = [];
    const polylines: Cesium.Polyline[] = [];
    let offset = 0;
    for (const ray of rays) {
      const positions = cartographics
        .slice(offset, offset + ray.points.length)
        .map((c) =>
          C.Cartesian3.fromRadians(c.longitude, c.latitude, c.height),
        );
      offset += ray.points.length;
      if (positions.length < 2) continue;
      polylines.push(
        collection.add({
          positions,
          width: 1,
          // Own material per polyline: destroying a collection destroys
          // its polylines' materials.
          material: C.Material.fromType("Color", {
            color: this.getColorForPower(ray.power_dB),
          }),
        }),
      );
      drawn.push(ray);
    }

    this.viewer!.scene.primitives.add(collection);
    return { collection, rays: drawn, polylines };
  }
}

/** Whether `next` holds exactly the rays a batch was built from. */
function sameRays(built: Raypath[], next: Raypath[] | undefined): boolean {
  if (!next || next.length !== built.length) return false;
  const rays = new Set(next);
  return built.every((ray) => rays.has(ray));
}

/**
 * Time step shown at `time`. A time step covers
 * [baseTime + time_idx * timeStep, baseTime + (time_idx + 1) * timeStep).
 */
function timeIdxAt(time: Cesium.JulianDate): number {
  const seconds = Cesium.JulianDate.secondsDifference(
    time,
    TIMELINE_CONFIG.baseTime,
  );
  // A small epsilon so the exact start of a step is not rounded down.
  return Math.floor(seconds / TIMELINE_CONFIG.timeStep + 1e-9);
}

// Export singleton instance
export const raypathLayer = new RaypathLayer();
