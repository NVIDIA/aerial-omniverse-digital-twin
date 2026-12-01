/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { localToCartographic } from "@/services/cesium";
import type { RadioUnit } from "@/types";
import * as Cesium from "cesium";
import { panelManager } from "./panelManager";
import { fetchFromDataSource } from "./dataLoader";

type Subscriber = (radioUnits: Map<number, RadioUnit>) => void;

/** Heading/pitch of an RU from its mechanical azimuth and tilt in degrees. */
export function orientationFromMechAngles(
  mechAzimuthDeg: number,
  mechTiltDeg: number,
): Cesium.HeadingPitchRoll {
  return Cesium.HeadingPitchRoll.fromDegrees(
    Number.isFinite(mechAzimuthDeg) ? mechAzimuthDeg : 0,
    Number.isFinite(mechTiltDeg) ? mechTiltDeg : 0,
    0,
  );
}

/**
 * Manager class for radio units
 * Handles loading RU data from the database and managing state
 */
export class RadioUnitManager {
  private radioUnits: Map<number, RadioUnit> = new Map();
  private subscribers: Set<Subscriber> = new Set();

  /**
   * Subscribe to state changes
   */
  subscribe(callback: Subscriber): () => void {
    this.subscribers.add(callback);
    return () => this.subscribers.delete(callback);
  }

  /**
   * Notify all subscribers of state change
   */
  private notify() {
    this.subscribers.forEach((callback) => callback(this.radioUnits));
  }

  /**
   * Get all radio units
   */
  getAll(): Map<number, RadioUnit> {
    return this.radioUnits;
  }

  /**
   * Get a single radio unit by ID
   */
  get(id: number): RadioUnit | undefined {
    return this.radioUnits.get(id);
  }

  /**
   * Add a radio unit
   */
  add(ru: RadioUnit): void {
    const newMap = new Map(this.radioUnits);
    newMap.set(ru.id, ru);
    this.radioUnits = newMap;
    this.notify();
  }

  /**
   * Remove a radio unit
   */
  remove(id: number): void {
    const newMap = new Map(this.radioUnits);
    newMap.delete(id);
    this.radioUnits = newMap;
    this.notify();
  }

  /**
   * Update a radio unit
   */
  update(id: number, updates: Partial<RadioUnit>): void {
    const existing = this.radioUnits.get(id);
    if (!existing) return;

    const next: RadioUnit = { ...existing, ...updates };
    // The rendered model reads `orientation`; mech_azimuth / mech_tilt are
    // the editable degrees it is derived from. Keep them in step when only
    // the angles were changed (properties panel, YAML update entries).
    if (
      !("orientation" in updates) &&
      ("mechAzimuth" in updates || "mechTilt" in updates)
    ) {
      next.orientation = orientationFromMechAngles(
        next.mechAzimuth,
        next.mechTilt,
      );
    }

    const newMap = new Map(this.radioUnits);
    newMap.set(id, next);
    this.radioUnits = newMap;
    this.notify();
  }

  /**
   * Set all radio units (replaces existing)
   */
  setAll(radioUnits: Map<number, RadioUnit>): void {
    this.radioUnits = new Map(radioUnits);
    this.notify();
  }

  /**
   * Clear all radio units
   */
  clear(): void {
    this.radioUnits = new Map();
    this.notify();
  }

  /**
   * Normalize Parquet data structure to match expected tabular column names
   * Converts array-like objects to actual arrays and ensures numeric values
   */
  private normalizeParquetData(rus: any[]): any[] {
    // Helper to convert to number
    const toNumber = (val: any): number => {
      if (typeof val === "number") return val;
      if (typeof val === "bigint") return Number(val);
      const num = Number(val);
      return isNaN(num) ? 0 : num;
    };

    return rus.map((ru) => {
      // Ensure position is an array of numbers [x, y, z]
      const posArray = Array.isArray(ru.position)
        ? ru.position
        : ru.position
          ? Array.from(ru.position)
          : [0, 0, 0];
      const position = [
        toNumber(posArray[0]),
        toNumber(posArray[1]),
        toNumber(posArray[2]),
      ];

      // Ensure panel is an array of numbers
      const panel = Array.isArray(ru.panel)
        ? ru.panel.map(toNumber)
        : ru.panel
          ? Array.from(ru.panel).map(toNumber)
          : [];

      return {
        // Map Parquet column names to expected field names
        id: toNumber(ru.ID ?? ru.id),
        subcarrier_spacing: toNumber(ru.subcarrier_spacing),
        fft_size: toNumber(ru.fft_size),
        radiated_power: toNumber(ru.radiated_power),
        height: toNumber(ru.height),
        mech_azimuth: toNumber(ru.mech_azimuth),
        mech_tilt: toNumber(ru.mech_tilt),
        position: position,
        panel: panel,
      };
    });
  }

  /**
   * Convert database radio unit data to RadioUnit interface
   */
  private processRadioUnitData(rus: any[]): Map<number, RadioUnit> {
    const result = new Map<number, RadioUnit>();

    // Normalize data structure for S3/Parquet sources
    const normalizedData = this.normalizeParquetData(rus);

    for (const ru of normalizedData) {
      // The DB position is the antenna panel centre, which sits `height`
      // metres above the mount point. The viewer stores the mount point and
      // adds `height` back when rendering.
      const cartographic = localToCartographic(ru.position);
      const mountOffset = Number.isFinite(Number(ru.height))
        ? Number(ru.height)
        : 0;
      cartographic.height -= mountOffset;
      const orientation = Cesium.HeadingPitchRoll.fromDegrees(
        ru.mech_azimuth,
        ru.mech_tilt,
        0,
      );

      const panelIndex =
        Array.isArray(ru.panel) && ru.panel.length > 0
          ? ru.panel[0]
          : undefined;
      const panel =
        panelIndex != null ? panelManager.getByIndex(panelIndex) : undefined;

      result.set(ru.id, {
        id: ru.id,
        position: {
          cartographic: cartographic,
          terrainHeight: 0,
        },
        orientation: orientation,
        cellId: ru.id,
        enableRays: true,
        fftSize: ru.fft_size,
        subcarrierSpacingKHz: ru.subcarrier_spacing / 1000,
        height: ru.height,
        mechAzimuth: ru.mech_azimuth,
        mechTilt: ru.mech_tilt,
        panelType: panel?.name ?? "",
        radiatedPower: 10 * Math.log10(ru.radiated_power) + 30,
        carrierFreqMHz: panel ? panel.referenceFreq / 1e6 : undefined,
      });
    }
    return result;
  }

  /**
   * Load radio units from the database (Parquet or Iceberg).
   */
  async load(database: string): Promise<void> {
    try {
      const result = await fetchFromDataSource("rus", database);

      if (result.error) {
        console.error("[RadioUnitManager] Load error:", result.error);
        return;
      }

      if (!result.data || result.data.length === 0) {
        return;
      }

      const radioUnitMap = this.processRadioUnitData(result.data);
      this.setAll(radioUnitMap);
    } catch (error) {
      console.error("[RadioUnitManager] Failed to load radio units:", error);
      return;
    }
  }
}

// Export singleton instance
export const radioUnitManager = new RadioUnitManager();
