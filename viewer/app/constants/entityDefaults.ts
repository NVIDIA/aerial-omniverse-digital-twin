/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Default property values for newly created entities
 * Used when placing entities on the map via the creation tool
 */

import * as Cesium from "cesium";
import type { RadioUnit, UserEquipment } from "@/types";

/**
 * Default values for new Radio Units
 */
export const DEFAULT_RADIO_UNIT_PROPERTIES: Omit<
  RadioUnit,
  "id" | "cellId" | "position"
> = {
  orientation: new Cesium.HeadingPitchRoll(0, 0, 0),
  enableRays: true,
  fftSize: 4096,
  subcarrierSpacingKHz: 30.0,
  height: 2.5,
  mechAzimuth: 0.0,
  mechTilt: 0.0,
  panelType: "panel_02",
  radiatedPower: 43.0,
  /** MHz; matches the default panel carrier */
  carrierFreqMHz: 3600.0,
};

/**
 * Default values for new User Equipment
 */
export const DEFAULT_USER_EQUIPMENT_PROPERTIES: Omit<
  UserEquipment,
  "id" | "positions" | "waypoints"
> = {
  isManual: true,
  isManualMobility: false,
  isIndoorMobility: false,
  radiatedPower: 23.0,
  height: 1.5,
  mechTilt: 0.0,
  panel: [0],
};

/**
 * Default height above terrain for new entities (in meters)
 */
export const DEFAULT_ENTITY_HEIGHTS = {
  radioUnit: 0, // Height from surface (uses clicked position)
  userEquipment: 0, // Height from surface (uses clicked position)
} as const;
