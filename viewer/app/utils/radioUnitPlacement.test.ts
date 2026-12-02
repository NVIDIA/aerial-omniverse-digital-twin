/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, expect, it } from "vitest";
import * as Cesium from "cesium";
import type { Panel, RadioUnit } from "@/types";
import { buildRadioUnitForPlacement } from "./radioUnitPlacement";

function createPanel(id: number): Panel {
  return {
    id,
    name: `panel_${String(id).padStart(2, "0")}`,
    antennaNames: ["infinitesimal_dipole"],
    frequencies: [3600e6],
    referenceFreq: 3600e6,
    dualPolarized: 0,
    numLocAntennaHorz: 1,
    numLocAntennaVert: 1,
    antennaSpacingHorzCm: 0,
    antennaSpacingVertCm: 0,
    antennaRollAngleFirstPolz: 0,
    antennaRollAngleSecondPolz: 0,
  };
}

describe("buildRadioUnitForPlacement", () => {
  it("creates a DU-free RU with waveform defaults and a loaded panel", () => {
    const position = {
      cartographic: Cesium.Cartographic.fromDegrees(139, 35, 0),
      terrainHeight: 0,
    };
    const panel = createPanel(1);
    const existing = new Map<number, RadioUnit>();

    const ru = buildRadioUnitForPlacement(
      position,
      existing,
      new Map([[panel.id, panel]]),
    );

    expect(ru).toMatchObject({
      id: 0,
      cellId: 1,
      fftSize: 4096,
      subcarrierSpacingKHz: 30,
      panelType: "panel_01",
      position,
    });
  });
});
