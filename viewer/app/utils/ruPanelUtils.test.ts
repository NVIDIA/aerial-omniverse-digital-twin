/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, expect, it } from "vitest";
import type { Panel } from "@/types";
import {
  findPanelForRuPanelType,
  normalizeRuPanelTypeKey,
  pickPanelTypeForNewRu,
} from "./ruPanelUtils";

function createPanel(id: number): Panel {
  return {
    id,
    name: `panel_${String(id).padStart(2, "0")}`,
    antennaNames: ["infinitesimal_dipole"],
    frequencies: [],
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

describe("ruPanelUtils", () => {
  it("normalizes numeric panel ids", () => {
    expect(normalizeRuPanelTypeKey(2)).toBe("panel_02");
    expect(normalizeRuPanelTypeKey("2")).toBe("panel_02");
    expect(normalizeRuPanelTypeKey("panel_02")).toBe("panel_02");
  });

  it("finds panels by name or numeric id", () => {
    const panel = createPanel(2);
    const panels = new Map([[panel.id, panel]]);

    expect(findPanelForRuPanelType("panel_02", panels)).toBe(panel);
    expect(findPanelForRuPanelType(2, panels)).toBe(panel);
  });

  it("reuses a valid panel from existing RUs", () => {
    const panel0 = createPanel(0);
    const panel1 = createPanel(1);
    const panels = new Map([
      [panel0.id, panel0],
      [panel1.id, panel1],
    ]);

    expect(
      pickPanelTypeForNewRu("panel_02", panels, [{ panelType: "1" }]),
    ).toBe("panel_01");
  });

  it("falls back to the lowest panel id", () => {
    const panel2 = createPanel(2);
    const panel5 = createPanel(5);
    const panels = new Map([
      [panel5.id, panel5],
      [panel2.id, panel2],
    ]);

    expect(pickPanelTypeForNewRu("missing", panels)).toBe("panel_02");
  });
});
