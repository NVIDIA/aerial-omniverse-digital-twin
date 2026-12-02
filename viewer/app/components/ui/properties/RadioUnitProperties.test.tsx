/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { act, fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import * as Cesium from "cesium";
import type { Panel, RadioUnit } from "@/types";
import { RadioUnitProperties } from "./RadioUnitProperties";
import { raypathManager } from "~/managers/raypathManager";

const { updateRadioUnit } = vi.hoisted(() => ({
  updateRadioUnit: vi.fn(),
}));

const radioUnit: RadioUnit = {
  id: 1,
  position: {
    cartographic: Cesium.Cartographic.fromDegrees(139, 35, 0),
    terrainHeight: 0,
  },
  orientation: new Cesium.HeadingPitchRoll(),
  cellId: 1,
  enableRays: true,
  fftSize: 4096,
  subcarrierSpacingKHz: 30,
  height: 2.5,
  mechAzimuth: 0,
  mechTilt: 0,
  panelType: "panel_01",
  radiatedPower: 43,
};

const panel: Panel = {
  id: 1,
  name: "panel_01",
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

vi.mock("@/hooks/entities", () => ({
  useRadioUnits: () => new Map([[radioUnit.id, radioUnit]]),
  usePanels: () => new Map([[panel.id, panel]]),
}));

vi.mock("@/store/viewerStore", () => ({
  useViewerStore: () => ({
    selectedObject: { id: "ru-1" },
    setSelectedObject: vi.fn(),
    zoomTo: vi.fn(),
  }),
}));

vi.mock("@/services/cesium", () => ({
  getEntityIdByType: () => 1,
}));

vi.mock("~/managers/radioUnitManager", () => ({
  radioUnitManager: {
    update: updateRadioUnit,
    remove: vi.fn(),
  },
}));

describe("RadioUnitProperties", () => {
  beforeEach(() => {
    updateRadioUnit.mockClear();
  });

  it.each([
    ["26.1", 26.1],
    ["0", 0],
    ["80", 80],
  ])("saves in-range RU power %s", (typed, expected) => {
    render(<RadioUnitProperties />);
    const input = screen
      .getByText("Radiated Power [dBm]")
      .parentElement!.querySelector("input")!;

    fireEvent.change(input, { target: { value: typed } });

    expect(updateRadioUnit).toHaveBeenCalledWith(1, {
      radiatedPower: expected,
    });
  });

  it.each(["500", "-500", ""])(
    "flags invalid RU power %j without saving",
    (typed) => {
      render(<RadioUnitProperties />);
      const input = screen
        .getByText("Radiated Power [dBm]")
        .parentElement!.querySelector("input")!;

      fireEvent.change(input, { target: { value: typed } });

      expect(updateRadioUnit).not.toHaveBeenCalled();
      expect(
        screen.getByText("Valid range: number from -20 to 80"),
      ).toBeInTheDocument();
    },
  );

  it.each(["Cell ID", "FFT Size"])(
    "flags a fractional %s without saving",
    (label) => {
      render(<RadioUnitProperties />);
      const input = screen
        .getByText(label)
        .parentElement!.querySelector("input")!;

      fireEvent.change(input, { target: { value: "2.5" } });

      expect(updateRadioUnit).not.toHaveBeenCalled();
      expect(input).toHaveAttribute("aria-invalid", "true");
    },
  );

  it("edits RU-owned FFT size and subcarrier spacing", () => {
    render(<RadioUnitProperties />);

    const fftInput = screen
      .getByText("FFT Size")
      .parentElement?.querySelector("input");
    const scsInput = screen
      .getByText("Subcarrier Spacing [kHz]")
      .parentElement?.querySelector("input");

    expect(fftInput).not.toBeNull();
    expect(scsInput).not.toBeNull();

    fireEvent.change(fftInput!, { target: { value: "256" } });
    fireEvent.change(scsInput!, { target: { value: "60" } });

    expect(updateRadioUnit).toHaveBeenCalledWith(1, { fftSize: 256 });
    expect(updateRadioUnit).toHaveBeenCalledWith(1, {
      subcarrierSpacingKHz: 60,
    });
  });
});

// The Rays toggle must drive raypathManager's RU filter (what the ray layer
// reads, and what the Rays tab drives), not only the stored enableRays flag.
describe("RadioUnitProperties rays toggle", () => {
  const raysButton = () =>
    screen.getByRole("button", { name: /^(Enabled|Disabled)$/ });

  beforeEach(() => {
    updateRadioUnit.mockClear();
    raypathManager.setAllRuEnabled(true);
  });

  it("turns the RU's rays off and on in the ray path filter", () => {
    render(<RadioUnitProperties />);
    expect(raysButton()).toHaveTextContent("Enabled");

    fireEvent.click(raysButton());
    expect(raypathManager.isRuEnabled(1)).toBe(false);
    expect(raysButton()).toHaveTextContent("Disabled");
    expect(updateRadioUnit).toHaveBeenLastCalledWith(1, { enableRays: false });

    fireEvent.click(raysButton());
    expect(raypathManager.isRuEnabled(1)).toBe(true);
    expect(raysButton()).toHaveTextContent("Enabled");
  });

  it("reflects changes made from the Rays tab filter", () => {
    render(<RadioUnitProperties />);
    act(() => raypathManager.setRuFilter(1, false));
    expect(raysButton()).toHaveTextContent("Disabled");
  });
});
