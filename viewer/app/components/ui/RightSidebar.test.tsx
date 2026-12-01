/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

const mocks = vi.hoisted(() => ({
  loadState: {
    loading: false,
    chunksDone: 0,
    chunksTotal: 0,
    noRayPaths: false,
    failed: false,
    truncated: false,
  },
  loadedPercent: 10,
  percent: 10,
  loadRaypaths: vi.fn(async () => {}),
  updateScenarioParams: vi.fn(),
}));

vi.mock("@/store/viewerStore", () => {
  const state = () => ({
    scenarioParams: { rayDisplayPercent: mocks.percent },
    updateScenarioParams: mocks.updateScenarioParams,
  });
  // Other modules RightSidebar imports read and subscribe to the store too.
  return {
    useViewerStore: Object.assign(
      (select: (s: unknown) => unknown) => select(state()),
      { getState: state, subscribe: vi.fn(() => vi.fn()) },
    ),
  };
});

vi.mock("@/hooks/entities/useRaypaths", () => ({
  useRaypaths: () => [],
}));

vi.mock("~/managers/raypathManager", () => ({
  raypathManager: {
    getLoadedPercent: () => mocks.loadedPercent,
    getCached: () => [],
    getLoadState: () => mocks.loadState,
  },
}));

vi.mock("~/managers/databaseManager", () => ({
  databaseManager: { loadRaypaths: mocks.loadRaypaths },
}));

import { RayShareSlider } from "./RightSidebar";

describe("RayShareSlider", () => {
  beforeEach(() => {
    mocks.loadState = {
      loading: false,
      chunksDone: 0,
      chunksTotal: 0,
      noRayPaths: false,
      failed: false,
      truncated: false,
    };
    mocks.loadedPercent = 10;
    mocks.percent = 10;
    mocks.loadRaypaths.mockClear();
    mocks.updateScenarioParams.mockClear();
  });

  it("sets the ray share when the slider moves", () => {
    render(<RayShareSlider />);

    fireEvent.change(screen.getByRole("slider"), { target: { value: "40" } });

    expect(mocks.updateScenarioParams).toHaveBeenCalledWith({
      rayDisplayPercent: 40,
    });
  });

  it("offers a retry after a load that failed", async () => {
    mocks.loadState.failed = true;
    render(<RayShareSlider />);

    expect(screen.getByRole("alert")).toHaveTextContent(
      "Some rays failed to load.",
    );
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Retry" }));
    expect(mocks.loadRaypaths).toHaveBeenCalledTimes(1);
  });

  it("offers a reload when the slider asks for more than is loaded", () => {
    mocks.percent = 40;
    render(<RayShareSlider />);

    expect(
      screen.getByRole("button", { name: "Reload rays" }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("says when a source cap cut the share short", () => {
    mocks.loadState.truncated = true;
    render(<RayShareSlider />);

    expect(
      screen.getByText(/fewer than 10% of them are in memory/),
    ).toBeInTheDocument();
  });

  it("shows no reload or retry after a complete load", () => {
    render(<RayShareSlider />);

    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });
});
