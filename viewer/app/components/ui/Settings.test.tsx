/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Unit tests for Settings component functionality
 */
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, act } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Settings } from "./Settings";
import { s3Client } from "~/services/database";

const mockClient = vi.hoisted(() => ({
  isConnected: vi.fn(() => false),
  connect: vi.fn(async () => ({ success: true })),
  disconnect: vi.fn(),
  hasCatalog: vi.fn(() => true),
  getNamespacesFromCatalog: vi.fn(async () => ["sim_a"]),
  getDatabases: vi.fn(async () => [] as string[]),
  getCurrentDatabase: vi.fn(() => ""),
  setCurrentDatabase: vi.fn(),
  fetchSimConfigYaml: vi.fn(async () => null),
}));

vi.mock("~/services/database", () => ({
  s3Client: mockClient,
  normalizeIcebergNamespace: (ns: string) => ns,
  resolveAvailableNamespaceSelection: (dbs: string[], preferred: string) =>
    dbs.includes(preferred) ? preferred : dbs[0],
}));
vi.mock("~/store/viewerStore", () => ({
  useViewerStore: () => ({ triggerTimelineRefresh: vi.fn() }),
  refreshGisTilesetsFromStorage: vi.fn(),
}));
vi.mock("~/managers/databaseManager", () => ({
  databaseManager: { clearAll: vi.fn() },
}));
vi.mock("~/managers/radioUnitManager", () => ({
  radioUnitManager: { clear: vi.fn() },
}));
vi.mock("~/managers/scattererManager", () => ({
  scattererManager: { clear: vi.fn() },
}));
vi.mock("~/managers/userEquipmentManager", () => ({
  userEquipmentManager: { clear: vi.fn() },
}));
vi.mock("~/managers/ymlConfigLoader", () => ({
  YML_STORAGE_UPDATED_EVENT: "yml-storage-updated",
  SIMULATION_LOADED_EVENT: "simulation-loaded",
  applyAndLoadSimulation: vi.fn(),
  fetchAvailableMaterials: vi.fn(),
  normalizeS3Provider: (value: unknown) => {
    if (typeof value !== "string") return undefined;
    const lower = value.toLowerCase();
    return lower === "aws" || lower === "s3compatible" ? lower : undefined;
  },
}));
vi.mock("~/components/ui/tools/MeasureOffsetTool", () => ({
  useGcpToolsEnabled: () => false,
  setGcpToolsEnabled: vi.fn(),
}));

const SAVED_SETTINGS = {
  catalogType: "rest",
  glueRegion: "us-east-1",
  catalogUri: "http://catalog:19120/iceberg/",
  s3Endpoint: "http://local-s3:9000",
  s3BucketName: "aodt-bucket",
  s3Provider: "s3compatible",
  accessKey: "AKIA",
  secretKey: "secret",
};

describe("Settings tab connection behavior", () => {
  beforeEach(() => {
    localStorage.clear();
    vi.clearAllMocks();
    mockClient.isConnected.mockReturnValue(false);
  });

  it("does not connect to S3 when the tab is opened while disconnected", async () => {
    localStorage.setItem("s3_settings", JSON.stringify(SAVED_SETTINGS));

    render(<Settings />);
    await act(async () => {});

    expect(s3Client.connect).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Connect" })).toBeInTheDocument();
  });

  it("stays disconnected when the user disconnects, leaves the tab, and returns", async () => {
    const user = userEvent.setup();
    localStorage.setItem("s3_settings", JSON.stringify(SAVED_SETTINGS));

    const { unmount } = render(<Settings />);
    await user.click(screen.getByRole("button", { name: "Connect" }));
    await waitFor(() => expect(s3Client.connect).toHaveBeenCalledTimes(1));
    mockClient.isConnected.mockReturnValue(true);

    await user.click(await screen.findByRole("button", { name: "Disconnect" }));
    expect(s3Client.disconnect).toHaveBeenCalledTimes(1);
    mockClient.isConnected.mockReturnValue(false);

    // Switch to another tab (unmounts Settings) and come back.
    unmount();
    render(<Settings />);
    await act(async () => {});

    expect(s3Client.connect).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("button", { name: "Connect" })).toBeInTheDocument();
  });
});

describe("Settings Component Logic", () => {
  describe("Layer visibility toggle", () => {
    it("should toggle layer visibility state", () => {
      let visible = true;

      const toggleLayer = () => {
        visible = !visible;
      };

      toggleLayer();
      expect(visible).toBe(false);

      toggleLayer();
      expect(visible).toBe(true);
    });
  });

  describe("Tileset configuration", () => {
    it("should update tileset enabled state", () => {
      const tilesets = [
        { id: "tileset1", enabled: true },
        { id: "tileset2", enabled: false },
      ];

      const toggleTileset = (id: string) => {
        const tileset = tilesets.find((t) => t.id === id);
        if (tileset) {
          tileset.enabled = !tileset.enabled;
        }
      };

      toggleTileset("tileset1");
      expect(tilesets[0].enabled).toBe(false);

      toggleTileset("tileset2");
      expect(tilesets[1].enabled).toBe(true);
    });
  });

  describe("Base layer selection", () => {
    it("should set active base layer", () => {
      let activeLayer = "bing_aerial";

      const setBaseLayer = (layerId: string) => {
        activeLayer = layerId;
      };

      setBaseLayer("osm");
      expect(activeLayer).toBe("osm");

      setBaseLayer("sentinel");
      expect(activeLayer).toBe("sentinel");
    });
  });

  describe("Settings validation", () => {
    it("should validate numeric settings", () => {
      const validateNumeric = (value: string, min: number, max: number) => {
        const num = parseFloat(value);
        return !isNaN(num) && num >= min && num <= max;
      };

      expect(validateNumeric("50", 0, 100)).toBe(true);
      expect(validateNumeric("150", 0, 100)).toBe(false);
      expect(validateNumeric("abc", 0, 100)).toBe(false);
      expect(validateNumeric("-10", 0, 100)).toBe(false);
    });

    it("should validate integer settings", () => {
      const validateInteger = (value: string) => {
        const num = parseInt(value, 10);
        return !isNaN(num) && Number.isInteger(num) && num >= 0;
      };

      expect(validateInteger("5")).toBe(true);
      expect(validateInteger("5.5")).toBe(true); // parseInt truncates
      expect(validateInteger("-5")).toBe(false);
      expect(validateInteger("abc")).toBe(false);
    });
  });
});
