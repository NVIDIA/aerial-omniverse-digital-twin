/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Unit tests for the S3Settings connection panel.
 *
 * The panel is unmounted whenever the user leaves the Settings tab, so these
 * tests focus on mount/remount behavior: the panel must never connect on its
 * own, and it must repopulate the database list when the client is already
 * connected.
 */
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, act } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { S3Settings } from "./S3Settings";
import { s3Client } from "~/services/database";

const mockClient = vi.hoisted(() => ({
  isConnected: vi.fn(() => false),
  connect: vi.fn(async () => ({ success: true })),
  disconnect: vi.fn(),
  hasCatalog: vi.fn(() => true),
  getNamespacesFromCatalog: vi.fn(async () => ["sim_a", "sim_b"]),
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
  useViewerStore: () => ({
    triggerTimelineRefresh: vi.fn(),
    cancelWaypoints: vi.fn(),
  }),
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

/** Saved form state as left behind after a previous (now disconnected) session. */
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

describe("S3Settings", () => {
  beforeEach(() => {
    localStorage.clear();
    vi.clearAllMocks();
    mockClient.isConnected.mockReturnValue(false);
    mockClient.getCurrentDatabase.mockReturnValue("");
  });

  describe("mount behavior", () => {
    it("does not connect on mount when disconnected, even with saved settings", async () => {
      localStorage.setItem("s3_settings", JSON.stringify(SAVED_SETTINGS));

      render(<S3Settings />);

      // Give any pending mount effects a chance to run.
      await act(async () => {});

      expect(s3Client.connect).not.toHaveBeenCalled();
      expect(s3Client.getNamespacesFromCatalog).not.toHaveBeenCalled();
      expect(
        screen.getByRole("button", { name: "Connect" }),
      ).toBeInTheDocument();
    });

    it("repopulates the database list on mount when already connected", async () => {
      mockClient.isConnected.mockReturnValue(true);
      mockClient.getCurrentDatabase.mockReturnValue("sim_b");
      localStorage.setItem("s3_settings", JSON.stringify(SAVED_SETTINGS));

      render(<S3Settings />);

      await waitFor(() =>
        expect(s3Client.getNamespacesFromCatalog).toHaveBeenCalledTimes(1),
      );
      expect(s3Client.connect).not.toHaveBeenCalled();

      const select = await screen.findByRole("combobox");
      expect(select).toHaveValue("sim_b");
      expect(screen.getByText(/Found 2 databases/)).toBeInTheDocument();
      expect(
        screen.getByRole("button", { name: "Disconnect" }),
      ).toBeInTheDocument();
    });
  });

  describe("disconnect persistence across remounts", () => {
    it("stays disconnected after Disconnect, unmount, and remount", async () => {
      const user = userEvent.setup();
      localStorage.setItem("s3_settings", JSON.stringify(SAVED_SETTINGS));

      const { unmount } = render(<S3Settings />);

      // User-initiated connect.
      await user.click(screen.getByRole("button", { name: "Connect" }));
      await waitFor(() => expect(s3Client.connect).toHaveBeenCalledTimes(1));
      expect(
        await screen.findByRole("button", { name: "Disconnect" }),
      ).toBeInTheDocument();

      // Simulate the real client: after connect it reports connected.
      mockClient.isConnected.mockReturnValue(true);

      // User-initiated disconnect.
      await user.click(screen.getByRole("button", { name: "Disconnect" }));
      expect(s3Client.disconnect).toHaveBeenCalledTimes(1);
      mockClient.isConnected.mockReturnValue(false);
      expect(
        screen.getByRole("button", { name: "Connect" }),
      ).toBeInTheDocument();

      // Leave the Settings tab and come back.
      unmount();
      render(<S3Settings />);
      await act(async () => {});

      expect(s3Client.connect).toHaveBeenCalledTimes(1);
      expect(
        screen.getByRole("button", { name: "Connect" }),
      ).toBeInTheDocument();
    });

    it("connects with the saved settings when the user clicks Connect", async () => {
      const user = userEvent.setup();
      localStorage.setItem("s3_settings", JSON.stringify(SAVED_SETTINGS));

      render(<S3Settings />);
      await user.click(screen.getByRole("button", { name: "Connect" }));

      await waitFor(() => expect(s3Client.connect).toHaveBeenCalledTimes(1));
      expect(s3Client.connect).toHaveBeenCalledWith(
        expect.objectContaining({
          catalogUri: SAVED_SETTINGS.catalogUri,
          s3Endpoint: SAVED_SETTINGS.s3Endpoint,
          s3BucketName: SAVED_SETTINGS.s3BucketName,
          accessKey: SAVED_SETTINGS.accessKey,
          secretKey: SAVED_SETTINGS.secretKey,
        }),
      );
    });
  });

  describe("credential hints", () => {
    const LOCAL_PLACEHOLDER = "aodtadmin (local stack default)";

    it("hints the local stack default credentials for S3-compatible", () => {
      render(<S3Settings />);

      expect(screen.getAllByPlaceholderText(LOCAL_PLACEHOLDER)).toHaveLength(2);
      expect(
        screen.getByText(/local AODT stack requires credentials/),
      ).toBeInTheDocument();
    });

    it("keeps the credentials optional for AWS", async () => {
      const user = userEvent.setup();
      render(<S3Settings />);

      await user.click(screen.getByRole("radio", { name: "AWS" }));

      expect(screen.getAllByPlaceholderText("Optional")).toHaveLength(2);
      expect(screen.queryByPlaceholderText(LOCAL_PLACEHOLDER)).toBeNull();
      expect(
        screen.queryByText(/local AODT stack requires credentials/),
      ).toBeNull();
    });

    it("does not send the hint as a credential", async () => {
      const user = userEvent.setup();
      localStorage.setItem(
        "s3_settings",
        JSON.stringify({ ...SAVED_SETTINGS, accessKey: "", secretKey: "" }),
      );
      render(<S3Settings />);

      await user.click(screen.getByRole("button", { name: "Connect" }));

      await waitFor(() => expect(s3Client.connect).toHaveBeenCalledTimes(1));
      const config = vi.mocked(s3Client.connect).mock.calls[0][0];
      expect(config).not.toHaveProperty("accessKey");
      expect(config).not.toHaveProperty("secretKey");
    });
  });

  describe("database list states", () => {
    it("shows an explicit empty state instead of a loading placeholder", async () => {
      mockClient.isConnected.mockReturnValue(true);
      mockClient.getNamespacesFromCatalog.mockResolvedValue([]);
      localStorage.setItem(
        "s3_settings",
        JSON.stringify({
          ...SAVED_SETTINGS,
          catalogType: "glue",
          glueRegion: "us-east-2",
        }),
      );

      render(<S3Settings />);

      expect(
        await screen.findByText(/No databases found in AWS Glue \(us-east-2\)/),
      ).toBeInTheDocument();
      expect(screen.queryByText(/Loading databases/)).not.toBeInTheDocument();
      expect(
        screen.getByText(/Glue catalogs are per region/),
      ).toBeInTheDocument();
    });

    it("surfaces the error when listing databases fails", async () => {
      mockClient.isConnected.mockReturnValue(true);
      mockClient.getNamespacesFromCatalog.mockRejectedValue(
        new Error("Glue list databases failed: AccessDenied"),
      );
      localStorage.setItem("s3_settings", JSON.stringify(SAVED_SETTINGS));

      render(<S3Settings />);

      expect(
        await screen.findByText(
          /Failed to load databases: Glue list databases failed: AccessDenied/,
        ),
      ).toBeInTheDocument();
      expect(screen.queryByText(/Loading databases/)).not.toBeInTheDocument();
    });
  });
});
