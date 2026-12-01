/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { radioUnitManager } from "./radioUnitManager";
import { scattererManager } from "./scattererManager";
import { userEquipmentManager } from "./userEquipmentManager";
import { raypathManager } from "./raypathManager";
import { panelManager } from "./panelManager";
import { layerManager } from "./layerManager";
import { scenarioManager } from "./scenarioManager";
import { useViewerStore } from "@/store/viewerStore";
import { s3Client } from "@/services/database";
import type { DataSourceType } from "@/store/slices/dataSourceSlice";
import type { QueryResult } from "@/services/database/s3Client";

/**
 * Manager class for database loading
 * Coordinates data managers and handles load logic (S3 / Iceberg).
 */
export class DatabaseManager {
  private database: string | null = null;
  private dataSourceType: DataSourceType = "s3";

  public readonly radioUnitManager = radioUnitManager;
  public readonly scattererManager = scattererManager;
  public readonly userEquipmentManager = userEquipmentManager;
  public readonly raypathManager = raypathManager;
  public readonly panelManager = panelManager;
  public readonly scenarioManager = scenarioManager;

  public readonly layerManager = layerManager;

  setDatabase(database: string) {
    this.database = database;
  }

  setDataSourceType(type: DataSourceType) {
    this.dataSourceType = type;
  }

  getDataSourceType(): DataSourceType {
    return this.dataSourceType;
  }

  async fetchData(tableName: string): Promise<QueryResult> {
    if (s3Client.hasCatalog()) {
      return await s3Client.queryViaCatalog(tableName);
    }

    const filename = `${tableName}.parquet`;

    if (tableName === "raypaths") {
      return await s3Client.fetchRaypathsSharded({
        maxRaypaths: 50000,
        skipOnError: true,
      });
    }

    return await s3Client.fetchParquetFile(filename);
  }

  isReady(): boolean {
    const viewer = useViewerStore.getState().cesiumViewer;
    return viewer !== null && s3Client.isConnected();
  }

  clearAll() {
    layerManager.clearAll();
    panelManager.clear();
    raypathManager.clear();
  }

  async loadRaypaths(): Promise<void> {
    const { rayDisplayPercent, raysSparsity, maxVisibleRayPaths } =
      useViewerStore.getState().scenarioParams;
    await raypathManager.load(this.database || "", rayDisplayPercent, {
      raysSparsity,
      maxVisibleRayPaths,
    });
  }

  async loadScenario(): Promise<void> {
    await this.scenarioManager.load(this.database || "");
  }

  async loadRadioUnits(): Promise<void> {
    await this.radioUnitManager.load(this.database || "");
  }

  async loadScatterers(): Promise<void> {
    await this.scattererManager.load(this.database || "");
  }

  async loadUserEquipments(): Promise<void> {
    await this.userEquipmentManager.load(this.database || "");
  }

  async loadPanels(): Promise<void> {
    await this.panelManager.load(this.database || "");
  }

  async loadAll(retryCount: number = 0): Promise<void> {
    if (!this.isReady()) {
      if (retryCount < 1) {
        console.warn("[DatabaseManager] Not ready, retrying in 500ms...");
        await new Promise((resolve) => setTimeout(resolve, 500));
        return await this.loadAll(retryCount + 1);
      }
      throw new Error(
        "DatabaseManager not ready: viewer or data source not connected",
      );
    }

    const { dataSourceType } = useViewerStore.getState();
    this.setDataSourceType(dataSourceType);

    const s3Db = s3Client.getCurrentDatabase();
    this.setDatabase(s3Db);

    try {
      const { triggerTimelineRefresh } = useViewerStore.getState();

      await this.loadScenario();
      await this.loadPanels();
      await this.loadRadioUnits();
      await this.loadScatterers();
      await this.loadUserEquipments();

      triggerTimelineRefresh();

      void this.loadRaypaths().catch((raypathError) => {
        console.warn(
          "[DatabaseManager] Raypath loading failed, but continuing with other data:",
          raypathError,
        );
      });
      return;
    } catch (error) {
      if (retryCount < 1) {
        console.warn("[DatabaseManager] Full load failed, retrying...", error);
        await new Promise((resolve) => setTimeout(resolve, 1000));
        return await this.loadAll(retryCount + 1);
      }
      throw error;
    }
  }
}

export const databaseManager = new DatabaseManager();
