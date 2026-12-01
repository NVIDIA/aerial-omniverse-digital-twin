/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { beforeEach, describe, expect, it, vi } from "vitest";

const s3Mocks = vi.hoisted(() => ({
  createS3ProxyResource: vi.fn(() => ({ proxied: true })),
  readS3ProxyCredentialsFromStorage: vi.fn(),
  readS3ProxySettingsFromStorage: vi.fn(),
  shouldProxyTileUrlToS3: vi.fn(),
}));

vi.mock("@/constants/baseLayers", () => ({
  DEFAULT_BASE_LAYER_ID: "osm",
  getBaseLayerById: vi.fn(() => ({
    type: "url",
    url: "https://example.test/{z}/{x}/{y}.png",
  })),
  getCesiumIonToken: vi.fn(() => null),
}));

vi.mock("@/store/utils/localStorage", () => ({
  loadBaseLayerId: vi.fn(() => null),
}));

vi.mock("@/store/viewerStore", () => ({
  useViewerStore: {
    getState: vi.fn(() => ({
      vizBaseUrl: null,
    })),
    subscribe: vi.fn(() => vi.fn()),
  },
}));

vi.mock("@/utils/s3ProxyResource", () => ({
  createS3ProxyResource: s3Mocks.createS3ProxyResource,
  readS3ProxyCredentialsFromStorage: s3Mocks.readS3ProxyCredentialsFromStorage,
  readS3ProxySettingsFromStorage: s3Mocks.readS3ProxySettingsFromStorage,
  shouldProxyTileUrlToS3: s3Mocks.shouldProxyTileUrlToS3,
}));

describe("resolveS3ResourceForCesium", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("returns a proxy resource for matching S3 terrain URLs without credentials", async () => {
    const terrainUrl = "http://local-s3:9000/aerial-data/scene/viz/terrain/";
    const Cesium = {};

    s3Mocks.readS3ProxySettingsFromStorage.mockReturnValue({
      accessKey: "",
      secretKey: "",
      s3Endpoint: "http://local-s3:9000",
    });
    s3Mocks.shouldProxyTileUrlToS3.mockReturnValue(true);

    const { resolveS3ResourceForCesium } = await import("./useCesiumViewer");

    expect(resolveS3ResourceForCesium(Cesium, terrainUrl)).toEqual({
      proxied: true,
    });
    expect(s3Mocks.createS3ProxyResource).toHaveBeenCalledWith(
      Cesium,
      terrainUrl,
      "",
      "",
      "http://local-s3:9000",
    );
  });
});
