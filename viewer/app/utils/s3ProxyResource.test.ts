/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { afterEach, describe, expect, it, vi } from "vitest";
import {
  createS3ProxyResource,
  isRfc1918IPv4Host,
  readS3ProxySettingsFromStorage,
  resolveS3ProxyHttpUrl,
  shouldProxyTileUrlToS3,
} from "./s3ProxyResource";

describe("shouldProxyTileUrlToS3", () => {
  const creds = {
    accessKey: "k",
    secretKey: "s",
    s3Endpoint: "http://s3.example.com:9000",
  };

  it("returns true when tile URL origin matches configured endpoint", () => {
    expect(
      shouldProxyTileUrlToS3(
        "http://s3.example.com:9000/warehouse/scene/viz/tiles/exterior/tileset.json",
        creds,
      ),
    ).toBe(true);
  });

  it("returns false for different host", () => {
    expect(
      shouldProxyTileUrlToS3("http://other.example.com/bucket/o.json", creds),
    ).toBe(false);
  });

  it("returns true when same host but different port (viz vs API endpoint)", () => {
    expect(
      shouldProxyTileUrlToS3(
        "http://s3.example.com:9002/warehouse/scene/viz/tiles/exterior/tileset.json",
        creds,
      ),
    ).toBe(true);
  });

  it("normalizes endpoint without scheme like gisTilesets", () => {
    expect(
      shouldProxyTileUrlToS3("http://192.0.2.10:9000/b/t.json", {
        ...creds,
        s3Endpoint: "192.0.2.10:9000",
      }),
    ).toBe(true);
  });

  it("returns true for two different RFC1918 hosts (e.g. terrain IP vs S3 API IP)", () => {
    expect(
      shouldProxyTileUrlToS3(
        "http://10.152.138.172:9002/parquet-export-test/scene/viz/terrain/layer.json",
        {
          ...creds,
          s3Endpoint: "http://10.152.138.173:9000",
        },
      ),
    ).toBe(true);
  });

  it("returns false when endpoint is public DNS but tile host is private", () => {
    expect(
      shouldProxyTileUrlToS3("http://10.0.0.5:9000/b/x.json", {
        ...creds,
        s3Endpoint: "http://s3.example.com:9000",
      }),
    ).toBe(false);
  });
});

describe("isRfc1918IPv4Host", () => {
  it("recognizes 10/8 and 192.168/16", () => {
    expect(isRfc1918IPv4Host("10.152.138.172")).toBe(true);
    expect(isRfc1918IPv4Host("192.168.1.1")).toBe(true);
  });

  it("recognizes 172.16–31", () => {
    expect(isRfc1918IPv4Host("172.20.0.1")).toBe(true);
    expect(isRfc1918IPv4Host("172.32.0.1")).toBe(false);
  });
});

describe("readS3ProxySettingsFromStorage", () => {
  it("returns the endpoint even when access credentials are omitted", () => {
    localStorage.setItem(
      "s3_settings",
      JSON.stringify({ s3Endpoint: "http://local-s3:9000" }),
    );

    expect(readS3ProxySettingsFromStorage()).toEqual({
      accessKey: "",
      secretKey: "",
      s3Endpoint: "http://local-s3:9000",
    });
  });
});

describe("resolveS3ProxyHttpUrl", () => {
  const Cesium = {
    RuntimeError: class extends Error {
      name = "RuntimeError";
    },
  };

  it("returns http URL from resource.url when already absolute", () => {
    const resource = {
      url: "http://s3.example.com:9000/bucket/obj/tileset.json",
      _url: "ignored",
      getBaseUri: () => "",
      _s3Root: {},
    };
    expect(resolveS3ProxyHttpUrl(Cesium, resource)).toBe(
      "http://s3.example.com:9000/bucket/obj/tileset.json",
    );
  });

  it("resolves relative _url using getBaseUri", () => {
    const resource = {
      url: "layer.json",
      _url: "layer.json",
      getBaseUri: (includeQuery: boolean) =>
        includeQuery
          ? "http://192.0.2.1:9002/w/scene/viz/terrain/"
          : "http://192.0.2.1:9002/w/scene/viz/terrain/",
      _s3Root: { _s3EndpointBase: "http://192.0.2.1:9002/" },
    };
    expect(resolveS3ProxyHttpUrl(Cesium, resource)).toBe(
      "http://192.0.2.1:9002/w/scene/viz/terrain/layer.json",
    );
  });

  it("falls back to _s3EndpointBase when getBaseUri is missing", () => {
    const resource = {
      url: "bucket/key/obj.b3dm",
      _url: "bucket/key/obj.b3dm",
      _s3Root: {
        _s3EndpointBase: "http://192.0.2.1:9002/",
      },
    };
    expect(resolveS3ProxyHttpUrl(Cesium, resource)).toBe(
      "http://192.0.2.1:9002/bucket/key/obj.b3dm",
    );
  });
});

describe("createS3ProxyResource", () => {
  // Minimal stand-in for the CesiumJS 1.134+ API surface the proxy resource
  // touches. It deliberately has no `defaultValue`: Cesium removed it in
  // 1.134, and relying on it broke every proxied tile/terrain request after
  // the 1.146 upgrade (3D tiles and terrain silently failed to load).
  function makeCesiumWithoutDefaultValue() {
    function Resource(this: any, options: { url: string }) {
      this._url = options.url;
      this.headers = {};
      this.request = { state: 0 };
    }
    Object.defineProperty(Resource.prototype, "url", {
      get(this: any) {
        return this._url;
      },
    });
    Resource.prototype.clone = function (this: any, result: any) {
      result._url = this._url;
      return result;
    };
    Resource.prototype.fetchImage = vi.fn((options: any) =>
      Promise.resolve(options),
    );
    Resource.prototype.retryOnError = () => Promise.resolve(false);
    Resource.prototype.fetch = function (this: any, options: any) {
      return this._makeRequest({ ...options, method: "GET" });
    };
    return {
      Resource,
      RequestState: { UNISSUED: 0, ISSUED: 1, ACTIVE: 2, FAILED: 5 },
      RequestScheduler: {
        request: (request: any) => request.requestFunction(),
      },
      RuntimeError: Error,
      RequestErrorEvent: class {
        constructor(
          public statusCode: number,
          public response: unknown,
        ) {}
      },
      defined: (value: unknown) => value !== undefined && value !== null,
    };
  }

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("fetches through /api/s3 without Cesium.defaultValue", async () => {
    const fetchMock = vi.fn(async () => ({
      ok: true,
      status: 200,
      json: async () => ({ asset: { version: "1.1" } }),
    }));
    vi.stubGlobal("fetch", fetchMock);
    const Cesium = makeCesiumWithoutDefaultValue();

    const resource = createS3ProxyResource(
      Cesium,
      "http://10.0.0.5:9000/bucket/scene/viz/tiles/tileset.json",
      "ak",
      "sk",
    );

    await expect(resource.fetch({ responseType: "json" })).resolves.toEqual({
      asset: { version: "1.1" },
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [proxyUrl, init] = fetchMock.mock.calls[0] as unknown as [
      string,
      { method: string; body: string },
    ];
    expect(proxyUrl).toBe("/api/s3");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toMatchObject({
      url: "http://10.0.0.5:9000/bucket/scene/viz/tiles/tileset.json",
      method: "GET",
    });
  });

  it("requests images as blobs without Cesium.defaultValue", async () => {
    const Cesium = makeCesiumWithoutDefaultValue();
    const resource = createS3ProxyResource(
      Cesium,
      "http://10.0.0.5:9000/bucket/scene/viz/tiles/0/0/0.png",
      "ak",
      "sk",
    );

    await expect(resource.fetchImage()).resolves.toEqual({ preferBlob: true });
  });
});
