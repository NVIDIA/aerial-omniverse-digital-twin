/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Cesium Resource that loads S3-hosted assets via same-origin POST /api/s3
 * (browser GETs to S3 are blocked by CORS). Anonymous proxy works for public buckets;
 * when S3 settings include access/secret keys, the proxy signs with AWS SigV4 for private buckets.
 */
import type { TilesetAvailability } from "@/types";
import { normalizeS3EndpointForTiles } from "./gisTilesets";

const S3_SETTINGS_KEY = "s3_settings";

/** True if hostname is an RFC1918 private IPv4 address (10/8, 172.16–31/12, 192.168/16). */
export function isRfc1918IPv4Host(hostname: string): boolean {
  const parts = hostname.split(".");
  if (parts.length !== 4) return false;
  const nums = parts.map((p) => parseInt(p, 10));
  if (nums.some((n) => Number.isNaN(n) || n < 0 || n > 255)) return false;
  const [a, b] = nums;
  if (a === 10) return true;
  if (a === 172 && b !== undefined && b >= 16 && b <= 31) return true;
  if (a === 192 && b === 168) return true;
  return false;
}

export type S3ProxyCredentials = {
  accessKey: string;
  secretKey: string;
  s3Endpoint: string;
};

export function readS3ProxySettingsFromStorage(): S3ProxyCredentials | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = localStorage.getItem(S3_SETTINGS_KEY);
    if (!raw) return null;
    const p = JSON.parse(raw) as {
      s3Endpoint?: string;
      accessKey?: string;
      secretKey?: string;
    };
    const accessKey = p.accessKey?.trim() ?? "";
    const secretKey = p.secretKey?.trim() ?? "";
    const s3Endpoint = p.s3Endpoint?.trim() ?? "";
    if (!s3Endpoint) return null;
    return { accessKey, secretKey, s3Endpoint };
  } catch {
    return null;
  }
}

export function readS3ProxyCredentialsFromStorage(): S3ProxyCredentials | null {
  const settings = readS3ProxySettingsFromStorage();
  if (!settings?.accessKey || !settings.secretKey) return null;
  return settings;
}

export function shouldProxyTileUrlToS3(
  tilesetUrl: string,
  creds: S3ProxyCredentials,
): boolean {
  try {
    const configured = new URL(normalizeS3EndpointForTiles(creds.s3Endpoint));
    const target = new URL(tilesetUrl);
    if (configured.protocol !== target.protocol) return false;
    // Same hostname; ports may differ (e.g. API on 9000, WebUI on 9001).
    if (configured.hostname === target.hostname) return true;
    // GIS/terrain URLs often use a different private IP than s3Endpoint (e.g. .172 vs .173);
    // still proxy so SigV4 applies and the browser does not hit S3 directly (403).
    if (
      isRfc1918IPv4Host(configured.hostname) &&
      isRfc1918IPv4Host(target.hostname)
    ) {
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

/**
 * Preflight-probe a tileset source via a same-origin HEAD to /api/s3, so the
 * viewer can avoid trying to load (and repeatedly 404-ing on) layers a dataset
 * does not ship. Returns:
 * - "available" when the source responds OK
 * - "missing" on a 404 (the layer is genuinely absent, e.g. by design)
 * - "unknown" on any other error (network/500/etc.) so the caller still attempts a load
 *
 * `suppressNotFoundLog` is sent so the proxy does not error-log the expected 404.
 */
export async function probeTilesetAvailability(
  url: string,
): Promise<TilesetAvailability> {
  if (typeof window === "undefined") return "unknown";
  if (!/^https?:\/\//i.test(url)) return "unknown";

  try {
    const body: Record<string, string | boolean> = {
      url,
      method: "HEAD",
      suppressNotFoundLog: true,
    };
    const creds = readS3ProxyCredentialsFromStorage();
    if (creds) {
      body.accessKey = creds.accessKey;
      body.secretKey = creds.secretKey;
    }

    const response = await fetch("/api/s3", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    if (response.ok) return "available";
    if (response.status === 404) return "missing";
    return "unknown";
  } catch {
    return "unknown";
  }
}

function readCesiumResourceUrlString(resource: any): string {
  if (resource == null) return "";
  try {
    const u = resource.url;
    if (typeof u === "string" && u.length) return u.trim();
  } catch {
    /* Cesium Resource.url getter can throw in edge cases */
  }
  try {
    const u = resource._url;
    if (typeof u === "string" && u.length) return u.trim();
  } catch {
    /* ignore */
  }
  return "";
}

/**
 * Cesium sometimes keeps relative paths in `_url`; the S3 proxy API requires an absolute http(s) URL.
 * `JSON.stringify` also drops `undefined`, which produced POST bodies without `url` → 400 Bad Request.
 */
export function resolveS3ProxyHttpUrl(Cesium: any, resource: any): string {
  const raw = readCesiumResourceUrlString(resource);
  if (!raw) {
    throw new Cesium.RuntimeError("S3 proxy: missing resource URL");
  }

  try {
    const u = new URL(raw);
    if (u.protocol === "http:" || u.protocol === "https:") {
      return u.href;
    }
  } catch {
    // resolve below
  }

  try {
    const baseUri = resource.getBaseUri?.(true);
    if (baseUri) {
      return new URL(raw, baseUri).href;
    }
  } catch {
    /* continue */
  }

  const root = resource._s3Root ?? resource;
  const base = root._s3EndpointBase;
  if (base) {
    try {
      return new URL(raw, base).href;
    } catch {
      /* continue */
    }
  }

  throw new Cesium.RuntimeError(
    `S3 proxy: could not resolve absolute URL for: ${raw}`,
  );
}

async function fetchViaS3Proxy(
  Cesium: any,
  resource: any,
  options: {
    responseType?: string;
    method?: string;
    overrideMimeType?: string;
  },
): Promise<any> {
  const root = resource._s3Root ?? resource;
  // Cesium removed `defaultValue` in 1.134; use nullish coalescing.
  const method = options.method ?? "GET";
  const responseType = options.responseType;
  const targetUrl = resolveS3ProxyHttpUrl(Cesium, resource);

  const controller = new AbortController();
  resource.request.cancelFunction = () => {
    controller.abort();
  };

  const creds = readS3ProxyCredentialsFromStorage();
  const proxyBody: Record<string, string> = {
    url: targetUrl,
    method,
  };
  if (creds) {
    proxyBody.accessKey = creds.accessKey;
    proxyBody.secretKey = creds.secretKey;
  }

  try {
    const r = await fetch("/api/s3", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(proxyBody),
      signal: controller.signal,
    });

    if (!r.ok) {
      let errBody: unknown;
      try {
        errBody = await r.json();
      } catch {
        errBody = await r.text();
      }
      throw new Cesium.RequestErrorEvent(r.status, errBody, {});
    }

    if (method === "HEAD" || method === "OPTIONS") {
      const responseHeaders: Record<string, string> = {};
      r.headers.forEach((value, key) => {
        responseHeaders[key] = value;
      });
      return responseHeaders;
    }

    if (r.status === 204) {
      return undefined;
    }

    switch (responseType) {
      case "text":
        return await r.text();
      case "json":
        return await r.json();
      case "document": {
        const text = await r.text();
        const parser = new DOMParser();
        const mime = (options.overrideMimeType ??
          "application/xml") as DOMParserSupportedType;
        return parser.parseFromString(text, mime);
      }
      case "blob":
        return await r.blob();
      case "arraybuffer":
      default:
        return await r.arrayBuffer();
    }
  } finally {
    resource.request.cancelFunction = undefined;
  }
}

/**
 * Returns a Cesium Resource that performs HTTP via POST /api/s3 (same-origin; no Basic auth on S3 GET).
 * Derived resources (tile content URLs) keep the same credentials via clone().
 * @param s3EndpointForResolution - stored endpoint (e.g. s3_settings.s3Endpoint) used to resolve relative paths
 */
export function createS3ProxyResource(
  Cesium: any,
  url: string,
  accessKey: string,
  secretKey: string,
  s3EndpointForResolution?: string,
): any {
  const Resource = Cesium.Resource;
  const endpointBase =
    typeof s3EndpointForResolution === "string" &&
    s3EndpointForResolution.trim()
      ? `${normalizeS3EndpointForTiles(s3EndpointForResolution).replace(/\/+$/, "")}/`
      : undefined;

  function S3ProxyResource(this: any, urlString: string) {
    Resource.call(this, { url: urlString });
    this._s3Root = this;
    this._s3AccessKey = accessKey;
    this._s3SecretKey = secretKey;
    this._s3EndpointBase = endpointBase;
  }

  S3ProxyResource.prototype = Object.create(Resource.prototype);
  (S3ProxyResource.prototype as any).constructor = S3ProxyResource;

  (S3ProxyResource.prototype as any).clone = function (
    this: any,
    result?: any,
  ) {
    const root = this._s3Root || this;
    if (!result) {
      result = new (S3ProxyResource as any)(this._url);
      result._s3Root = root;
      result._s3AccessKey = root._s3AccessKey;
      result._s3SecretKey = root._s3SecretKey;
      result._s3EndpointBase = root._s3EndpointBase;
    }
    Resource.prototype.clone.call(this, result);
    result._s3Root = root;
    result._s3AccessKey = root._s3AccessKey;
    result._s3SecretKey = root._s3SecretKey;
    result._s3EndpointBase = root._s3EndpointBase;
    return result;
  };

  (S3ProxyResource.prototype as any).fetchImage = function (
    this: any,
    options: any,
  ) {
    options = options ?? {};
    return Resource.prototype.fetchImage.call(this, {
      ...options,
      preferBlob: true,
    });
  };

  (S3ProxyResource.prototype as any)._makeRequest = function (
    this: any,
    options: any,
  ) {
    const resource = this;
    const request = resource.request;
    if (
      request.state === Cesium.RequestState.ISSUED ||
      request.state === Cesium.RequestState.ACTIVE
    ) {
      throw new Cesium.RuntimeError("The Resource is already being fetched.");
    }
    request.state = Cesium.RequestState.UNISSUED;
    request.deferred = undefined;

    const url2 = resource.url;
    request.url = url2;
    request.requestFunction = function () {
      return fetchViaS3Proxy(Cesium, resource, options);
    };

    const promise = Cesium.RequestScheduler.request(request);
    if (!Cesium.defined(promise)) {
      return;
    }
    return promise
      .then(function (data: any) {
        request.cancelFunction = undefined;
        return data;
      })
      .catch(function (e: any) {
        request.cancelFunction = undefined;
        if (request.state !== Cesium.RequestState.FAILED) {
          return Promise.reject(e);
        }
        return resource.retryOnError(e).then(function (retry: boolean) {
          if (retry) {
            request.state = Cesium.RequestState.UNISSUED;
            request.deferred = undefined;
            return resource.fetch(options);
          }
          return Promise.reject(e);
        });
      });
  };

  return new (S3ProxyResource as any)(url);
}
