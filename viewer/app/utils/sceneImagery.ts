/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Scene imagery overlay: a per-scene ortho/satellite texture served as an
 * XYZ Web-Mercator tile pyramid at `${vizBaseUrl}imagery/`, described by an
 * `imagery.json` metadata file. The overlay is added as its own ImageryLayer
 * above the basemap so it can be toggled independently and carries an
 * explicit credit from the scene data, never merged into the base-layer
 * picker.
 */

export const SCENE_IMAGERY_DIR = "imagery/";
export const SCENE_IMAGERY_METADATA = "imagery.json";

export interface SceneImageryMetadata {
  /** Tile path template relative to the imagery directory. */
  tiles: string;
  /** [west, south, east, north] in degrees (WGS84). */
  bounds: [number, number, number, number];
  minzoom: number;
  maxzoom: number;
  /** Attribution text (data source), shown as the layer credit. */
  credit: string;
}

/**
 * Stand-in for a scene's imagery directory URL. A relative template resolves
 * the same way against any base, so resolving against this one shows whether
 * the template stays inside the directory.
 */
const IMAGERY_DIR_PROBE = new URL(`https://scene.invalid/${SCENE_IMAGERY_DIR}`);

/**
 * A tile template is usable only if it resolves under the scene's imagery
 * directory (no scheme, no leading slash, no ".." segment) and addresses
 * individual tiles: {z} and {x} plus {y} or {reverseY}. A template without
 * the placeholders would repeat one image across every tile.
 *
 * The resolved-URL check catches what the literal checks miss: URL
 * resolution treats percent-encoded dots (%2e%2e, .%2e, %2e.) as "..".
 */
function isSceneRelativeTileTemplate(tiles: string): boolean {
  if (/^[a-z][a-z0-9+.-]*:/i.test(tiles)) return false;
  if (tiles.startsWith("/") || tiles.startsWith("\\")) return false;
  if (tiles.split(/[/\\]/).some((segment) => segment === "..")) return false;
  let resolved: URL;
  try {
    resolved = new URL(tiles, IMAGERY_DIR_PROBE);
  } catch {
    return false;
  }
  if (
    resolved.origin !== IMAGERY_DIR_PROBE.origin ||
    !resolved.pathname.startsWith(IMAGERY_DIR_PROBE.pathname)
  ) {
    return false;
  }
  return (
    tiles.includes("{z}") &&
    tiles.includes("{x}") &&
    (tiles.includes("{y}") || tiles.includes("{reverseY}"))
  );
}

/** [west, south, east, north] if `value` is a non-empty finite extent. */
function parseBounds(
  value: unknown,
): [number, number, number, number] | null {
  if (
    !Array.isArray(value) ||
    value.length !== 4 ||
    !value.every((v) => typeof v === "number" && Number.isFinite(v))
  ) {
    return null;
  }
  const [west, south, east, north] = value as number[];
  if (west >= east || south >= north) return null;
  return [west, south, east, north];
}

/** The payload's tile template, or one derived from its format (default png). */
function tileTemplateOf(obj: Record<string, unknown>): string {
  if (typeof obj.tiles === "string" && obj.tiles) return obj.tiles;
  const format = typeof obj.format === "string" ? obj.format : "png";
  return `{z}/{x}/{y}.${format}`;
}

/**
 * Validate and normalize a fetched imagery.json payload.
 * Returns null if the payload does not describe a usable XYZ pyramid.
 */
export function parseSceneImageryMetadata(
  raw: unknown,
): SceneImageryMetadata | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as Record<string, unknown>;

  if (obj.scheme !== undefined && obj.scheme !== "xyz") return null;

  const bounds = parseBounds(obj.bounds);
  if (!bounds) return null;

  const maxzoom = typeof obj.maxzoom === "number" ? obj.maxzoom : NaN;
  if (!Number.isInteger(maxzoom) || maxzoom < 0) return null;
  const minzoom =
    typeof obj.minzoom === "number" && Number.isInteger(obj.minzoom)
      ? Math.max(0, obj.minzoom)
      : 0;
  if (minzoom > maxzoom) return null;

  const tiles = tileTemplateOf(obj);
  if (!isSceneRelativeTileTemplate(tiles)) return null;

  return {
    tiles,
    bounds,
    minzoom,
    maxzoom,
    credit: typeof obj.credit === "string" ? obj.credit : "Scene imagery",
  };
}

/** Absolute URL of a scene's imagery.json. */
export function sceneImageryMetadataUrl(vizBaseUrl: string): string {
  return `${vizBaseUrl}${SCENE_IMAGERY_DIR}${SCENE_IMAGERY_METADATA}`;
}

/** Absolute tile URL template for a scene's imagery pyramid. */
export function sceneImageryTileTemplate(
  vizBaseUrl: string,
  meta: SceneImageryMetadata,
): string {
  return `${vizBaseUrl}${SCENE_IMAGERY_DIR}${meta.tiles}`;
}
