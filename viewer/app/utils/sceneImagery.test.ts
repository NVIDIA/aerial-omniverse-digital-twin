/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, expect, it } from "vitest";
import {
  parseSceneImageryMetadata,
  sceneImageryMetadataUrl,
  sceneImageryTileTemplate,
} from "./sceneImagery";

const VALID = {
  scheme: "xyz",
  format: "png",
  tiles: "{z}/{x}/{y}.png",
  tile_size: 256,
  minzoom: 0,
  maxzoom: 16,
  bounds: [10.0, 20.0, 10.1, 20.1],
  credit: "Example imagery",
};

describe("parseSceneImageryMetadata", () => {
  it("accepts a well-formed payload", () => {
    const meta = parseSceneImageryMetadata(VALID);
    expect(meta).toEqual({
      tiles: "{z}/{x}/{y}.png",
      bounds: [10.0, 20.0, 10.1, 20.1],
      minzoom: 0,
      maxzoom: 16,
      credit: "Example imagery",
    });
  });

  it("derives a tile template from format when tiles is absent", () => {
    const { tiles: _tiles, ...rest } = VALID;
    expect(parseSceneImageryMetadata({ ...rest, format: "jpg" })?.tiles).toBe(
      "{z}/{x}/{y}.jpg",
    );
  });

  it("defaults minzoom and credit", () => {
    const { minzoom: _m, credit: _c, ...rest } = VALID;
    const meta = parseSceneImageryMetadata(rest);
    expect(meta?.minzoom).toBe(0);
    expect(meta?.credit).toBe("Scene imagery");
  });

  it("rejects non-objects and unknown schemes", () => {
    expect(parseSceneImageryMetadata(null)).toBeNull();
    expect(parseSceneImageryMetadata("imagery")).toBeNull();
    expect(parseSceneImageryMetadata({ ...VALID, scheme: "tms" })).toBeNull();
  });

  it("rejects bad bounds", () => {
    expect(
      parseSceneImageryMetadata({ ...VALID, bounds: [1, 2, 3] }),
    ).toBeNull();
    expect(
      parseSceneImageryMetadata({ ...VALID, bounds: [10, 5, 9, 6] }),
    ).toBeNull();
    expect(
      parseSceneImageryMetadata({ ...VALID, bounds: [1, 2, 3, NaN] }),
    ).toBeNull();
  });

  it("rejects bad zoom ranges", () => {
    expect(parseSceneImageryMetadata({ ...VALID, maxzoom: -1 })).toBeNull();
    expect(parseSceneImageryMetadata({ ...VALID, maxzoom: 1.5 })).toBeNull();
    expect(
      parseSceneImageryMetadata({ ...VALID, minzoom: 10, maxzoom: 5 }),
    ).toBeNull();
  });

  it("rejects absolute tile templates (tiles must stay under the scene URL)", () => {
    expect(
      parseSceneImageryMetadata({
        ...VALID,
        tiles: "https://elsewhere.test/{z}/{x}/{y}.png",
      }),
    ).toBeNull();
    expect(
      parseSceneImageryMetadata({ ...VALID, tiles: "/abs/{z}/{x}/{y}.png" }),
    ).toBeNull();
    expect(
      parseSceneImageryMetadata({ ...VALID, tiles: "//host/{z}/{x}/{y}.png" }),
    ).toBeNull();
  });

  it("rejects tile templates that escape the imagery directory", () => {
    for (const tiles of [
      "../{z}/{x}/{y}.png",
      "tiles/../../other/{z}/{x}/{y}.png",
      "..\\{z}\\{x}\\{y}.png",
      "\\abs\\{z}\\{x}\\{y}.png",
      "%2e%2e/{z}/{x}/{y}.png",
      "%2E%2E/%2e%2e/other/{z}/{x}/{y}.png",
      ".%2e/{z}/{x}/{y}.png",
      "%2e./{z}/{x}/{y}.png",
      "tiles/%2e%2e/%2e%2e/{z}/{x}/{y}.png",
    ]) {
      expect(parseSceneImageryMetadata({ ...VALID, tiles })).toBeNull();
    }
  });

  it("rejects tile templates without the tile placeholders", () => {
    for (const tiles of ["ortho.png", "{z}/{x}.png", "{x}/{y}.png"]) {
      expect(parseSceneImageryMetadata({ ...VALID, tiles })).toBeNull();
    }
  });

  it("accepts nested and reverseY tile templates", () => {
    expect(
      parseSceneImageryMetadata({ ...VALID, tiles: "tiles/{z}/{x}/{y}.jpg" })
        ?.tiles,
    ).toBe("tiles/{z}/{x}/{y}.jpg");
    expect(
      parseSceneImageryMetadata({ ...VALID, tiles: "{z}/{x}/{reverseY}.png" })
        ?.tiles,
    ).toBe("{z}/{x}/{reverseY}.png");
  });
});

describe("URL builders", () => {
  it("builds the metadata and tile URLs under the viz base", () => {
    const base = "https://host:9000/scene/viz/";
    expect(sceneImageryMetadataUrl(base)).toBe(
      "https://host:9000/scene/viz/imagery/imagery.json",
    );
    const meta = parseSceneImageryMetadata(VALID)!;
    expect(sceneImageryTileTemplate(base, meta)).toBe(
      "https://host:9000/scene/viz/imagery/{z}/{x}/{y}.png",
    );
  });
});
