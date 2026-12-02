/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useMemo, useState } from "react";
import { useViewerStore } from "@/store/viewerStore";
import {
  groundPointKey,
  sampleGroundHeights,
} from "~/managers/ymlConfigLoader";

export type GroundHeightLookup = (
  lon: number,
  lat: number,
) => number | undefined;

/**
 * React hook giving the globe-terrain height (metres above the WGS84
 * ellipsoid) under each of `points` (lon/lat in radians).
 *
 * Returns a lookup by lon/lat that yields `undefined` while the sample is
 * pending or when no terrain is available. Sampling runs again when the set of
 * points (rounded to about 1 cm) or the terrain source changes; results from
 * an earlier set or arriving after unmount are ignored.
 */
export function useGroundHeights(
  points: { lon: number; lat: number }[],
): GroundHeightLookup {
  const vizBaseUrl = useViewerStore((s) => s.vizBaseUrl);
  const [sampled, setSampled] = useState<{
    id: string;
    heights: Map<string, number | undefined>;
  }>(() => ({ id: "", heights: new Map() }));

  // Unique rounded keys, sorted so the id only changes with the set.
  const unique = useMemo(() => {
    const byKey = new Map<string, { lon: number; lat: number }>();
    for (const p of points) {
      const key = groundPointKey(p.lon, p.lat);
      if (!byKey.has(key)) byKey.set(key, p);
    }
    return new Map([...byKey].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)));
  }, [points]);
  // Heights are only served for the id they were sampled under, so values
  // from a previous point set or terrain source never show.
  const id = `${vizBaseUrl ?? ""}#${[...unique.keys()].join(";")}`;

  useEffect(() => {
    if (unique.size === 0) return;
    let cancelled = false;
    const keys = [...unique.keys()];
    void sampleGroundHeights([...unique.values()]).then((heights) => {
      if (cancelled) return;
      setSampled({ id, heights: new Map(keys.map((k, i) => [k, heights[i]])) });
    });
    return () => {
      cancelled = true;
    };
    // `unique` and `vizBaseUrl` are fully described by `id`; depending on
    // `unique` directly would re-sample whenever a new array is passed.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  const current = sampled.id === id ? sampled.heights : undefined;
  return useCallback(
    (lon: number, lat: number) => current?.get(groundPointKey(lon, lat)),
    [current],
  );
}
