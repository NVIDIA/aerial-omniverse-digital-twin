/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Panel, RadioUnit } from "@/types";

/**
 * Canonical `panel_XX` string for UI and lookup. Parquet/YAML may use a numeric panel id.
 */
export function normalizeRuPanelTypeKey(panelType: unknown): string {
  if (panelType === null || panelType === undefined) return "";
  if (typeof panelType === "number" && Number.isFinite(panelType)) {
    return `panel_${String(Math.trunc(panelType)).padStart(2, "0")}`;
  }
  const value = String(panelType).trim();
  if (/^\d+$/.test(value)) {
    const id = parseInt(value, 10);
    return `panel_${String(id).padStart(2, "0")}`;
  }
  return value;
}

export function findPanelForRuPanelType(
  panelType: unknown,
  panels: Map<number, Panel>,
): Panel | undefined {
  const key = normalizeRuPanelTypeKey(panelType);
  if (!key) return undefined;

  for (const panel of panels.values()) {
    if (panel.name === key) return panel;
  }

  const match = /^panel_(\d+)$/i.exec(key);
  return match ? panels.get(parseInt(match[1], 10)) : undefined;
}

/**
 * Pick a valid panel type for a newly created RU.
 */
export function pickPanelTypeForNewRu(
  panelType: unknown,
  panels: Map<number, Panel>,
  existingRadioUnits: Iterable<Pick<RadioUnit, "panelType">> = [],
): string {
  const requested = findPanelForRuPanelType(panelType, panels);
  if (requested) return requested.name;

  for (const ru of existingRadioUnits) {
    const existing = findPanelForRuPanelType(ru.panelType, panels);
    if (existing) return existing.name;
  }

  return Array.from(panels.values()).sort((a, b) => a.id - b.id)[0]?.name ?? "";
}
