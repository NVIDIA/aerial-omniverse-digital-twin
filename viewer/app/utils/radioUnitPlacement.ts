/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { DEFAULT_RADIO_UNIT_PROPERTIES } from "@/constants/entityDefaults";
import type { Panel, Position, RadioUnit } from "@/types";
import { pickPanelTypeForNewRu } from "./ruPanelUtils";

/**
 * Build a newly placed RU from the current scenario state.
 */
export function buildRadioUnitForPlacement(
  position: Position,
  radioUnits: Map<number, RadioUnit>,
  panels: Map<number, Panel>,
): RadioUnit {
  const existingIds = Array.from(radioUnits.keys());
  const id = existingIds.length > 0 ? Math.max(...existingIds) + 1 : 0;
  const cellId =
    Math.max(...Array.from(radioUnits.values()).map((ru) => ru.cellId), 0) + 1;
  const panelType = pickPanelTypeForNewRu(
    DEFAULT_RADIO_UNIT_PROPERTIES.panelType,
    panels,
    radioUnits.values(),
  );

  return {
    ...DEFAULT_RADIO_UNIT_PROPERTIES,
    id,
    cellId,
    position,
    panelType: panelType || DEFAULT_RADIO_UNIT_PROPERTIES.panelType,
  };
}
