/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Pure helpers for moving entities with the mouse (free drag and the
 * axis-constrained move gizmo). Used by usePickingHandlers.
 *
 * Positions are stored as a split `cartographic.height` (offset) plus
 * `terrainHeight` (ground or roof the offset is measured from); the rendered
 * position adds the entity's own `height` (antenna above the mount point for
 * an RU, reception point above the ground for a UE). The helpers here keep
 * that split intact so a horizontal move never changes an altitude and a
 * vertical move only changes the offset.
 */
import * as Cesium from "cesium";
import type {
  Position,
  RadioUnit,
  TimeIndexedPosition,
  UserEquipment,
  Waypoint,
} from "@/types";

export type DragAxis = "x" | "y" | "z";

/** Change of a position in lon/lat (radians) and height (metres). */
export interface CartographicDelta {
  dLon: number;
  dLat: number;
  dHeight: number;
}

/** Threshold below which a residual height change is treated as zero. */
const HEIGHT_EPSILON_M = 1e-6;

/**
 * Delta from `from` to `to`, locked to `axis` when given: a move along the
 * east (x) or north (y) arrow changes lon/lat only and a move along the up
 * (z) arrow changes height only. Without an axis (free drag) all three
 * components are kept.
 */
export function cartographicDelta(
  from: Cesium.Cartographic,
  to: Cesium.Cartographic,
  axis: DragAxis | null = null,
): CartographicDelta {
  const horizontal = axis !== "z";
  const vertical = axis === null || axis === "z";
  const dHeight = vertical ? to.height - from.height : 0;
  return {
    dLon: horizontal ? to.longitude - from.longitude : 0,
    dLat: horizontal ? to.latitude - from.latitude : 0,
    dHeight: Math.abs(dHeight) < HEIGHT_EPSILON_M ? 0 : dHeight,
  };
}

/** True when the delta moves nothing. */
export function isZeroDelta(delta: CartographicDelta): boolean {
  return delta.dLon === 0 && delta.dLat === 0 && delta.dHeight === 0;
}

/**
 * Where a height change lands in the stored position:
 * - "offset": `cartographic.height` (an explicit vertical move; for a UE
 *   waypoint this is the altitude offset written to YAML as `alt`)
 * - "terrain": `terrainHeight` (the ground or roof under the entity moved,
 *   the offset above it is kept)
 */
export type HeightTarget = "offset" | "terrain";

/**
 * Apply a delta to a stored position. `needsTerrainSample` and
 * `needsRoofSample` are dropped: a position the user placed is final.
 */
export function translatePosition(
  position: Position,
  delta: CartographicDelta,
  heightTarget: HeightTarget,
): Position {
  const c = position.cartographic;
  return {
    cartographic: new Cesium.Cartographic(
      c.longitude + delta.dLon,
      c.latitude + delta.dLat,
      heightTarget === "offset" ? c.height + delta.dHeight : c.height,
    ),
    terrainHeight:
      heightTarget === "terrain"
        ? (position.terrainHeight ?? 0) + delta.dHeight
        : (position.terrainHeight ?? 0),
  };
}

/**
 * Shortest RU an axis drag can produce. The RU model is drawn as a mast from
 * the mount point up to the antenna, so the height must stay positive.
 */
export const RADIO_UNIT_MIN_HEIGHT_M = 0.5;

/**
 * Move an RU with the gizmo. The mount point stays on the surface it was
 * placed on: a horizontal move shifts it in lon/lat, and a vertical move
 * changes the RU `height` (the mast length from the mount point to the
 * antenna) instead of lifting the mount off the surface, since that is the
 * only vertical degree of freedom the scenario stores for an RU.
 */
export function translateRadioUnit(
  ru: RadioUnit,
  delta: CartographicDelta,
  axis: DragAxis,
): Pick<RadioUnit, "position" | "height"> {
  if (axis === "z") {
    const current = Number.isFinite(ru.height) ? ru.height : 0;
    return {
      position: ru.position,
      height: Math.max(RADIO_UNIT_MIN_HEIGHT_M, current + delta.dHeight),
    };
  }
  return {
    position: translatePosition(
      ru.position,
      { ...delta, dHeight: 0 },
      "offset",
    ),
    height: ru.height,
  };
}

/** Rendered base of a stored position: offset plus the terrain it sits on. */
export function storedBaseHeight(position: Position): number {
  return position.cartographic.height + (position.terrainHeight ?? 0);
}

/**
 * The stored position a UE drag is anchored to: the route sample at
 * `timeIdx` (falling back to the first sample), or the first waypoint when
 * the UE has no simulated route yet.
 */
export function userEquipmentAnchor(
  ue: UserEquipment,
  timeIdx: number,
): Position | undefined {
  if (ue.positions.length > 0) {
    return (
      ue.positions.find((p) => p.timeIdx === timeIdx)?.position ??
      ue.positions[0].position
    );
  }
  return ue.waypoints[0]?.position;
}

/**
 * Move a UE rigidly: every waypoint and every route sample shifts by the
 * same delta, so the viewport, the waypoint cards, the route table and the
 * YAML waypoints all describe the same place. Route samples are absolute
 * heights, so a height change always goes into their `cartographic.height`;
 * for waypoints it goes where `waypointHeightTarget` says.
 */
export function translateUserEquipment(
  ue: UserEquipment,
  delta: CartographicDelta,
  waypointHeightTarget: HeightTarget,
): Pick<UserEquipment, "positions" | "waypoints"> {
  let waypointDelta = delta;
  if (waypointHeightTarget === "offset" && delta.dHeight < 0) {
    // The altitude offset of a waypoint is measured up from its ground and
    // cannot go below it.
    const minOffset = Math.min(
      ...ue.waypoints.map((w) => w.position.cartographic.height),
    );
    if (Number.isFinite(minOffset)) {
      waypointDelta = {
        ...delta,
        dHeight: Math.max(delta.dHeight, -Math.max(0, minOffset)),
      };
    }
  }
  const waypoints: Waypoint[] = ue.waypoints.map((w) => ({
    ...w,
    position: translatePosition(
      w.position,
      waypointDelta,
      waypointHeightTarget,
    ),
  }));
  const positions: TimeIndexedPosition[] = ue.positions.map((p) => ({
    ...p,
    position: translatePosition(p.position, waypointDelta, "offset"),
  }));
  return { positions, waypoints };
}
