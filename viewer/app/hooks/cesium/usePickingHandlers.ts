/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useRef } from "react";
import { useViewerStore } from "@/store/viewerStore";
import type { ObjectType } from "@/types";
import {
  getHighlightManager,
  isEntity,
  is3DTileFeature,
  extractEntityId,
  isRadioUnit,
  isUserEquipment,
  isScatterer,
} from "@/services/cesium";
import {
  getGizmoAxisHitByRay,
  getGizmoAxisDirection,
  getGizmoArrowLengthWorld,
  GIZMO_PIXEL_LENGTH,
  GIZMO_ORIGIN_FREE_DRAG_RADIUS_PX,
} from "@/utils/moveGizmo";
import {
  getRotateRingHitByRay,
  getAzimuthAngleFromScreen,
  getTiltAngleFromScreen,
} from "@/utils/rotateGizmo";
import {
  cartographicDelta,
  storedBaseHeight,
  translateRadioUnit,
  translateUserEquipment,
  userEquipmentAnchor,
} from "@/utils/entityDrag";
import * as Cesium from "cesium";
import { radioUnitManager } from "~/managers/radioUnitManager";
import { userEquipmentManager } from "~/managers/userEquipmentManager";
import { scattererManager } from "~/managers/scattererManager";
import { getLoadedTilesets } from "~/components/layers/TileManager";
import { TIMELINE_CONFIG } from "@/constants/timeline";
import type { Position, RadioUnit, UserEquipment } from "@/types";

/** Buildings tileset that a free-dragged RU may land on. */
const BUILDINGS_TILESET_ID = "gis_exterior";

/**
 * Minimum interval (ms) between manager notifications while an entity is
 * dragged. Each notification re-renders the properties panel and rebuilds
 * the layer, so the viewport follows the cursor every frame while the panel
 * and the layer catch up at this rate; the final state is always published
 * when the drag ends.
 */
const DRAG_NOTIFY_INTERVAL_MS = 100;
/** How far above an RU the ray that re-mounts it on the surface starts. */
const REMOUNT_RAY_START_ABOVE_M = 1000;

/**
 * State captured when a drag starts moving an RU or UE. Every move is
 * computed from this snapshot plus the cursor's total displacement, so a
 * drag never accumulates rounding and the stored position of the entity
 * (mount point / ground position) is kept apart from where it is rendered.
 */
type DragSnapshot =
  | {
      kind: "radioUnit";
      id: number;
      position: Position;
      /** RU height (mount point to antenna) when the drag began. */
      height: number;
      /** Rendered (antenna) position when the drag began. */
      rendered: Cesium.Cartographic;
    }
  | {
      kind: "userEquipment";
      id: number;
      ue: UserEquipment;
      /** Stored position the drag is anchored to (route sample or waypoint). */
      anchor: Position;
      /**
       * Ground height under the anchor. A free drag shifts the UE by the
       * change in ground, so its height above the ground (e.g. an aerial
       * UE's altitude) is kept. Null until it is known: see
       * `userEquipmentAnchorGround`.
       */
      anchorGround: number | null;
      /** Rendered (reception point) position when the drag began. */
      rendered: Cesium.Cartographic;
    };

// Helper to check if object is a Cesium Entity (not null and not 3D tile feature)
const isCesiumEntity = (obj: any): obj is Cesium.Entity => isEntity(obj);

// Helper to check if object is a 3D tile feature
const isCesium3DTileFeature = (obj: any): obj is Cesium.Cesium3DTileFeature =>
  is3DTileFeature(obj);

// Helper to check if object is draggable (radio units, outdoor manual user
// equipment, and scatterers)
const isObjectDraggable = (obj: any): boolean => {
  if (!obj || !(obj instanceof window.Cesium.Entity)) {
    return false;
  }
  if (isUserEquipment(obj)) {
    const ueId = extractUserEquipmentId(obj.id);
    return ueId != null && userEquipmentManager.canDrag(ueId);
  }
  return isRadioUnit(obj) || isScatterer(obj);
};

// Helper to check if object is rotatable (RU only – orientation / mech_azimuth / mech_tilt)
const isObjectRotatable = (obj: any): boolean => {
  if (!obj || !(obj instanceof window.Cesium.Entity)) return false;
  return isRadioUnit(obj);
};

// Helper to extract radio unit ID from entity ID
const extractRadioUnitId = (entityId: string): number | null =>
  extractEntityId(entityId, "ru");

// Helper to extract user equipment ID from entity ID
const extractUserEquipmentId = (entityId: string): number | null =>
  extractEntityId(entityId, "ue");

// Helper to extract scatterer ID from entity ID
const extractScattererId = (entityId: string): number | null =>
  extractEntityId(entityId, "scatterer");

/** Derive the current time index from the Cesium clock. */
function getCurrentTimeIndex(viewer: any): number {
  const secondsFromBase = Cesium.JulianDate.secondsDifference(
    viewer.clock.currentTime,
    TIMELINE_CONFIG.baseTime,
  );
  return Math.round(secondsFromBase / TIMELINE_CONFIG.timeStep);
}

/**
 * Update a SampledPositionProperty on an entity at the current clock time.
 * Uses the module-level Cesium import (same one the layers use to create the SampledPositionProperty)
 * to avoid cross-module instanceof mismatches with window.Cesium.
 */
function updateSampledPositionAtTime(
  entity: Cesium.Entity,
  viewer: any,
  cartographic: Cesium.Cartographic,
) {
  const posProp = entity.position as any;
  if (!posProp || typeof posProp.addSample !== "function") {
    return;
  }
  const timeIdx = getCurrentTimeIndex(viewer);
  const julianTime = Cesium.JulianDate.addSeconds(
    TIMELINE_CONFIG.baseTime,
    timeIdx * TIMELINE_CONFIG.timeStep,
    new Cesium.JulianDate(),
  );
  const cartesian = Cesium.Cartesian3.fromRadians(
    cartographic.longitude,
    cartographic.latitude,
    cartographic.height,
  );
  posProp.addSample(julianTime, cartesian);
}

interface PickingHandlersOptions {
  viewer: any | null;
  onCursorPositionChange: (
    position: { longitude: number; latitude: number; altitude: number } | null,
  ) => void;
}

/**
 * Manages all picking interactions (click and hover) for buildings, entities, and terrain
 */
export const usePickingHandlers = ({
  viewer,
  onCursorPositionChange,
}: PickingHandlersOptions) => {
  const lastHoverTimeRef = useRef(0);
  const lastDragTimeRef = useRef(0);
  const isMouseDownRef = useRef(false);
  /** Fixed axis line for the duration of an axis drag (so motion stays on one line). */
  const axisDragLineRef = useRef<{
    origin: Cesium.Cartesian3;
    direction: Cesium.Cartesian3;
  } | null>(null);
  /** Axis we're constraining to during this drag (ref so first MOUSE_MOVE sees it before store updates). */
  const axisDragAxisRef = useRef<"x" | "y" | "z" | null>(null);
  /** Screen position when axis drag started; object stays put until mouse moves past this threshold. */
  const axisDragStartScreenRef = useRef<Cesium.Cartesian2 | null>(null);
  /** Screen position at left-down; used to avoid moving object on selection click. */
  const leftDownScreenRef = useRef<Cesium.Cartesian2 | null>(null);
  /** True when this pointer down selected an object; skip free-drag position update until mouse moves past threshold. */
  const didSelectOnThisDownRef = useRef(false);
  /** Screen-space unit direction of the axis at drag start (so delta-based drag never flips). */
  const axisScreenDirRef = useRef<Cesium.Cartesian2 | null>(null);
  /** Saved SampledPositionProperty during UE/Scatterer drag so we can set position directly for 1:1 cursor tracking. */
  const savedPositionPropertyRef = useRef<any>(null);
  /** Entity state at the start of the current RU/UE drag; null when no drag has moved anything yet. */
  const dragSnapshotRef = useRef<DragSnapshot | null>(null);
  /** Time of the last manager notification during the current drag. */
  const lastDragNotifyRef = useRef(0);
  /** Translated UE state not yet published to the manager (throttled). */
  const pendingUeDragRef = useRef<
    ({ id: number } & Pick<UserEquipment, "positions" | "waypoints">) | null
  >(null);
  /** Rotate drag: ring being dragged (azimuth | tilt). */
  const rotateDragRingRef = useRef<"azimuth" | "tilt" | null>(null);
  /** Rotate drag: screen angle at mouse down (for delta). */
  const rotateDragStartAngleRef = useRef<number>(0);
  /** Rotate drag: RU mechAzimuth at mouse down. */
  const rotateDragStartRuAzimuthRef = useRef<number>(0);
  /** Rotate drag: RU mechTilt at mouse down. */
  const rotateDragStartRuTiltRef = useRef<number>(0);

  const {
    setSelectedObject,
    setHoveredObject,
    setActiveRightTab,
    setDraggingObject,
    stopDraggingObject,
    setDraggingGizmoAxis,
    setHoveredGizmoAxis,
    setDraggingRotateRing,
    setHoveredRotateRing,
    creatingEntityType,
  } = useViewerStore();

  useEffect(() => {
    if (!viewer?.scene || !window.Cesium) return;

    const Cesium = window.Cesium;

    // Helper function to parse entity ID and extract type and unique ID
    function parseEntityType(
      entityIdString: string,
    ): "radioUnit" | "userEquipment" | "scatterer" | null {
      if (!entityIdString) return null;

      // Pattern: {type}-{id} or {type}-{subtype}-{id}
      const parts = entityIdString.split("-");

      if (parts.length < 2) return null;

      // Map entity prefixes to their types
      const typeMap: {
        [key: string]: "radioUnit" | "userEquipment" | "scatterer";
      } = {
        ru: "radioUnit",
        ue: "userEquipment",
        scatterer: "scatterer",
      };

      const prefix = parts[0];
      const entityType = typeMap[prefix];

      if (!entityType) return null;

      return entityType;
    }

    // Gizmo axis IDs from MoveGizmoLayer – picking one starts axis-constrained move
    const GIZMO_IDS: Record<string, "x" | "y" | "z"> = {
      __move_gizmo_x__: "x",
      __move_gizmo_y__: "y",
      __move_gizmo_z__: "z",
    };

    // Rotate gizmo IDs from RotateGizmoLayer – picking one starts ring-constrained rotate
    const ROTATE_GIZMO_IDS: Record<string, "azimuth" | "tilt"> = {
      __rotate_gizmo_azimuth__: "azimuth",
      __rotate_gizmo_tilt__: "tilt",
    };

    // Max screen distance (px) from selected entity to allow starting axis drag. If the click is
    // farther, we treat it as "clicked another object" (e.g. viewport loading can make pick return the wrong entity).
    const MAX_SCREEN_DISTANCE_TO_START_AXIS_DRAG_PX = 80;

    // Min movement (px) from left-down position before we apply a free-drag position update. Avoids
    // moving the object when the user does a quick select (down/up) then clicks elsewhere; only an intentional drag moves.
    const FREE_DRAG_MOVE_THRESHOLD_PX = 12;

    // LEFT DOWN handler - Start dragging if object is selected
    const handleLeftDown = (event: any) => {
      // Skip if in creation mode - GhostPreviewLayer handles this
      const currentState = useViewerStore.getState();
      if (currentState.creatingEntityType) {
        return;
      }

      isMouseDownRef.current = true;
      leftDownScreenRef.current = Cesium.Cartesian2.clone(event.position);
      didSelectOnThisDownRef.current = false;

      const object = viewer.scene.pick(event.position);
      const selected = currentState.selectedObject;
      // For entities, scene.pick returns { id: Entity }; for 3D tiles it returns a Cesium3DTileFeature directly.
      // Extract the Entity reference and a string ID for comparisons.
      const pickedRef = Cesium.defined(object) ? object.id : undefined;
      const pickedStringId: string | undefined =
        typeof pickedRef === "string"
          ? pickedRef
          : pickedRef != null && typeof (pickedRef as any).id === "string"
            ? (pickedRef as any).id
            : undefined;
      const pickedIsEntity = isCesiumEntity(pickedRef);
      const selectedId =
        selected == null
          ? null
          : typeof selected === "string"
            ? selected
            : (selected as any)?.id;

      // When rotate tool is on and we have a selected RU: try to start rotate drag on a ring.
      if (currentState.rotateToolEnabled && isObjectRotatable(selected)) {
        const selectedEntity =
          typeof selected === "string"
            ? (viewer.entities.getById(selected) ?? null)
            : selected;
        const pos =
          selectedEntity && isCesiumEntity(selectedEntity)
            ? selectedEntity.position?.getValue(Cesium.JulianDate.now())
            : undefined;
        const ruId = pos
          ? extractRadioUnitId((selected as any)?.id ?? selected)
          : null;
        const ru = ruId != null ? radioUnitManager.get(ruId) : undefined;

        if (pos && ru) {
          let ring: "azimuth" | "tilt" | null = null;
          if (pickedStringId != null && ROTATE_GIZMO_IDS[pickedStringId]) {
            ring = ROTATE_GIZMO_IDS[pickedStringId];
          } else {
            ring = getRotateRingHitByRay(
              viewer,
              event.position,
              pos,
              ru.mechAzimuth ?? 0,
              ru.mechTilt ?? 0,
            );
          }

          if (ring) {
            viewer.scene.screenSpaceCameraController.enableInputs = false;
            setDraggingRotateRing(ring);
            setDraggingObject(selectedEntity ?? selected);
            rotateDragRingRef.current = ring;
            if (ring === "azimuth") {
              rotateDragStartAngleRef.current = getAzimuthAngleFromScreen(
                viewer,
                event.position,
                pos,
              );
              rotateDragStartRuAzimuthRef.current = ru.mechAzimuth ?? 0;
              rotateDragStartRuTiltRef.current = ru.mechTilt ?? 0;
            } else {
              rotateDragStartAngleRef.current = getTiltAngleFromScreen(
                viewer,
                event.position,
                pos,
                ru.mechAzimuth ?? 0,
              );
              rotateDragStartRuAzimuthRef.current = ru.mechAzimuth ?? 0;
              rotateDragStartRuTiltRef.current = ru.mechTilt ?? 0;
            }
            return;
          }
        }
      }

      // When move tool is on and we have a selected entity: try to start axis drag only if we
      // actually picked the selected entity or a gizmo. If pick returned nothing (e.g. viewport
      // still loading), do not start axis drag so we don't move the RU when the user clicked a UE.
      if (currentState.moveToolEnabled && isObjectDraggable(selected)) {
        // Preemptively block camera pan/rotate so the controller can't start
        // tracking on this LEFT_DOWN before we decide whether to drag.
        viewer.scene.screenSpaceCameraController.enableInputs = false;

        // Treat pick on UE path (ue-path-X) as pick on the UE (ue-X) so drag works when path is on top
        const effectivePickedId =
          pickedStringId != null && pickedStringId.startsWith("ue-path-")
            ? "ue-" + pickedStringId.replace("ue-path-", "")
            : (pickedStringId ?? null);

        const pickedIsSelected =
          Cesium.defined(object) &&
          effectivePickedId != null &&
          selectedId === effectivePickedId;
        const pickedIsGizmo =
          pickedStringId != null && !!GIZMO_IDS[pickedStringId];
        const mayStartAxisDrag = pickedIsSelected || pickedIsGizmo;

        if (!mayStartAxisDrag) {
          // Fall through so we can change selection or clear selection
        } else {
          // Always resolve entity from the viewer by ID so we never use a stale reference
          const selectedEntity =
            typeof selected === "string"
              ? (viewer.entities.getById(selected) ?? null)
              : isCesiumEntity(selected) && (selected as any).id != null
                ? (viewer.entities.getById(String((selected as any).id)) ??
                  selected)
                : selected;
          if (selectedEntity && selectedEntity !== selected) {
            useViewerStore.getState().setSelectedObject(selectedEntity as any);
          }
          const time = viewer.clock.currentTime;
          const pos =
            selectedEntity && isCesiumEntity(selectedEntity)
              ? selectedEntity.position?.getValue(time)
              : undefined;
          if (pos) {
            // Only start axis drag when the click is near the selected entity on screen.
            // When the viewport is still loading, pick can return the wrong entity (e.g. RU when user clicked UE);
            // requiring proximity avoids moving the RU when the user actually clicked elsewhere.
            const entityScreenPos =
              Cesium.SceneTransforms.worldToWindowCoordinates(
                viewer.scene,
                pos,
                new Cesium.Cartesian2(),
              );
            const clickDistPx =
              entityScreenPos &&
              Cesium.Cartesian2.distance(event.position, entityScreenPos);
            const clickNearEntity =
              typeof clickDistPx === "number" &&
              clickDistPx <= MAX_SCREEN_DISTANCE_TO_START_AXIS_DRAG_PX;

            if (!clickNearEntity) {
              // Fall through so we can change selection or clear
            } else {
              let axis: "x" | "y" | "z" | null = null;
              if (pickedIsGizmo && pickedStringId) {
                axis = GIZMO_IDS[pickedStringId] ?? null;
              } else {
                axis = getGizmoAxisHitByRay(viewer, event.position, pos);
              }
              if (axis) {
                axisDragAxisRef.current = axis;
                axisDragStartScreenRef.current = Cesium.Cartesian2.clone(
                  event.position,
                );
                setDraggingGizmoAxis(axis);
                setDraggingObject(selectedEntity ?? selected);
                const axisDir = getGizmoAxisDirection(pos, axis);
                axisDragLineRef.current = {
                  origin: Cesium.Cartesian3.clone(pos),
                  direction: axisDir,
                };
                const oScreen = Cesium.SceneTransforms.worldToWindowCoordinates(
                  viewer.scene,
                  pos,
                  new Cesium.Cartesian2(),
                );
                const endWorld = Cesium.Cartesian3.add(
                  pos,
                  Cesium.Cartesian3.multiplyByScalar(
                    axisDir,
                    1,
                    new Cesium.Cartesian3(),
                  ),
                  new Cesium.Cartesian3(),
                );
                const eScreen = Cesium.SceneTransforms.worldToWindowCoordinates(
                  viewer.scene,
                  endWorld,
                  new Cesium.Cartesian2(),
                );
                if (oScreen && eScreen) {
                  const d = Cesium.Cartesian2.subtract(
                    eScreen,
                    oScreen,
                    new Cesium.Cartesian2(),
                  );
                  const len = Cesium.Cartesian2.magnitude(d);
                  axisScreenDirRef.current =
                    len >= 1e-5
                      ? Cesium.Cartesian2.normalize(d, new Cesium.Cartesian2())
                      : null;
                } else {
                  axisScreenDirRef.current = null;
                }
                return;
              }
              // No axis hit – clicked on selected entity body (or gizmo
              // near origin) → start free drag instead of axis-constrained
              if (pickedIsSelected || pickedIsGizmo) {
                didSelectOnThisDownRef.current = true;
                setDraggingObject(selectedEntity ?? selected);
                return;
              }
            }
          }
        }

        // No drag started – re-enable camera for normal interaction
        viewer.scene.screenSpaceCameraController.enableInputs = true;
      }

      // Click on move gizmo entity (if it was pickable) – only when move tool is enabled
      if (
        pickedStringId != null &&
        GIZMO_IDS[pickedStringId] &&
        currentState.moveToolEnabled
      ) {
        if (isObjectDraggable(selected)) {
          const selectedEntityResolved =
            typeof selected === "string"
              ? (viewer.entities.getById(selected) ?? null)
              : isCesiumEntity(selected) && (selected as any).id != null
                ? (viewer.entities.getById(String((selected as any).id)) ??
                  selected)
                : selected;
          if (selectedEntityResolved && selectedEntityResolved !== selected) {
            useViewerStore
              .getState()
              .setSelectedObject(selectedEntityResolved as any);
          }
          const time = viewer.clock.currentTime;
          const pos = isCesiumEntity(selectedEntityResolved)
            ? selectedEntityResolved.position?.getValue(time)
            : undefined;

          // If click is in the origin exclusion zone, start free drag instead of axis drag
          if (pos) {
            const originScreen =
              Cesium.SceneTransforms.worldToWindowCoordinates(
                viewer.scene,
                pos,
                new Cesium.Cartesian2(),
              );
            if (originScreen) {
              const dist2 = Cesium.Cartesian2.distanceSquared(
                event.position,
                originScreen,
              );
              if (
                dist2 <
                GIZMO_ORIGIN_FREE_DRAG_RADIUS_PX *
                  GIZMO_ORIGIN_FREE_DRAG_RADIUS_PX
              ) {
                didSelectOnThisDownRef.current = true;
                setDraggingObject(selectedEntityResolved);
                viewer.scene.screenSpaceCameraController.enableInputs = false;
                return;
              }
            }
          }

          const axis = GIZMO_IDS[pickedStringId];
          axisDragAxisRef.current = axis;
          axisDragStartScreenRef.current = Cesium.Cartesian2.clone(
            event.position,
          );
          setDraggingGizmoAxis(axis);
          setDraggingObject(selectedEntityResolved);
          viewer.scene.screenSpaceCameraController.enableInputs = false;
          if (pos) {
            const axisDir = getGizmoAxisDirection(pos, axis);
            axisDragLineRef.current = {
              origin: Cesium.Cartesian3.clone(pos),
              direction: axisDir,
            };
            const oScreen = Cesium.SceneTransforms.worldToWindowCoordinates(
              viewer.scene,
              pos,
              new Cesium.Cartesian2(),
            );
            const endWorld = Cesium.Cartesian3.add(
              pos,
              Cesium.Cartesian3.multiplyByScalar(
                axisDir,
                1,
                new Cesium.Cartesian3(),
              ),
              new Cesium.Cartesian3(),
            );
            const eScreen = Cesium.SceneTransforms.worldToWindowCoordinates(
              viewer.scene,
              endWorld,
              new Cesium.Cartesian2(),
            );
            if (oScreen && eScreen) {
              const d = Cesium.Cartesian2.subtract(
                eScreen,
                oScreen,
                new Cesium.Cartesian2(),
              );
              const len = Cesium.Cartesian2.magnitude(d);
              axisScreenDirRef.current =
                len >= 1e-5
                  ? Cesium.Cartesian2.normalize(d, new Cesium.Cartesian2())
                  : null;
            } else {
              axisScreenDirRef.current = null;
            }
          } else {
            axisDragLineRef.current = null;
            axisScreenDirRef.current = null;
          }
        }
        return;
      }

      // Only the select tool gates new-object selection. The move tool's drag
      // interactions with the already-selected object are handled above.
      if (!currentState.selectToolEnabled) {
        return;
      }

      const isPickedGizmo =
        pickedStringId != null &&
        (GIZMO_IDS[pickedStringId] || ROTATE_GIZMO_IDS[pickedStringId]);

      const findNonGizmoFromDrill = (): ObjectType | null => {
        const drilled = viewer.scene.drillPick(event.position);
        const nonGizmo = drilled.find((item: any) => {
          const ref = item.id ?? item.primitive?.id ?? item;
          const id =
            typeof ref === "string"
              ? ref
              : ref != null && typeof (ref as any).id === "string"
                ? (ref as any).id
                : undefined;
          return id != null && !GIZMO_IDS[id] && !ROTATE_GIZMO_IDS[id];
        });
        if (!nonGizmo) return null;
        const ref = nonGizmo.id ?? nonGizmo.primitive?.id ?? nonGizmo;
        return isCesium3DTileFeature(ref) ? ref : (ref as ObjectType);
      };

      let objectToSelect: ObjectType | null = null;

      if (!Cesium.defined(object)) {
        if (currentState.rotateToolEnabled || currentState.moveToolEnabled) {
          objectToSelect = findNonGizmoFromDrill();
        }
        if (objectToSelect == null) {
          setSelectedObject(null);
          setHoveredObject(null);
          return;
        }
      } else if (isPickedGizmo) {
        objectToSelect = findNonGizmoFromDrill();
        if (objectToSelect == null) return;
      } else if (
        isCesium3DTileFeature(object) &&
        (
          object.tileset as Cesium.Cesium3DTileset & {
            _selectable?: boolean;
          }
        )?._selectable === false
      ) {
        return;
      } else {
        objectToSelect = isCesium3DTileFeature(object)
          ? object
          : (pickedRef as ObjectType);
      }

      setActiveRightTab("Entities");

      const highlightManager = getHighlightManager(viewer);
      if (!highlightManager) return;

      // Clear any hover highlight before selection
      highlightManager.unhighlightHoveredObject();

      didSelectOnThisDownRef.current = true;
      setSelectedObject(objectToSelect);
    };

    // LEFT UP handler - Finish dragging if in drag mode
    const handleLeftUp = () => {
      isMouseDownRef.current = false;
      const currentState = useViewerStore.getState();
      if (currentState.draggingObject) {
        didSelectOnThisDownRef.current = false;
      }
      // else leave didSelectOnThisDownRef so LEFT_CLICK can avoid clearing a just-selected RU

      if (currentState.draggingObject) {
        const draggingObject = currentState.draggingObject;

        if (isCesiumEntity(draggingObject)) {
          const entityType = parseEntityType(draggingObject.id);

          if (entityType === "scatterer") {
            // Restore the SampledPositionProperty and commit the final sample
            if (savedPositionPropertyRef.current) {
              const finalPos = draggingObject.position?.getValue(
                Cesium.JulianDate.now(),
              );
              draggingObject.position = savedPositionPropertyRef.current;
              if (finalPos) {
                updateSampledPositionAtTime(
                  draggingObject,
                  viewer,
                  Cesium.Cartographic.fromCartesian(finalPos),
                );
              }
            }
            scattererManager.setAll(scattererManager.getAll());
          } else {
            // RU / UE: the manager already holds the dragged state (the
            // last move may have been skipped by the notification throttle,
            // so publish it once more). The layers rebuild the entity from
            // the manager, which also replaces the temporary constant
            // position used while dragging.
            publishDragState(true);
            const snapshot = dragSnapshotRef.current;
            const axis =
              currentState.draggingGizmoAxis ?? axisDragAxisRef.current;
            if (
              snapshot?.kind === "radioUnit" &&
              (axis === "x" || axis === "y")
            ) {
              remountRadioUnitOnSurface(snapshot.id);
            }
          }
          savedPositionPropertyRef.current = null;
          viewer.scene.requestRender();
        }

        dragSnapshotRef.current = null;
        axisDragAxisRef.current = null;
        axisDragStartScreenRef.current = null;
        axisScreenDirRef.current = null;
        setDraggingGizmoAxis(null);
        axisDragLineRef.current = null;
        rotateDragRingRef.current = null;
        setDraggingRotateRing(null);
        stopDraggingObject();

        // Re-enable camera movement after dragging
        viewer.scene.screenSpaceCameraController.enableInputs = true;
        return;
      }
    };

    // LEFT CLICK handler - For normal selections and adding
    const handleLeftClick = (event: any) => {
      // Skip if in creation mode - GhostPreviewLayer handles this
      if (useViewerStore.getState().creatingEntityType) {
        return;
      }

      // Skip click handling if we just finished dragging
      if (useViewerStore.getState().draggingObject) {
        return;
      }

      handleNormalClick(event);
    };

    // MOUSE MOVE handler
    const handleMouseMove = (event: any) => {
      const currentState = useViewerStore.getState();
      const now = Date.now();

      // Skip hover handling if in creation mode - GhostPreviewLayer handles this
      if (currentState.creatingEntityType) {
        // Still update cursor position
        if (now - lastHoverTimeRef.current >= 100) {
          lastHoverTimeRef.current = now;
          onCursorPositionChange(getCursorPositionDegrees(event));
        }
        return;
      }

      // Handle dragging only when we actually started an axis, ring, or free drag (LEFT_DOWN picked axis/ring/object/origin).
      const selectedObject = currentState.selectedObject;
      const isRotateDrag = !!(
        currentState.draggingRotateRing ?? rotateDragRingRef.current
      );
      const isAxisDrag = !!(
        currentState.draggingGizmoAxis ?? axisDragAxisRef.current
      );
      const isFreeDrag =
        isMouseDownRef.current &&
        currentState.draggingObject &&
        !isRotateDrag &&
        !isAxisDrag;
      if (
        isMouseDownRef.current &&
        (isRotateDrag || isAxisDrag || isFreeDrag)
      ) {
        setDraggingObject(selectedObject);
        viewer.scene.screenSpaceCameraController.enableInputs = false;

        if (isRotateDrag) {
          if (now - lastDragTimeRef.current >= 0) {
            lastDragTimeRef.current = now;
            handleRotateDragging(event);
          }
        } else if (isAxisDrag || isFreeDrag) {
          const throttleMs = 0;
          if (now - lastDragTimeRef.current >= throttleMs) {
            lastDragTimeRef.current = now;
            handleObjectDragging(event);
          }
        }
      } else {
        // Update gizmo hover highlight when move tool is on and not dragging
        if (
          currentState.moveToolEnabled &&
          !currentState.draggingObject &&
          isObjectDraggable(selectedObject)
        ) {
          const pos = isCesiumEntity(selectedObject)
            ? selectedObject.position?.getValue(Cesium.JulianDate.now())
            : undefined;
          if (pos) {
            const axis = getGizmoAxisHitByRay(viewer, event.endPosition, pos);
            setHoveredGizmoAxis(axis);
          } else {
            setHoveredGizmoAxis(null);
          }
        } else {
          setHoveredGizmoAxis(null);
        }
        // Update rotate ring hover when rotate tool is on and not dragging
        if (
          currentState.rotateToolEnabled &&
          !currentState.draggingObject &&
          isObjectRotatable(selectedObject)
        ) {
          const pos = isCesiumEntity(selectedObject)
            ? selectedObject.position?.getValue(Cesium.JulianDate.now())
            : undefined;
          const ruId = pos
            ? extractRadioUnitId((selectedObject as any)?.id)
            : null;
          const ru = ruId != null ? radioUnitManager.get(ruId) : undefined;
          if (pos && ru) {
            const ring = getRotateRingHitByRay(
              viewer,
              event.endPosition,
              pos,
              ru.mechAzimuth ?? 0,
              ru.mechTilt ?? 0,
            );
            setHoveredRotateRing(ring);
          } else {
            setHoveredRotateRing(null);
          }
        } else {
          setHoveredRotateRing(null);
        }
        if (currentState.selectToolEnabled && !isMouseDownRef.current) {
          handleHover(event);
        }
      }

      // Throttle hover handling
      if (now - lastHoverTimeRef.current < 100) return;
      lastHoverTimeRef.current = now;
      onCursorPositionChange(getCursorPositionDegrees(event));
    };

    viewer.cesiumWidget.screenSpaceEventHandler.setInputAction(
      handleLeftDown,
      Cesium.ScreenSpaceEventType.LEFT_DOWN,
    );

    viewer.cesiumWidget.screenSpaceEventHandler.setInputAction(
      handleLeftUp,
      Cesium.ScreenSpaceEventType.LEFT_UP,
    );

    viewer.cesiumWidget.screenSpaceEventHandler.setInputAction(
      handleLeftClick,
      Cesium.ScreenSpaceEventType.LEFT_CLICK,
    );

    viewer.cesiumWidget.screenSpaceEventHandler.setInputAction(
      handleMouseMove,
      Cesium.ScreenSpaceEventType.MOUSE_MOVE,
    );

    function handleNormalClick(event: any) {
      const currentState = useViewerStore.getState();
      if (!currentState.selectToolEnabled) {
        return;
      }

      const pickedObject = viewer.scene.pick(event.position);

      if (!Cesium.defined(pickedObject)) {
        // Don't clear when we just selected (LEFT_DOWN set didSelectOnThisDownRef).
        if (didSelectOnThisDownRef.current) {
          didSelectOnThisDownRef.current = false;
          return;
        }
        // With rotate/move tool on, pick often returns nothing (gizmo/timing); don't clear an RU selection.
        if (
          (currentState.rotateToolEnabled || currentState.moveToolEnabled) &&
          isObjectRotatable(currentState.selectedObject)
        ) {
          return;
        }
        handleEmptySpaceClick();
      } else {
        didSelectOnThisDownRef.current = false;
      }
    }

    function handleEmptySpaceClick() {
      // Setting to null will automatically clear highlights via the store action
      setSelectedObject(null);
    }

    /** Rotate drag: update RU orientation from ring drag (azimuth or tilt). */
    function handleRotateDragging(event: any) {
      const draggingObject = useViewerStore.getState().draggingObject;
      const ring =
        useViewerStore.getState().draggingRotateRing ??
        rotateDragRingRef.current;
      if (!draggingObject || !isCesiumEntity(draggingObject) || !ring) return;

      const ruId = extractRadioUnitId(draggingObject.id);
      if (ruId == null) return;
      const ru = radioUnitManager.get(ruId);
      if (ru == null) return;

      const pos = draggingObject.position?.getValue(Cesium.JulianDate.now());
      if (!pos) return;

      const screenPos = event.endPosition ?? event.position;
      if (!screenPos) return;

      let newAzimuth = ru.mechAzimuth ?? 0;
      let newTilt = ru.mechTilt ?? 0;

      if (ring === "azimuth") {
        const currentAngle = getAzimuthAngleFromScreen(viewer, screenPos, pos);
        const delta = currentAngle - rotateDragStartAngleRef.current;
        newAzimuth = rotateDragStartRuAzimuthRef.current - delta;
        newAzimuth = ((newAzimuth % 360) + 360) % 360;
        newTilt = rotateDragStartRuTiltRef.current;
      } else {
        const currentAngle = getTiltAngleFromScreen(
          viewer,
          screenPos,
          pos,
          ru.mechAzimuth ?? 0,
        );
        let delta = currentAngle - rotateDragStartAngleRef.current;
        // getTiltAngleFromScreen returns -180..180; normalize delta so crossing ±180° is continuous
        while (delta > 180) delta -= 360;
        while (delta < -180) delta += 360;
        newTilt = rotateDragStartRuTiltRef.current - delta;
        newTilt = ((newTilt % 360) + 360) % 360;
        newAzimuth = rotateDragStartRuAzimuthRef.current;
      }

      const orientation = Cesium.HeadingPitchRoll.fromDegrees(
        newAzimuth,
        newTilt,
        0,
      );
      radioUnitManager.update(ruId, {
        orientation,
        mechAzimuth: newAzimuth,
        mechTilt: newTilt,
      });
      viewer.scene.requestRender();
    }

    /** Axis drag: use screen delta along axis direction so movement never flips (e.g. Z up no longer goes down at top of screen). */
    function getAxisConstrainedPosition(
      event: any,
      axisOrigin: Cesium.Cartesian3,
      axisDir: Cesium.Cartesian3,
    ): Cesium.Cartesian3 | null {
      const screenPos = event.endPosition ?? event.position;
      if (!screenPos) return null;
      const startScreen = axisDragStartScreenRef.current;
      const axisScreenDir = axisScreenDirRef.current;
      if (startScreen && axisScreenDir) {
        const deltaScreen = Cesium.Cartesian2.dot(
          Cesium.Cartesian2.subtract(
            screenPos,
            startScreen,
            new Cesium.Cartesian2(),
          ),
          axisScreenDir,
        );
        const metersPerPixel =
          getGizmoArrowLengthWorld(viewer, axisOrigin) / GIZMO_PIXEL_LENGTH;
        let tAxis = deltaScreen * metersPerPixel;
        const cameraDistance = Cesium.Cartesian3.distance(
          viewer.camera.positionWC,
          axisOrigin,
        );
        const maxDisplacement = Math.max(cameraDistance * 0.5, 1000);
        tAxis = Math.max(-maxDisplacement, Math.min(maxDisplacement, tAxis));
        return Cesium.Cartesian3.add(
          axisOrigin,
          Cesium.Cartesian3.multiplyByScalar(
            axisDir,
            tAxis,
            new Cesium.Cartesian3(),
          ),
          new Cesium.Cartesian3(),
        );
      }
      const ray = viewer.camera.getPickRay(screenPos);
      if (!ray) return null;
      const O = ray.origin;
      const D = ray.direction;
      const cameraDir = viewer.camera.direction;
      const N = Cesium.Cartesian3.cross(
        axisDir,
        cameraDir,
        new Cesium.Cartesian3(),
      );
      const denom = Cesium.Cartesian3.dot(D, N);
      if (Math.abs(denom) < 1e-6) return null;
      const t =
        Cesium.Cartesian3.dot(
          Cesium.Cartesian3.subtract(axisOrigin, O, new Cesium.Cartesian3()),
          N,
        ) / denom;
      if (t < 0) return null;
      if (t > 1e6) return null; // avoid huge jump when ray nearly parallel to plane
      const planeHit = Cesium.Cartesian3.add(
        O,
        Cesium.Cartesian3.multiplyByScalar(D, t, new Cesium.Cartesian3()),
        new Cesium.Cartesian3(),
      );
      let tAxis = Cesium.Cartesian3.dot(
        Cesium.Cartesian3.subtract(
          planeHit,
          axisOrigin,
          new Cesium.Cartesian3(),
        ),
        axisDir,
      );
      // Clamp tAxis so the object doesn't shoot to infinity when axis is near-parallel to view (e.g. Z up)
      const cameraDistance = Cesium.Cartesian3.distance(
        viewer.camera.positionWC,
        axisOrigin,
      );
      const maxDisplacement = Math.max(cameraDistance * 0.5, 1000);
      tAxis = Math.max(-maxDisplacement, Math.min(maxDisplacement, tAxis));
      return Cesium.Cartesian3.add(
        axisOrigin,
        Cesium.Cartesian3.multiplyByScalar(
          axisDir,
          tAxis,
          new Cesium.Cartesian3(),
        ),
        new Cesium.Cartesian3(),
      );
    }

    /**
     * Push the dragged UE state to its manager. Throttled unless `force`, so
     * the panel and the layer follow the drag without rebuilding on every
     * mouse move; the final move is always published on LEFT_UP.
     */
    function publishDragState(force: boolean) {
      const pending = pendingUeDragRef.current;
      if (!pending) return;
      const now = Date.now();
      if (!force && now - lastDragNotifyRef.current < DRAG_NOTIFY_INTERVAL_MS) {
        return;
      }
      lastDragNotifyRef.current = now;
      userEquipmentManager.update(pending.id, {
        positions: pending.positions,
        waypoints: pending.waypoints,
      });
      if (force) pendingUeDragRef.current = null;
    }

    function clonePosition(position: Position): Position {
      return {
        cartographic: Cesium.Cartographic.clone(position.cartographic),
        terrainHeight: position.terrainHeight ?? 0,
      };
    }

    /** Rendered position of a stored position raised by the entity height. */
    function renderedCartographic(
      position: Position,
      entityHeight: number,
    ): Cesium.Cartographic {
      return new Cesium.Cartographic(
        position.cartographic.longitude,
        position.cartographic.latitude,
        storedBaseHeight(position) + entityHeight,
      );
    }

    /**
     * Snapshot of the RU when its drag starts. `axisOrigin` is the rendered
     * position the gizmo axis passes through, when this is an axis drag.
     */
    function ensureRadioUnitSnapshot(
      ru: RadioUnit,
      axisOrigin: Cesium.Cartographic | null,
    ): Extract<DragSnapshot, { kind: "radioUnit" }> {
      const current = dragSnapshotRef.current;
      if (current?.kind === "radioUnit" && current.id === ru.id) return current;
      const height = Number.isFinite(ru.height) ? ru.height : 0;
      const snapshot: DragSnapshot = {
        kind: "radioUnit",
        id: ru.id,
        position: clonePosition(ru.position),
        height,
        rendered: axisOrigin ?? renderedCartographic(ru.position, height),
      };
      dragSnapshotRef.current = snapshot;
      lastDragNotifyRef.current = 0;
      return snapshot;
    }

    /**
     * Snapshot of the UE when its drag starts, or null when the UE has
     * neither a route sample nor a waypoint to anchor the drag to.
     */
    function ensureUserEquipmentSnapshot(
      ue: UserEquipment,
      axisOrigin: Cesium.Cartographic | null,
    ): Extract<DragSnapshot, { kind: "userEquipment" }> | null {
      const current = dragSnapshotRef.current;
      if (current?.kind === "userEquipment" && current.id === ue.id) {
        return current;
      }
      const anchor = userEquipmentAnchor(ue, getCurrentTimeIndex(viewer));
      if (!anchor) return null;
      const snapshot: DragSnapshot = {
        kind: "userEquipment",
        id: ue.id,
        ue: {
          ...ue,
          positions: ue.positions.map((p) => ({
            ...p,
            position: clonePosition(p.position),
          })),
          waypoints: ue.waypoints.map((w) => ({
            ...w,
            position: clonePosition(w.position),
          })),
        },
        anchor: clonePosition(anchor),
        anchorGround: userEquipmentAnchorGround(ue, anchor),
        rendered:
          axisOrigin ??
          renderedCartographic(
            anchor,
            Number.isFinite(ue.height) ? ue.height : 0,
          ),
      };
      dragSnapshotRef.current = snapshot;
      pendingUeDragRef.current = null;
      lastDragNotifyRef.current = 0;
      return snapshot;
    }

    /**
     * Ground under a UE's drag anchor, on the same terrain-only surface a
     * free drag follows under the cursor. A waypoint stores its ground. A
     * route sample is an absolute height that includes any altitude above
     * the ground, so its ground is read from the terrain. Null when the
     * terrain tile there is not loaded yet: the sample's own height is not
     * a ground height (an aerial sample would drop to the ground).
     */
    function userEquipmentAnchorGround(
      ue: UserEquipment,
      anchor: Position,
    ): number | null {
      if (ue.positions.length === 0) return anchor.terrainHeight ?? 0;
      const terrain = viewer.scene.globe.getHeight(anchor.cartographic);
      return terrain !== undefined && Number.isFinite(terrain) ? terrain : null;
    }

    /**
     * Surface under the cursor for an RU drag: the first hit on the buildings
     * tileset or the globe, ignoring entities (the dragged RU itself, other
     * RUs/UEs, gizmo rings) and every other tileset such as vegetation. Falls
     * back to the globe when the scene cannot ray-pick.
     */
    /**
     * First surface (building roof or ground) along `ray`. Entities and every
     * tileset other than the buildings are excluded, so an RU never mounts
     * on its own model or on vegetation.
     */
    function pickSurfaceAlongRay(ray: Cesium.Ray): Cesium.Cartographic | null {
      const scene = viewer.scene;
      let hit: Cesium.Cartesian3 | undefined;
      if (
        scene.pickPositionSupported &&
        typeof scene.pickFromRay === "function"
      ) {
        const exclude: unknown[] = [...viewer.entities.values];
        for (const [id, tileset] of getLoadedTilesets()) {
          if (id !== BUILDINGS_TILESET_ID) exclude.push(tileset);
        }
        try {
          hit = scene.pickFromRay(ray, exclude)?.position;
        } catch {
          hit = undefined;
        }
      }
      if (!hit) hit = scene.globe.pick(ray, scene);
      return hit ? Cesium.Cartographic.fromCartesian(hit) : null;
    }

    function getSurfacePositionForDragging(
      event: any,
    ): Cesium.Cartographic | null {
      const screenPos = event.endPosition ?? event.position;
      if (!screenPos) return null;
      const ray = viewer.camera.getPickRay(screenPos);
      if (!ray) return null;
      return pickSurfaceAlongRay(ray);
    }

    /**
     * Put an RU's mount point back on the surface under it after a
     * horizontal gizmo move, so an RU dragged over a building sits on its
     * roof and one dragged off it sits on the ground. The surface is picked
     * with a ray cast straight down from above the RU; the position is kept
     * when nothing is hit.
     */
    function remountRadioUnitOnSurface(ruId: number) {
      const ru = radioUnitManager.get(ruId);
      if (!ru) return;
      const c = ru.position.cartographic;
      const top = Cesium.Cartesian3.fromRadians(
        c.longitude,
        c.latitude,
        storedBaseHeight(ru.position) + REMOUNT_RAY_START_ABOVE_M,
      );
      const down = Cesium.Cartesian3.negate(
        Cesium.Ellipsoid.WGS84.geodeticSurfaceNormal(
          top,
          new Cesium.Cartesian3(),
        ),
        new Cesium.Cartesian3(),
      );
      const surface = pickSurfaceAlongRay(new Cesium.Ray(top, down));
      if (!surface) return;
      radioUnitManager.update(ruId, {
        position: {
          cartographic: new Cesium.Cartographic(c.longitude, c.latitude, 0),
          terrainHeight: surface.height,
        },
      });
    }

    function handleObjectDragging(event: any) {
      const currentState = useViewerStore.getState();
      const draggingObject = currentState.draggingObject;
      // Use ref so first MOUSE_MOVE after axis click sees axis before store updates
      const draggingGizmoAxis =
        currentState.draggingGizmoAxis ?? axisDragAxisRef.current;

      if (!draggingObject || !isCesiumEntity(draggingObject)) return;

      const parsedEntity = parseEntityType(draggingObject.id);
      if (!parsedEntity) return;

      let cartographic: Cesium.Cartographic;
      /** Rendered position the axis line passes through (axis drags only). */
      let axisOrigin: Cesium.Cartographic | null = null;

      if (draggingGizmoAxis) {
        const line = axisDragLineRef.current;
        if (!line) {
          return;
        }
        axisOrigin = Cesium.Cartographic.fromCartesian(line.origin);

        const screenPos = event.endPosition ?? event.position;
        const startScreen = axisDragStartScreenRef.current;
        const dragThresholdPx = 4;
        const distPx =
          startScreen && screenPos
            ? Cesium.Cartesian2.distance(startScreen, screenPos)
            : 0;
        const hasMoved =
          !startScreen || !screenPos || distPx >= dragThresholdPx;

        if (!hasMoved) {
          cartographic = Cesium.Cartographic.fromCartesian(line.origin);
        } else {
          const closest = getAxisConstrainedPosition(
            event,
            line.origin,
            line.direction,
          );
          if (!closest) {
            return; // skip this frame (e.g. ray parallel to plane) to avoid jumping
          }
          cartographic = Cesium.Cartographic.fromCartesian(closest);
        }
      } else {
        // Don't apply free-drag position until the pointer has moved past the threshold from left-down.
        // This prevents moving the object when the user does a quick select (down/up) then clicks elsewhere.
        if (didSelectOnThisDownRef.current && leftDownScreenRef.current) {
          const screenPos = event.endPosition ?? event.position;
          if (
            screenPos &&
            Cesium.Cartesian2.distance(leftDownScreenRef.current, screenPos) <
              FREE_DRAG_MOVE_THRESHOLD_PX
          ) {
            return;
          }
          didSelectOnThisDownRef.current = false;
        }
        // An RU is mounted on whatever is under the cursor (building roof or
        // ground); UEs and scatterers move on the terrain only.
        const c =
          parsedEntity === "radioUnit"
            ? getSurfacePositionForDragging(event)
            : getCursorPositionFastForDragging(event);
        if (!c) return;
        cartographic = c;
      }

      if (parsedEntity === "radioUnit") {
        const ruId = extractRadioUnitId(draggingObject.id);
        if (ruId == null) return;
        const ru = radioUnitManager.get(ruId);
        if (ru == null) return;
        const snapshot = ensureRadioUnitSnapshot(ru, axisOrigin);

        if (draggingGizmoAxis) {
          // `cartographic` is on the axis line through the rendered antenna
          // position. A horizontal move shifts the mount point (it is put
          // back on the surface below when the drag ends); a vertical move
          // changes the RU height above the mount point.
          const delta = cartographicDelta(
            snapshot.rendered,
            cartographic,
            draggingGizmoAxis,
          );
          radioUnitManager.update(
            ruId,
            translateRadioUnit(
              { ...ru, position: snapshot.position, height: snapshot.height },
              delta,
              draggingGizmoAxis,
            ),
          );
        } else {
          // Free drag: the mount point sits on the picked surface (roof or
          // ground), with no offset above it.
          radioUnitManager.update(ruId, {
            position: {
              cartographic: new Cesium.Cartographic(
                cartographic.longitude,
                cartographic.latitude,
                0,
              ),
              terrainHeight: cartographic.height,
            },
          });
        }
      } else if (parsedEntity === "userEquipment") {
        const ueId = extractUserEquipmentId(draggingObject.id);
        if (ueId == null) return;
        const ue = userEquipmentManager.get(ueId);
        if (ue == null || !userEquipmentManager.canDrag(ueId)) {
          // The UE stopped being draggable mid-drag (e.g. a reload replaced
          // it with a procedural UE): drop the unpublished move so LEFT_UP
          // does not write it onto the new UE.
          pendingUeDragRef.current = null;
          return;
        }
        const snapshot = ensureUserEquipmentSnapshot(ue, axisOrigin);
        if (!snapshot) return;

        let translated: Pick<UserEquipment, "positions" | "waypoints">;
        if (draggingGizmoAxis) {
          // Axis move: the displacement of the rendered reception point along
          // the arrow; a vertical move raises the altitude offset.
          const delta = cartographicDelta(
            snapshot.rendered,
            cartographic,
            draggingGizmoAxis,
          );
          translated = translateUserEquipment(snapshot.ue, delta, "offset");
        } else {
          // Free drag: the ground position follows the cursor; every
          // position shifts by the change in ground height, so heights above
          // the ground are kept. If the anchor's ground was not loaded when
          // the drag began, try again; failing that, take the ground under
          // the cursor now, so the UE keeps its height instead of jumping.
          if (snapshot.anchorGround === null) {
            snapshot.anchorGround =
              userEquipmentAnchorGround(snapshot.ue, snapshot.anchor) ??
              cartographic.height;
          }
          const delta = {
            dLon:
              cartographic.longitude - snapshot.anchor.cartographic.longitude,
            dLat: cartographic.latitude - snapshot.anchor.cartographic.latitude,
            dHeight: cartographic.height - snapshot.anchorGround,
          };
          translated = translateUserEquipment(snapshot.ue, delta, "terrain");
        }

        // Track the cursor every frame with a constant position at the
        // rendered (reception point) height; the layer rebuilds the real
        // position property from the manager when it is notified.
        const anchorNow = userEquipmentAnchor(
          { ...snapshot.ue, ...translated },
          getCurrentTimeIndex(viewer),
        );
        if (anchorNow) {
          if (!savedPositionPropertyRef.current) {
            savedPositionPropertyRef.current = draggingObject.position;
          }
          draggingObject.position = new Cesium.ConstantPositionProperty(
            Cesium.Cartesian3.fromRadians(
              anchorNow.cartographic.longitude,
              anchorNow.cartographic.latitude,
              storedBaseHeight(anchorNow) + snapshot.ue.height,
            ),
          );
          getHighlightManager(viewer)?.highlightObject(
            draggingObject as any,
            false,
          );
        }
        pendingUeDragRef.current = { id: ueId, ...translated };
        publishDragState(false);
      } else if (parsedEntity === "scatterer") {
        const scId = extractScattererId(draggingObject.id);
        if (scId == null) return;
        const sc = scattererManager.get(scId);
        if (sc == null) return;
        if (sc.positions.length === 0) return;
        const timeIdx = getCurrentTimeIndex(viewer);
        const posEntry = sc.positions.find((p) => p.timeIdx === timeIdx);
        if (posEntry) {
          posEntry.position.cartographic = cartographic;
          posEntry.position.terrainHeight = 0;
        }
        // Bypass SampledPositionProperty during drag for 1:1 cursor tracking
        if (!savedPositionPropertyRef.current) {
          savedPositionPropertyRef.current = draggingObject.position;
        }
        draggingObject.position = Cesium.Cartesian3.fromRadians(
          cartographic.longitude,
          cartographic.latitude,
          cartographic.height,
        );
      }
      viewer.scene.requestRender();
    }

    function handleHover(event: any) {
      const pickedObject = viewer.scene.pick(event.endPosition);

      if (Cesium.defined(pickedObject)) {
        if (
          isCesium3DTileFeature(pickedObject) &&
          (
            pickedObject.tileset as Cesium.Cesium3DTileset & {
              _selectable?: boolean;
            }
          )?._selectable === false
        ) {
          clearHover();
          return;
        }

        // Clear any previous hover highlights before highlighting the new object
        const highlightManager = getHighlightManager(viewer);
        if (highlightManager) {
          highlightManager.unhighlightHoveredObject();
        }

        handleObjectHover(
          isCesium3DTileFeature(pickedObject) ? pickedObject : pickedObject.id,
        );
      } else {
        clearHover();
      }
    }

    /**
     * Handle hover event on an object (either a 3D tile feature or an entity)
     * @param object The hovered object (3D tile feature or entity object)
     */
    function handleObjectHover(object: ObjectType) {
      if (!object) return;

      const highlightManager = getHighlightManager(viewer);
      if (!highlightManager) return;
      setHoveredObject(object);

      if (object instanceof window.Cesium.Cesium3DTileFeature) {
        // Handle 3D Tiles feature (building) hover
        const silhouetteGreen = highlightManager.getSilhouetteGreen();
        if (!silhouetteGreen || silhouetteGreen.selected[0] !== object) {
          highlightManager.highlightObject(object, true); // true = hover (blue)
        }
      } else {
        // Handle entity hover
        // The highlightManager handles checking if already selected/highlighted
        highlightManager.highlightObject(object, true);
      }
    }

    function clearHover() {
      // Clear hover state
      setHoveredObject(null);

      // Clear hover highlights
      const highlightManager = getHighlightManager(viewer);
      if (highlightManager) {
        highlightManager.unhighlightHoveredObject();
      }
    }

    function getCursorPositionCartographic(
      event: any,
    ): Cesium.Cartographic | null {
      const pickedPosition = viewer.scene.pickPosition(event.endPosition);

      if (!Cesium.defined(pickedPosition)) {
        return null;
      }

      return Cesium.Cartographic.fromCartesian(pickedPosition);
    }

    function getCursorPositionDegrees(
      event: any,
    ): { longitude: number; latitude: number; altitude: number } | null {
      const cartographic = getCursorPositionCartographic(event);
      if (!cartographic) return null;

      return {
        longitude: Cesium.Math.toDegrees(cartographic.longitude),
        latitude: Cesium.Math.toDegrees(cartographic.latitude),
        altitude: cartographic.height,
      };
    }

    /**
     * Fast cursor position for dragging - uses globe ray picking instead of scene pickPosition
     * This is much faster as it's a mathematical projection instead of GPU depth buffer read
     */
    function getCursorPositionFastForDragging(
      event: any,
    ): Cesium.Cartographic | null {
      const screenPos = event.endPosition ?? event.position;
      if (!screenPos) return null;
      const ray = viewer.camera.getPickRay(screenPos);
      if (!ray) return null;

      const position = viewer.scene.globe.pick(ray, viewer.scene);
      if (!position) return null;

      return Cesium.Cartographic.fromCartesian(position);
    }

    // Cleanup not needed as handlers are removed when viewer is destroyed
  }, [
    viewer,
    setSelectedObject,
    setHoveredObject,
    setActiveRightTab,
    onCursorPositionChange,
    setDraggingObject,
    stopDraggingObject,
    setDraggingGizmoAxis,
    setHoveredGizmoAxis,
    setDraggingRotateRing,
    setHoveredRotateRing,
    creatingEntityType,
  ]);
};
