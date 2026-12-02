/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import * as Cesium from "cesium";

/** Name of the single node in `glb/radio_unit.glb`. */
export const RADIO_UNIT_NODE_NAME = "radio_unit_1";

/**
 * Mesh coordinates of `glb/radio_unit.glb` (node-local units, 100 units = 1 m).
 * The body spans mesh z -125..+125 and the arrow sits at mesh z ~121. The
 * node's own matrix maps mesh z to the vertical axis and adds a 1.25 m
 * (125 mesh units) offset along mesh y.
 */
export const RADIO_UNIT_MESH_ARROW_Z = 121;
export const RADIO_UNIT_MESH_FAR_FACE_Z = -125;
/** Sideways offset of the node's own matrix, expressed along mesh y. */
export const RADIO_UNIT_MESH_SIDE_OFFSET_Y = 125;
/** Distance from the arrow to the far face of the body, in metres. */
export const RADIO_UNIT_ARROW_TO_BASE_M =
  (RADIO_UNIT_MESH_ARROW_Z - RADIO_UNIT_MESH_FAR_FACE_Z) / 100;

/**
 * Node transformation that reshapes the radio unit model for a mast of height
 * `h` metres, with the entity position at the antenna (top of the mast):
 * - rotation by pi about mesh x flips the model so the arrow is on the top face;
 * - scale (1, 1, k) stretches the body vertically so the distance from the
 *   arrow to the base is `h`;
 * - translation (0, -125, 121 * k) cancels the node's sideways offset and
 *   moves the arrow onto the entity position, leaving the base `h` below it.
 *
 * Cesium applies this after the node's own matrix, in the node's mesh frame.
 */
export function radioUnitNodeTransformations(h: number): {
  [RADIO_UNIT_NODE_NAME]: Cesium.TranslationRotationScale;
} {
  // A zero scale would make the node matrix singular.
  const k = Math.max(h, 0.01) / RADIO_UNIT_ARROW_TO_BASE_M;
  return {
    [RADIO_UNIT_NODE_NAME]: new Cesium.TranslationRotationScale(
      new Cesium.Cartesian3(
        0,
        -RADIO_UNIT_MESH_SIDE_OFFSET_Y,
        RADIO_UNIT_MESH_ARROW_Z * k,
      ),
      Cesium.Quaternion.fromAxisAngle(Cesium.Cartesian3.UNIT_X, Math.PI),
      new Cesium.Cartesian3(1, 1, k),
    ),
  };
}
