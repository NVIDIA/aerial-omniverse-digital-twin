/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, it, expect, vi } from "vitest";
import { readFileSync } from "fs";
import path from "path";
import * as Cesium from "cesium";
import {
  RADIO_UNIT_NODE_NAME,
  radioUnitNodeTransformations,
} from "./radioUnitModel";

// The global test setup mocks "cesium"; this test needs the real matrix math.
vi.mock("cesium", async () => await vi.importActual("cesium"));

const GLB_PATH = path.resolve(__dirname, "../../../public/glb/radio_unit.glb");

interface RadioUnitMesh {
  nodeMatrix: number[];
  positions: Float32Array;
}

/** Reads the node matrix and POSITION attribute of the radio unit node. */
function loadRadioUnitMesh(): RadioUnitMesh {
  const glb = readFileSync(GLB_PATH);
  expect(glb.readUInt32LE(0)).toBe(0x46546c67); // "glTF"

  const jsonLength = glb.readUInt32LE(12);
  expect(glb.readUInt32LE(16)).toBe(0x4e4f534a); // "JSON"
  const gltf = JSON.parse(glb.subarray(20, 20 + jsonLength).toString("utf8"));

  const binHeader = 20 + jsonLength;
  expect(glb.readUInt32LE(binHeader + 4)).toBe(0x004e4942); // "BIN\0"
  const binStart = binHeader + 8;

  const node = gltf.nodes.find(
    (n: { name?: string }) => n.name === RADIO_UNIT_NODE_NAME,
  );
  expect(node).toBeDefined();
  expect(node.matrix).toHaveLength(16);

  const accessor =
    gltf.accessors[gltf.meshes[node.mesh].primitives[0].attributes.POSITION];
  expect(accessor.componentType).toBe(5126); // FLOAT
  expect(accessor.type).toBe("VEC3");
  const view = gltf.bufferViews[accessor.bufferView];
  const stride = view.byteStride ?? 12;
  const offset = binStart + (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0);

  const positions = new Float32Array(accessor.count * 3);
  for (let i = 0; i < accessor.count; i++) {
    for (let c = 0; c < 3; c++) {
      positions[i * 3 + c] = glb.readFloatLE(offset + i * stride + c * 4);
    }
  }
  return { nodeMatrix: node.matrix, positions };
}

describe("radioUnitNodeTransformations", () => {
  const mesh = loadRadioUnitMesh();

  /** Transforms every vertex to the glTF frame, as Cesium renders the node. */
  function transformedVertices(h: number) {
    const trs = radioUnitNodeTransformations(h)[RADIO_UNIT_NODE_NAME];
    const nodeMatrix = Cesium.Matrix4.fromColumnMajorArray(mesh.nodeMatrix);
    const matrix = Cesium.Matrix4.multiply(
      nodeMatrix,
      Cesium.Matrix4.fromTranslationRotationScale(trs),
      new Cesium.Matrix4(),
    );
    const out: { meshX: number; p: Cesium.Cartesian3 }[] = [];
    const { positions } = mesh;
    for (let i = 0; i < positions.length; i += 3) {
      const p = Cesium.Matrix4.multiplyByPoint(
        matrix,
        new Cesium.Cartesian3(positions[i], positions[i + 1], positions[i + 2]),
        new Cesium.Cartesian3(),
      );
      out.push({ meshX: positions[i], p });
    }
    return out;
  }

  it.each([2.5, 10, 30])(
    "puts the base h below and the arrow at the entity position (h = %d m)",
    (h) => {
      const vertices = transformedVertices(h);
      // glTF +Y is up in Cesium.
      const arrow = vertices.filter((v) => v.meshX > 260);
      const body = vertices.filter((v) => v.meshX <= 260);
      expect(arrow.length).toBeGreaterThan(0);
      expect(body.length).toBeGreaterThan(0);

      const baseUp = Math.min(...body.map((v) => v.p.y));
      expect(Math.abs(baseUp + h)).toBeLessThan(1e-3 * h);

      for (const v of arrow) {
        expect(Math.abs(v.p.y)).toBeLessThan(0.01 * h);
      }

      // Top of the body sits just above the arrow (thin cap).
      const topUp = Math.max(...body.map((v) => v.p.y));
      expect(topUp).toBeGreaterThan(0);
      expect(topUp).toBeLessThan(0.02 * h);

      const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
      expect(Math.abs(mean(body.map((v) => v.p.x)))).toBeLessThan(0.05);
      expect(Math.abs(mean(body.map((v) => v.p.z)))).toBeLessThan(0.05);
    },
  );

  it("keeps a non-zero scale for h = 0", () => {
    const trs = radioUnitNodeTransformations(0)[RADIO_UNIT_NODE_NAME];
    expect(trs.scale.z).toBeGreaterThan(0);
    expect(
      Cesium.Matrix4.getMatrix3(
        Cesium.Matrix4.fromTranslationRotationScale(trs),
        new Cesium.Matrix3(),
      ),
    ).toSatisfy(
      (m: Cesium.Matrix3) => Math.abs(Cesium.Matrix3.determinant(m)) > 0,
    );
  });
});
