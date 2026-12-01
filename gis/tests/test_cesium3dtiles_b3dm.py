# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import struct
import sys
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

from aodt_py.cesium3dtiles.glb_to_b3dm import convert


def _make_simple_glb(path: pathlib.Path) -> None:
    # Two points: center should be [12.0, 24.0, 35.0]
    pts = [10.0, 20.0, 30.0, 14.0, 28.0, 40.0]
    indices = [0, 1]
    pos_bytes = struct.pack("<6f", *pts)
    idx_bytes = struct.pack("<2I", *indices)
    binary = pos_bytes + idx_bytes

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 2,
                "type": "VEC3",
                "min": [10.0, 20.0, 30.0],
                "max": [14.0, 28.0, 40.0],
            },
            {
                "bufferView": 1,
                "componentType": 5125,
                "count": 2,
                "type": "SCALAR",
            },
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(idx_bytes)},
        ],
        "buffers": [{"byteLength": len(binary)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)

    out = bytearray()
    out.extend(b"glTF")
    out.extend(struct.pack("<I", 2))
    out.extend(struct.pack("<I", 12 + 8 + len(json_bytes) + 8 + len(binary)))
    out.extend(struct.pack("<I", len(json_bytes)))
    out.extend(b"JSON")
    out.extend(json_bytes)
    out.extend(struct.pack("<I", len(binary)))
    out.extend(b"BIN\x00")
    out.extend(binary)
    path.write_bytes(bytes(out))


def _make_glb_with_batch(path: pathlib.Path) -> None:
    pts = [
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
    ]
    indices = [0, 1, 2]
    batch_ids = [0, 0, 0]
    pos_bytes = struct.pack("<9f", *pts)
    idx_bytes = struct.pack("<3I", *indices)
    bid_bytes = struct.pack("<3I", *batch_ids)
    binary = pos_bytes + idx_bytes + bid_bytes

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "_BATCHID": 2}, "indices": 1}]}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0.0, 0.0, 0.0],
                "max": [1.0, 1.0, 0.0],
            },
            {
                "bufferView": 1,
                "componentType": 5125,
                "count": 3,
                "type": "SCALAR",
            },
            {
                "bufferView": 2,
                "componentType": 5125,
                "count": 3,
                "type": "SCALAR",
                "min": [0],
                "max": [0],
            },
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(idx_bytes)},
            {"buffer": 0, "byteOffset": len(pos_bytes) + len(idx_bytes), "byteLength": len(bid_bytes)},
        ],
        "buffers": [{"byteLength": len(binary)}],
        "extras": {
            "aodt_batch_table": {
                "building_id": ["/World/buildings/exterior/B_0"],
                "building_name": ["B_0"],
            }
        },
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)

    out = bytearray()
    out.extend(b"glTF")
    out.extend(struct.pack("<I", 2))
    out.extend(struct.pack("<I", 12 + 8 + len(json_bytes) + 8 + len(binary)))
    out.extend(struct.pack("<I", len(json_bytes)))
    out.extend(b"JSON")
    out.extend(json_bytes)
    out.extend(struct.pack("<I", len(binary)))
    out.extend(b"BIN\x00")
    out.extend(binary)
    path.write_bytes(bytes(out))


def _make_glb_with_feature_extensions(path: pathlib.Path) -> None:
    pts = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    indices = [0, 1, 2]
    pos_bytes = struct.pack("<9f", *pts)
    idx_bytes = struct.pack("<3I", *indices)
    binary = pos_bytes + idx_bytes

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0},
                        "indices": 1,
                        "extensions": {"EXT_mesh_features": {"featureIds": [{"featureCount": 1, "nullFeatureId": -1}]}}
                    }
                ]
            }
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(idx_bytes)},
        ],
        "buffers": [{"byteLength": len(binary)}],
        "extensionsUsed": ["EXT_mesh_features"],
        "extensionsRequired": ["EXT_mesh_features"],
        "extensions": {"EXT_mesh_features": {"featureTables": []}},
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)

    out = bytearray()
    out.extend(b"glTF")
    out.extend(struct.pack("<I", 2))
    out.extend(struct.pack("<I", 12 + 8 + len(json_bytes) + 8 + len(binary)))
    out.extend(struct.pack("<I", len(json_bytes)))
    out.extend(b"JSON")
    out.extend(json_bytes)
    out.extend(struct.pack("<I", len(binary)))
    out.extend(b"BIN\x00")
    out.extend(binary)
    path.write_bytes(bytes(out))


def _read_b3dm_feature_and_gltf(path: pathlib.Path) -> tuple[dict, dict]:
    data = path.read_bytes()
    assert data[:4] == b"b3dm"
    ft_json_len = struct.unpack("<I", data[12:16])[0]
    ft_bin_len = struct.unpack("<I", data[16:20])[0]
    bt_json_len = struct.unpack("<I", data[20:24])[0]
    bt_bin_len = struct.unpack("<I", data[24:28])[0]
    ft_json = data[28 : 28 + ft_json_len].decode("utf-8").strip()
    feature_table = json.loads(ft_json)
    header_end = 28 + ft_json_len + ft_bin_len + bt_json_len + bt_bin_len
    glb = data[header_end:]

    json_len = struct.unpack("<I", glb[12:16])[0]
    gltf_json = glb[20 : 20 + json_len].decode("utf-8").strip()
    gltf = json.loads(gltf_json)
    return feature_table, gltf


def _read_b3dm_batch_table(path: pathlib.Path) -> dict:
    data = path.read_bytes()
    assert data[:4] == b"b3dm"
    ft_json_len = struct.unpack("<I", data[12:16])[0]
    bt_json_len = struct.unpack("<I", data[20:24])[0]
    bt_start = 28 + ft_json_len
    if bt_json_len == 0:
        return {}
    bt_json = data[bt_start : bt_start + bt_json_len].decode("utf-8").strip()
    return json.loads(bt_json)


def test_convert_writes_zero_rtc_and_preserves_vertices(tmp_path):
    """convert() must not recenter vertices and must write RTC_CENTER=[0,0,0].

    World placement is owned by the GLB's node hierarchy. Combining a non-zero
    RTC_CENTER with non-identity node transforms is mathematically incorrect
    (see ``glb_to_b3dm.convert`` docstring) and was a real layer-misalignment
    bug for tiler outputs that wrap geometry in ECEF/ENU node frames.
    """
    in_glb = tmp_path / "in.glb"
    out_b3dm = tmp_path / "out.b3dm"
    _make_simple_glb(in_glb)

    center = convert(in_glb, out_b3dm)
    assert center == [0.0, 0.0, 0.0]

    feature, gltf = _read_b3dm_feature_and_gltf(out_b3dm)
    assert feature["RTC_CENTER"] == [0.0, 0.0, 0.0]
    pos = gltf["accessors"][0]
    assert pos["min"] == [10.0, 20.0, 30.0]
    assert pos["max"] == [14.0, 28.0, 40.0]


def test_convert_without_batch_data_produces_empty_batch_table(tmp_path):
    """GLB without _BATCHID or extras produces empty batch table."""
    in_glb = tmp_path / "in.glb"
    out_b3dm = tmp_path / "out.b3dm"
    _make_simple_glb(in_glb)

    convert(in_glb, out_b3dm)
    batch_table = _read_b3dm_batch_table(out_b3dm)
    assert batch_table == {}


def test_convert_with_embedded_extras_preserves_batch_table(tmp_path):
    """When GLB has aodt_batch_table in extras, B3DM inherits it."""
    in_glb = tmp_path / "in_batch.glb"
    out_b3dm = tmp_path / "out_batch.b3dm"
    _make_glb_with_batch(in_glb)

    convert(in_glb, out_b3dm)
    batch_table = _read_b3dm_batch_table(out_b3dm)
    assert batch_table["building_id"] == ["/World/buildings/exterior/B_0"]
    assert batch_table["building_name"] == ["B_0"]


def test_convert_strips_mesh_feature_extensions(tmp_path):
    in_glb = tmp_path / "in_ext.glb"
    out_b3dm = tmp_path / "out_ext.b3dm"
    _make_glb_with_feature_extensions(in_glb)

    convert(in_glb, out_b3dm)
    _feature, gltf = _read_b3dm_feature_and_gltf(out_b3dm)
    primitive = gltf["meshes"][0]["primitives"][0]
    assert "extensions" not in primitive or "EXT_mesh_features" not in primitive.get("extensions", {})
    assert "EXT_mesh_features" not in gltf.get("extensionsUsed", [])
    assert "EXT_mesh_features" not in gltf.get("extensionsRequired", [])


# ---------------------------------------------------------------------------
# Round-trip with a mago-style node hierarchy (ECEF anchor + ENU rotation node)
# ---------------------------------------------------------------------------

def _make_glb_with_mago_node_hierarchy(
    path: pathlib.Path,
    *,
    ecef_translation: tuple[float, float, float],
    enu_translation: tuple[float, float, float],
    enu_rotation: tuple[float, float, float, float],
    local_pts: list[tuple[float, float, float]],
) -> None:
    """Synthesize a GLB shaped like real mago output.

    Structure:
        node[0]: translation = ECEF anchor, children=[1]
        node[1]: rotation + translation (ENU), children=[2]
        node[2]: identity, mesh=0
    """
    flat = [c for p in local_pts for c in p]
    pos_bytes = struct.pack(f"<{len(flat)}f", *flat)
    indices = list(range(len(local_pts)))
    idx_bytes = struct.pack(f"<{len(indices)}I", *indices)
    binary = pos_bytes + idx_bytes

    pmin = [min(p[i] for p in local_pts) for i in range(3)]
    pmax = [max(p[i] for p in local_pts) for i in range(3)]

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"translation": list(ecef_translation), "children": [1]},
            {"translation": list(enu_translation),
             "rotation": list(enu_rotation), "children": [2]},
            {"mesh": 0},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(local_pts),
             "type": "VEC3", "min": pmin, "max": pmax},
            {"bufferView": 1, "componentType": 5125, "count": len(indices),
             "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(idx_bytes)},
        ],
        "buffers": [{"byteLength": len(binary)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)

    out = bytearray()
    out.extend(b"glTF")
    out.extend(struct.pack("<I", 2))
    out.extend(struct.pack("<I", 12 + 8 + len(json_bytes) + 8 + len(binary)))
    out.extend(struct.pack("<I", len(json_bytes)))
    out.extend(b"JSON")
    out.extend(json_bytes)
    out.extend(struct.pack("<I", len(binary)))
    out.extend(b"BIN\x00")
    out.extend(binary)
    path.write_bytes(bytes(out))


def _quat_to_matrix(q):
    x, y, z, w = q
    return [
        [1 - 2 * (y * y + z * z),     2 * (x * y - z * w),     2 * (x * z + y * w)],
        [    2 * (x * y + z * w), 1 - 2 * (x * x + z * z),     2 * (y * z - x * w)],
        [    2 * (x * z - y * w),     2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def _world_position(node_chain, vertex):
    """Compose node[0..n] transforms top-down and apply to a local vertex."""
    pos = list(vertex)
    for node in reversed(node_chain):
        rot = node.get("rotation")
        if rot is not None:
            m = _quat_to_matrix(rot)
            pos = [
                m[0][0] * pos[0] + m[0][1] * pos[1] + m[0][2] * pos[2],
                m[1][0] * pos[0] + m[1][1] * pos[1] + m[1][2] * pos[2],
                m[2][0] * pos[0] + m[2][1] * pos[1] + m[2][2] * pos[2],
            ]
        t = node.get("translation")
        if t is not None:
            pos = [pos[0] + t[0], pos[1] + t[1], pos[2] + t[2]]
    return pos


def test_convert_preserves_world_position_through_node_hierarchy(tmp_path):
    """Round-trip: world position computed from the b3dm must equal the world
    position computed from the original glb, vertex-for-vertex.

    Regression test for the layer-misalignment bug where convert() recentred
    vertices and stored a non-zero RTC_CENTER while leaving an ECEF/ENU node
    chain in place — yielding a residual ``(I − T) · offset`` translation.
    """
    in_glb = tmp_path / "mago_style.glb"
    out_b3dm = tmp_path / "mago_style.b3dm"

    # A representative ECEF anchor near Tokyo, an arbitrary ENU rotation, and
    # a 3-vertex mesh that is *not* symmetric around the local origin (so any
    # bbox-based recentering would shift it).
    ecef = (-3959430.0, 3697624.0, -3352767.0)
    enu_t = (0.30, 0.88, -0.44)
    enu_r = (0.13, 0.86, 0.28, -0.40)
    local_pts = [(10.0, 20.0, -30.0), (50.0, 80.0, 90.0), (-15.0, 25.0, -10.0)]

    _make_glb_with_mago_node_hierarchy(
        in_glb,
        ecef_translation=ecef,
        enu_translation=enu_t,
        enu_rotation=enu_r,
        local_pts=local_pts,
    )

    convert(in_glb, out_b3dm)

    feature, out_gltf = _read_b3dm_feature_and_gltf(out_b3dm)

    rtc = feature["RTC_CENTER"]
    assert rtc == [0.0, 0.0, 0.0], (
        f"RTC_CENTER must be zero when node hierarchy carries the world "
        f"transform (got {rtc})"
    )

    expected_chain = [
        {"translation": list(ecef)},
        {"translation": list(enu_t), "rotation": list(enu_r)},
        {},
    ]
    out_chain = [
        {k: v for k, v in n.items() if k in ("translation", "rotation")}
        for n in out_gltf["nodes"]
    ]

    out_pos_acc = out_gltf["accessors"][0]
    pmin = out_pos_acc["min"]
    pmax = out_pos_acc["max"]

    eps = 1e-3
    for i, lp in enumerate(local_pts):
        expected = _world_position(expected_chain, lp)
        actual = _world_position(out_chain, lp)
        actual = [actual[j] + rtc[j] for j in range(3)]
        for j in range(3):
            assert abs(expected[j] - actual[j]) < eps, (
                f"vertex {i} component {j}: expected {expected[j]:.4f}, "
                f"got {actual[j]:.4f} (delta={actual[j] - expected[j]:.4f})"
            )

    for j in range(3):
        assert abs(pmin[j] - min(p[j] for p in local_pts)) < eps
        assert abs(pmax[j] - max(p[j] for p in local_pts)) < eps




# ---------------------------------------------------------------------------
# GlobalSurfaceHash keys must survive a browser's JSON parser
# ---------------------------------------------------------------------------

# Reserved interior-floor key and a building-sized key, both above 2**53.
_INTERIOR_FLOOR_KEY = 0xFFFFE00000000001
_BUILDING_KEY = 2**63 + 12345
_LARGE_KEYS = [_INTERIOR_FLOOR_KEY, _BUILDING_KEY]
_JOINED = f"{_INTERIOR_FLOOR_KEY},{_BUILDING_KEY}"


def _read_b3dm_batch_table_as_browser(path: pathlib.Path) -> dict:
    """Parse the batch-table JSON the way a browser does (numbers as doubles)."""
    data = path.read_bytes()
    ft_json_len = struct.unpack("<I", data[12:16])[0]
    bt_json_len = struct.unpack("<I", data[20:24])[0]
    bt_start = 28 + ft_json_len
    bt_json = data[bt_start : bt_start + bt_json_len].decode("utf-8").strip()
    return json.loads(bt_json, parse_int=float)


def _assert_keys_exact(batch_table: dict, expected: list[list[int]] | None = None) -> None:
    """One comma-joined decimal string per feature, splitting to the exact keys."""
    expected = [_LARGE_KEYS] if expected is None else expected
    assert all(k > 2**53 for k in _LARGE_KEYS)
    column = batch_table["GlobalSurfaceHash"]
    assert column == [",".join(str(k) for k in keys) for keys in expected]
    assert all(isinstance(v, str) for v in column)
    assert [[int(k) for k in v.split(",") if k] for v in column] == expected


def _write_glb(path: pathlib.Path, gltf: dict, binary: bytes) -> None:
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
    binary += b"\x00" * ((4 - len(binary) % 4) % 4)
    out = bytearray(b"glTF")
    out.extend(struct.pack("<I", 2))
    out.extend(struct.pack("<I", 12 + 8 + len(json_bytes) + 8 + len(binary)))
    out.extend(struct.pack("<I", len(json_bytes)))
    out.extend(b"JSON")
    out.extend(json_bytes)
    out.extend(struct.pack("<I", len(binary)))
    out.extend(b"BIN\x00")
    out.extend(binary)
    path.write_bytes(bytes(out))


def _make_glb_with_batch_hashes(path: pathlib.Path, gsh_column) -> None:
    """GLB with ``_BATCHID`` and extras whose GlobalSurfaceHash is *gsh_column*."""
    _make_glb_with_batch(path)
    data = path.read_bytes()
    json_len = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    binary = data[20 + json_len + 8 :]
    gltf["extras"]["aodt_batch_table"]["GlobalSurfaceHash"] = gsh_column
    _write_glb(path, gltf, binary)


def _make_glb_with_tiler_filenames(path: pathlib.Path, filenames: list[str]) -> None:
    """GLB shaped like tiler output: ``_FEATURE_ID_0`` and a FileName table."""
    n = len(filenames)
    pts = [c for i in range(n) for p in ((i, 0, 0), (i + 1, 0, 0), (i, 1, 0)) for c in p]
    fids = [i for i in range(n) for _ in range(3)]
    pos_bytes = struct.pack(f"<{len(pts)}f", *pts)
    idx_bytes = struct.pack(f"<{3 * n}I", *range(3 * n))
    fid_bytes = struct.pack(f"<{3 * n}I", *fids)
    encoded = [f.encode("utf-8") for f in filenames]
    offsets = [0]
    for e in encoded:
        offsets.append(offsets[-1] + len(e))
    str_bytes = b"".join(encoded)
    off_bytes = struct.pack(f"<{n + 1}I", *offsets)
    str_bytes += b"\x00" * ((4 - len(str_bytes) % 4) % 4)
    chunks = [pos_bytes, idx_bytes, fid_bytes, str_bytes, off_bytes]
    views, start = [], 0
    for c in chunks:
        views.append({"buffer": 0, "byteOffset": start, "byteLength": len(c)})
        start += len(c)
    views[3]["byteLength"] = sum(len(e) for e in encoded)
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "_FEATURE_ID_0": 2}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3 * n, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [float(n), 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5125, "count": 3 * n, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5125, "count": 3 * n, "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": start}],
        "extensionsUsed": ["EXT_structural_metadata"],
        "extensions": {"EXT_structural_metadata": {"propertyTables": [{
            "count": n,
            "properties": {"FileName": {"values": 3, "stringOffsets": 4}},
        }]}},
    }
    _write_glb(path, gltf, b"".join(chunks))


def test_convert_extras_with_legacy_int_hash_keys(tmp_path):
    """Extras route, legacy int lists: keys come back exactly."""
    in_glb = tmp_path / "in_gsh.glb"
    out_b3dm = tmp_path / "out_gsh.b3dm"
    _make_glb_with_batch_hashes(in_glb, [_LARGE_KEYS])

    convert(in_glb, out_b3dm)
    _assert_keys_exact(_read_b3dm_batch_table_as_browser(out_b3dm))


def test_convert_extras_with_joined_string_hash_keys(tmp_path):
    """Extras route, joined strings as the glTF export now writes them."""
    in_glb = tmp_path / "in_gsh_str.glb"
    out_b3dm = tmp_path / "out_gsh_str.b3dm"
    _make_glb_with_batch_hashes(in_glb, [_JOINED])

    convert(in_glb, out_b3dm)
    _assert_keys_exact(_read_b3dm_batch_table_as_browser(out_b3dm))


def test_convert_fallback_features_write_large_hash_keys_as_strings(tmp_path):
    """Batch table from nearest-feature injection: keys come back exactly."""
    in_glb = tmp_path / "in_simple.glb"
    out_b3dm = tmp_path / "out_simple.b3dm"
    _make_simple_glb(in_glb)
    features = [{
        "building_id": "/World/buildings/exterior/B_0",
        "building_name": "B_0",
        "centroid": (12.0, 24.0, 35.0),
        "global_surface_hash": list(_LARGE_KEYS),
    }]

    convert(in_glb, out_b3dm, fallback_batch_features=features)
    _assert_keys_exact(_read_b3dm_batch_table_as_browser(out_b3dm))


def test_convert_building_index_writes_large_hash_keys_as_strings(tmp_path):
    """Building-index route: keys come back exactly, empty lists as ""."""
    in_glb = tmp_path / "in_tiler.glb"
    out_b3dm = tmp_path / "out_tiler.b3dm"
    _make_glb_with_tiler_filenames(in_glb, ["a.gltf", "b.gltf"])
    building_index = {
        "a.gltf": {"building_id": "/W/a", "building_name": "a", "global_surface_hash": list(_LARGE_KEYS)},
        "b.gltf": {"building_id": "/W/b", "building_name": "b", "global_surface_hash": []},
    }

    convert(in_glb, out_b3dm, building_index=building_index)
    batch_table = _read_b3dm_batch_table_as_browser(out_b3dm)
    assert batch_table["building_id"] == ["/W/a", "/W/b"]
    _assert_keys_exact(batch_table, [_LARGE_KEYS, []])


def test_patch_missing_buildings_writes_large_hash_keys_as_strings(tmp_path):
    """Patch tiles for buildings the tiler dropped: keys come back exactly."""
    from aodt_py.cesium3dtiles.helpers import _patch_missing_buildings

    (tmp_path / "tileset.json").write_text(json.dumps({
        "asset": {"version": "1.1"},
        "root": {"boundingVolume": {"box": [0.0] * 12}, "geometricError": 0},
    }))
    building_index = {
        "m.gltf": {"building_id": "/W/m", "building_name": "m", "global_surface_hash": list(_LARGE_KEYS)},
    }

    _patch_missing_buildings(tmp_path, building_index, {"m.gltf"}, b3dm=True)
    batch_table = _read_b3dm_batch_table_as_browser(tmp_path / "patch_m.b3dm")
    assert batch_table["building_id"] == ["/W/m"]
    _assert_keys_exact(batch_table)


def test_surface_hash_batch_string_round_trips():
    """Ints, decimal strings and joined strings give the same exact string."""
    from aodt_py.cesium3dtiles.glb_to_b3dm import surface_hash_batch_string

    assert surface_hash_batch_string(_LARGE_KEYS) == _JOINED
    assert surface_hash_batch_string([str(k) for k in _LARGE_KEYS]) == _JOINED
    assert surface_hash_batch_string(_JOINED) == _JOINED
    assert surface_hash_batch_string([]) == ""
    assert surface_hash_batch_string(None) == ""
    parsed = json.loads(json.dumps({"k": _JOINED}), parse_int=float)["k"]
    assert [int(k) for k in parsed.split(",")] == _LARGE_KEYS


def test_convert_without_hash_keys_writes_no_hash_column(tmp_path):
    """Features without keys keep the column out of the batch table."""
    in_glb = tmp_path / "in_nohash.glb"
    out_b3dm = tmp_path / "out_nohash.b3dm"
    _make_simple_glb(in_glb)
    features = [{
        "building_id": "B_0",
        "building_name": "B_0",
        "centroid": (12.0, 24.0, 35.0),
        "global_surface_hash": [],
    }]

    convert(in_glb, out_b3dm, fallback_batch_features=features)
    batch_table = _read_b3dm_batch_table(out_b3dm)
    assert batch_table["building_id"] == ["B_0"]
    assert "GlobalSurfaceHash" not in batch_table
