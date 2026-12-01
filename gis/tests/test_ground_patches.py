# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the keyed ground patch under each building.

The patch is a new mesh: the terrain triangles inside a building's
footprint, intersected with the footprint in 2-D and lifted 2 mm. The
terrain mesh and the building (bottom cap included) stay as they are.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

SCRIPT_DIR = Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

shapely = pytest.importorskip("shapely")
pytest.importorskip("triangulation_tools")

from shapely.geometry import Polygon  # noqa: E402

from aodt_py.generators import ground_patches as gp  # noqa: E402
from aodt_py.scene_data import (  # noqa: E402
    BuildingCollection,
    BuildingMesh,
    LayerFrame,
    TerrainMesh,
)

LIFT = gp.GROUND_PATCH_LIFT_M


# -- synthetic inputs ---------------------------------------------------------

def _terrain(x0=-60.0, x1=160.0, y0=-60.0, y1=160.0, step=10.0, wound_down=True) -> TerrainMesh:
    """Sloped, non-planar terrain: every triangle has its own plane."""
    xs = np.arange(x0, x1 + 0.5 * step, step)
    ys = np.arange(y0, y1 + 0.5 * step, step)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    gz = 3.0 + 0.05 * gx + 0.02 * gy + 0.4 * np.sin(gx / 7.0) * np.cos(gy / 9.0)
    verts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    nx = xs.size
    tris = []
    for j in range(ys.size - 1):
        for i in range(nx - 1):
            v00, v10 = j * nx + i, j * nx + i + 1
            v01, v11 = (j + 1) * nx + i, (j + 1) * nx + i + 1
            if wound_down:
                tris += [(v00, v11, v10), (v00, v01, v11)]
            else:
                tris += [(v00, v10, v11), (v00, v11, v01)]
    return TerrainMesh(vertices=verts.astype(np.float64), indices=np.array(tris, dtype=np.uint32).ravel(),
                       frame=LayerFrame.LOCAL)


def _cap(rings: list[np.ndarray], z: float, up: bool) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate a flat polygon with holes at height *z*, wound up or down."""
    import triangulation_tools

    xy = np.concatenate(rings)
    verts = np.column_stack([xy, np.full(xy.shape[0], z)])
    starts = np.cumsum([0] + [r.shape[0] for r in rings[:-1]]).astype(np.uint32)
    out, _ = triangulation_tools.triangulateMulti(
        verts, np.arange(xy.shape[0], dtype=np.uint32), starts, np.zeros(1, dtype=np.uint32))
    tri = np.asarray(out, dtype=np.int64).reshape(-1, 3)
    a2 = gp._signed_area2(xy[tri])
    flip = (a2 < 0) if up else (a2 > 0)
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return verts, tri


def _prism(name: str, outer, holes=(), z0: float = 0.0, h: float = 12.0, tags=None) -> BuildingMesh:
    """Build a closed prism over a footprint with holes: bottom cap down, top up, walls out."""
    outer = np.asarray(outer, dtype=np.float64)
    if Polygon(outer).exterior.is_ccw is False:
        outer = outer[::-1]
    rings = [outer] + [np.asarray(r, dtype=np.float64)[::-1] if Polygon(r).exterior.is_ccw
                       else np.asarray(r, dtype=np.float64) for r in holes]
    bv, bt = _cap(rings, z0, up=False)
    tv, tt = _cap(rings, z0 + h, up=True)
    verts = [bv, tv]
    tris = [bt, tt + bv.shape[0]]
    base = bv.shape[0] + tv.shape[0]
    for ring in rings:
        n = ring.shape[0]
        for k in range(n):
            a, b = ring[k], ring[(k + 1) % n]
            quad = np.array([[*a, z0], [*b, z0], [*b, z0 + h], [*a, z0 + h]])
            verts.append(quad)
            tris.append(np.array([[0, 1, 2], [0, 2, 3]]) + base)
            base += 4
    v = np.concatenate(verts)
    t = np.concatenate(tris).astype(np.uint32).ravel()
    return BuildingMesh(name=name, vertices=v, indices=t, surface_tags=tags)


def _terrain_z(terrain: TerrainMesh, xy: np.ndarray) -> np.ndarray:
    """Return the terrain height under each point (barycentric test on every triangle)."""
    tris = terrain.vertices[terrain.indices.reshape(-1, 3).astype(np.int64)]
    p0, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    out = np.full(xy.shape[0], np.nan)
    for k, (px, py) in enumerate(xy):
        dx, dy = px - p0[:, 0], py - p0[:, 1]
        u = (dx * e2[:, 1] - dy * e2[:, 0]) / det
        v = (e1[:, 0] * dy - e1[:, 1] * dx) / det
        hit = np.nonzero((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9))[0]
        if hit.size:
            t = hit[0]
            out[k] = p0[t, 2] + u[t] * e1[t, 2] + v[t] * e2[t, 2]
    return out


def _scene(buildings, terrain):
    return SimpleNamespace(
        buildings=BuildingCollection(buildings={b.name: b for b in buildings}, frame=LayerFrame.LOCAL),
        terrain=terrain,
    )


SQUARE = [(10.0, 10.0), (34.0, 13.0), (31.0, 37.0), (7.0, 34.0)]          # rotated, convex
L_SHAPE = [(50.0, 5.0), (80.0, 5.0), (80.0, 15.0), (60.0, 15.0), (60.0, 35.0), (50.0, 35.0)]
COURT_OUT = [(5.0, 60.0), (45.0, 60.0), (45.0, 100.0), (5.0, 100.0)]
COURT_IN = [(15.0, 70.0), (35.0, 70.0), (35.0, 90.0), (15.0, 90.0)]


def _patch_triangles(patch) -> np.ndarray:
    return patch.vertices[patch.indices.reshape(-1, 3).astype(np.int64)]


def _check_patch(patch, footprint: Polygon, terrain: TerrainMesh) -> None:
    tris = _patch_triangles(patch)
    a2 = gp._signed_area2(tris)
    assert np.all(np.abs(a2) > 0.0)
    # inside the footprint, no overlap, same area
    polys = shapely.polygons(tris[:, :, :2])
    assert shapely.covers(footprint.buffer(1e-7), polys).all()
    union = shapely.union_all(polys)
    assert union.area == pytest.approx(footprint.area, rel=1e-6)
    assert 0.5 * np.abs(a2).sum() == pytest.approx(footprint.area, rel=1e-6)
    assert gp.patch_xy_area(patch.vertices, patch.indices) == pytest.approx(footprint.area, rel=1e-6)
    # 2 mm above the terrain at every vertex and every triangle centroid
    pts = np.concatenate([patch.vertices, tris.mean(axis=1)])
    gap = pts[:, 2] - _terrain_z(terrain, pts[:, :2])
    assert np.all(np.isfinite(gap))
    np.testing.assert_allclose(gap, LIFT, atol=1e-9)


# -- footprint rules ----------------------------------------------------------

def test_footprint_is_the_lowest_downward_triangles():
    """An OSM-like shell: the footprint is its bottom cap, wound down, at the lowest z."""
    b = _prism("b", L_SHAPE, z0=4.0)
    tris = gp.footprint_triangles_of(b.vertices, b.indices)
    assert tris.shape[0] > 0
    assert np.all(tris[:, :, 2] == 4.0)
    assert np.all(gp._signed_area2(tris) < 0)
    fp = gp.footprint_polygon_of(b.vertices, b.indices)
    assert fp.area == pytest.approx(Polygon(L_SHAPE).area, rel=1e-12)


def test_footprint_leaves_out_a_raised_part():
    """A part whose bottom is above the shell's lowest z is not footprint."""
    low = _prism("low", SQUARE, z0=0.0, h=10.0)
    high = _prism("high", [(40.0, 10.0), (60.0, 10.0), (60.0, 30.0), (40.0, 30.0)], z0=6.0, h=6.0)
    v = np.concatenate([low.vertices, high.vertices])
    t = np.concatenate([low.indices, high.indices + low.vertices.shape[0]])
    fp = gp.footprint_polygon_of(v, t)
    assert fp.area == pytest.approx(Polygon(SQUARE).area, rel=1e-12)


def test_footprint_tolerance_is_one_millimetre():
    """A bottom vertex 0.9 mm up keeps its triangles; 1.1 mm up drops them."""
    b = _prism("b", SQUARE, z0=0.0)
    v = b.vertices.copy()
    bottom = np.nonzero(v[:, 2] == 0.0)[0]
    v[bottom[0], 2] = 0.0009          # within 1 mm: still footprint
    assert gp.footprint_polygon_of(v, b.indices).area == pytest.approx(Polygon(SQUARE).area, rel=1e-6)
    v[bottom[0], 2] = 0.0011          # beyond 1 mm: the triangles on it drop out
    fp = gp.footprint_polygon_of(v, b.indices)
    assert Polygon(SQUARE).area - (0.0 if fp is None else fp.area) > 1.0


def test_footprint_from_ground_surface_tags():
    """A CityGML LoD2 footprint is the GroundSurface (30) triangles, whatever their winding."""
    b = _prism("b", L_SHAPE, z0=2.0)
    tris = b.indices.reshape(-1, 3)
    z = b.vertices[tris][:, :, 2]
    tags = np.full(tris.shape[0], 28, dtype=np.int32)          # WallSurface
    tags[np.all(z == 2.0, axis=1)] = 30                         # GroundSurface
    tags[np.all(z == 14.0, axis=1)] = 29                        # RoofSurface
    # wind the ground triangles upward: the tag decides, not the winding
    flipped = tris.copy()
    flipped[tags == 30] = flipped[tags == 30][:, [0, 2, 1]]
    got = gp.footprint_triangles_of(b.vertices, flipped.ravel(), tags)
    assert got.shape[0] == int((tags == 30).sum())
    fp = gp.footprint_polygon_of(b.vertices, flipped.ravel(), tags)
    assert fp.area == pytest.approx(Polygon(L_SHAPE).area, rel=1e-12)


def test_footprint_without_ground_tags_falls_back_to_the_lowest_faces():
    """A CityGML LoD1 solid carries the object tag on every face; the lowest downward faces count."""
    b = _prism("b", SQUARE, z0=1.0)
    tags = np.full(b.indices.size // 3, 1, dtype=np.int32)      # Building
    fp = gp.footprint_polygon_of(b.vertices, b.indices, tags)
    assert fp.area == pytest.approx(Polygon(SQUARE).area, rel=1e-12)


def test_lod1_base_uneven_by_millimetres_is_still_footprint():
    """A tagged LoD1 base uneven by 5 mm keeps its footprint; an untagged (OSM) shell keeps 1 mm."""
    b = _prism("b", L_SHAPE, z0=1.0)
    v = b.vertices.copy()
    bottom = np.nonzero(v[:, 2] == 1.0)[0]
    v[bottom[::2], 2] += 0.005
    tags = np.full(b.indices.size // 3, 1, dtype=np.int32)
    fp = gp.footprint_polygon_of(v, b.indices, tags)
    assert fp.area == pytest.approx(Polygon(L_SHAPE).area, rel=1e-12)
    fp_osm = gp.footprint_polygon_of(v, b.indices)
    assert fp_osm is None or fp_osm.area < Polygon(L_SHAPE).area - 1.0
    # a raised part 0.5 m above the base stays out of a LoD1 footprint
    high = _prism("high", [(90.0, 10.0), (100.0, 10.0), (100.0, 20.0), (90.0, 20.0)], z0=1.5, h=3.0)
    v2 = np.concatenate([v, high.vertices])
    t2 = np.concatenate([b.indices, high.indices + v.shape[0]])
    tags2 = np.full(t2.size // 3, 1, dtype=np.int32)
    assert gp.footprint_polygon_of(v2, t2, tags2).area == pytest.approx(Polygon(L_SHAPE).area, rel=1e-12)


# -- the patch ----------------------------------------------------------------

@pytest.mark.parametrize("wound_down", [True, False])
def test_convex_and_non_convex_patches_on_a_sloped_terrain(wound_down):
    """Convex, L-shaped and courtyard footprints: inside, 2 mm up, same area, terrain winding."""
    terrain = _terrain(wound_down=wound_down)
    buildings = [
        _prism("convex", SQUARE, z0=4.0),
        _prism("l_shape", L_SHAPE, z0=6.0),
        _prism("courtyard", COURT_OUT, holes=[COURT_IN], z0=5.0),
    ]
    patches = gp.generate_ground_patches(_scene(buildings, terrain))
    assert sorted(patches) == ["convex", "courtyard", "l_shape"]
    footprints = {
        "convex": Polygon(SQUARE),
        "l_shape": Polygon(L_SHAPE),
        "courtyard": Polygon(COURT_OUT, [COURT_IN]),
    }
    for name, fp in footprints.items():
        patch = patches[name]
        assert patch.name == name
        assert patch.indices.dtype == np.uint32
        _check_patch(patch, fp, terrain)
        # winding of the terrain under it
        a2 = gp._signed_area2(_patch_triangles(patch))
        assert np.all(a2 < 0) if wound_down else np.all(a2 > 0)
    # the courtyard keeps its hole: no patch triangle inside it
    tris = _patch_triangles(patches["courtyard"])
    hole = Polygon(COURT_IN).buffer(-1e-6)
    assert not shapely.intersects(hole, shapely.polygons(tris[:, :, :2])).any()


def test_terrain_and_buildings_are_not_changed():
    """The patch is a copy: terrain and building arrays are byte-identical after the build."""
    terrain = _terrain()
    buildings = [_prism("convex", SQUARE, z0=4.0), _prism("courtyard", COURT_OUT, holes=[COURT_IN])]
    before_t = (terrain.vertices.tobytes(), terrain.vertices.dtype, terrain.vertices.shape,
                terrain.indices.tobytes(), terrain.indices.dtype, terrain.indices.shape)
    before_b = {b.name: (b.vertices.tobytes(), b.indices.tobytes()) for b in buildings}
    caps = {b.name: gp.footprint_triangles_of(b.vertices, b.indices).shape[0] for b in buildings}
    patches = gp.generate_ground_patches(_scene(buildings, terrain))
    assert len(patches) == 2
    after_t = (terrain.vertices.tobytes(), terrain.vertices.dtype, terrain.vertices.shape,
               terrain.indices.tobytes(), terrain.indices.dtype, terrain.indices.shape)
    assert after_t == before_t
    for b in buildings:
        assert (b.vertices.tobytes(), b.indices.tobytes()) == before_b[b.name]
        # the bottom cap stays
        assert gp.footprint_triangles_of(b.vertices, b.indices).shape[0] == caps[b.name]
    for p in patches.values():
        assert not np.shares_memory(p.vertices, terrain.vertices)


def test_footprint_over_the_terrain_edge_keeps_the_covered_part():
    """Only the part of a footprint over the terrain gets a patch."""
    terrain = _terrain(x0=0.0, x1=40.0, y0=0.0, y1=40.0)
    b = _prism("edge", [(30.0, 10.0), (50.0, 10.0), (50.0, 20.0), (30.0, 20.0)])
    patch = gp.generate_ground_patches(_scene([b], terrain))["edge"]
    assert gp.patch_xy_area(patch.vertices, patch.indices) == pytest.approx(100.0, rel=1e-9)


def test_no_terrain_or_no_footprint_gives_no_patch():
    """No terrain, a footprint off the terrain, or no footprint triangle: no patch."""
    b = _prism("b", SQUARE)
    assert gp.generate_ground_patches(_scene([b], None)) == {}
    far = _prism("far", [(1000.0, 1000.0), (1010.0, 1000.0), (1010.0, 1010.0)])
    assert gp.generate_ground_patches(_scene([far], _terrain())) == {}
    flat = BuildingMesh(name="flat", vertices=np.zeros((3, 3)), indices=np.array([0, 1, 2], dtype=np.uint32))
    assert gp.generate_ground_patches(_scene([flat], _terrain())) == {}


def test_triangulation_falls_back_when_ear_clipping_misses_area(monkeypatch):
    """A piece whose ear clipping misses area is triangulated by constrained Delaunay."""
    if getattr(shapely, "constrained_delaunay_triangles", None) is None:
        pytest.skip("shapely without constrained_delaunay_triangles")
    monkeypatch.setattr(gp, "_triangulate_with_holes", lambda poly: np.empty((0, 3, 2)))
    piece = Polygon(COURT_OUT, [COURT_IN])
    tris = gp._triangulate_piece(piece)
    assert 0.5 * np.abs(gp._signed_area2(tris)).sum() == pytest.approx(piece.area, rel=1e-9)


def test_pipeline_builds_patches_after_mobility_before_hashes(monkeypatch):
    """The shared pipeline runs the stage after the mobility domain and before the keys."""
    from aodt_py.jobs import common

    calls: list[str] = []

    class _Recorder:
        vegetation = None
        frame = None
        sources = None

        def __getattr__(self, name):
            def _record(*args, **kwargs):
                calls.append(name)
            return _record

    monkeypatch.setattr("aodt_py.input_hash.compute_input_hash",
                        lambda *a, **k: (None, None))
    common.run_pipeline(_Recorder(), {"job": "osm", "disable_mobility": False, "export_formats": []}, "/tmp/x.usd")
    order = [c for c in calls if c in ("generate_mobility", "build_ground_patches", "compute_global_hashes")]
    assert order == ["generate_mobility", "build_ground_patches", "compute_global_hashes"]


def test_scene_builder_stage_stores_the_patches():
    """SceneBuilder.build_ground_patches fills scene.ground_patches by building name."""
    from aodt_py.scene_builder import SceneBuilder

    sb = SceneBuilder()
    sb.terrain = _terrain()
    sb.buildings = BuildingCollection(buildings={"b": _prism("b", SQUARE, z0=4.0)}, frame=LayerFrame.LOCAL)
    assert sb.ground_patches is None
    sb.build_ground_patches()
    assert list(sb.ground_patches) == ["b"]


# -- export -------------------------------------------------------------------

def _export_scene(buildings, terrain, frame=None):
    """Scene namespace as the exporters read it, patches built."""
    scene = SimpleNamespace(
        buildings=BuildingCollection(buildings={b.name: b for b in buildings}, frame=LayerFrame.LOCAL),
        terrain=terrain, interiors=None, mobility=None, vegetation=None, frame=frame,
    )
    scene.ground_patches = gp.generate_ground_patches(scene)
    return scene


def _mesh_xyz(prim, mpu: float) -> np.ndarray:
    from pxr import UsdGeom

    return np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64) * mpu


def test_export_writes_each_patch_as_keyed_terrain(tmp_path):
    """One terrain-class prim per building under /World/ground_patches, constant class-2 key."""
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    from aodt_py.exporters.aodt_usd_exporter import AodtUsdExporter
    from aodt_py.surface_hash import BUILDING_GROUND_HASH

    terrain = _terrain()
    buildings = [_prism("convex", SQUARE, z0=4.0), _prism("courtyard", COURT_OUT, holes=[COURT_IN], z0=5.0)]
    scene = _export_scene(buildings, terrain)
    out = tmp_path / "scene.usd"
    AodtUsdExporter().export(scene, str(out), units="cm")

    stage = Usd.Stage.Open(str(out))
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    scope = stage.GetPrimAtPath("/World/ground_patches")
    assert scope.IsValid()
    assert sorted(c.GetName() for c in scope.GetChildren()) == ["convex", "courtyard"]
    for prim in scope.GetChildren():
        patch = scene.ground_patches[prim.GetName()]
        assert prim.GetAttribute("AerialRFMesh").Get() is True
        assert prim.GetAttribute("AerialRFDiffuse").Get() is False
        assert prim.GetAttribute("AerialRFDiffraction").Get() is False
        assert prim.GetAttribute("AerialRFTransmission").Get() is False
        assert prim.GetAttribute("ObjectType").Get() == "terrain"
        pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("GlobalSurfaceHash")
        assert pv.GetInterpolation() == UsdGeom.Tokens.constant
        assert list(pv.Get()) == [BUILDING_GROUND_HASH]
        n = len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get())
        assert n == patch.triangle_count
        assert list(prim.GetAttribute("primvars:SurfaceTag").Get()) == [0] * n
        assert list(prim.GetAttribute("primvars:MaterialTag").Get()) == [0] * n
        xyz = _mesh_xyz(prim, mpu)
        np.testing.assert_allclose(xyz, patch.vertices, atol=1e-4)
        # still 2 mm above the terrain after the float32 centimetre export
        gap = xyz[:, 2] - _terrain_z(terrain, xyz[:, :2])
        np.testing.assert_allclose(gap, LIFT, atol=5e-5)
        assert not str(prim.GetPath()).startswith("/World/buildings")

    # the terrain and the exteriors (bottom caps included) are written as before
    ground = stage.GetPrimAtPath("/World/ground_plane")
    assert len(UsdGeom.Mesh(ground).GetFaceVertexCountsAttr().Get()) == terrain.triangle_count
    np.testing.assert_allclose(_mesh_xyz(ground, mpu), terrain.vertices, atol=1e-4)
    for b in buildings:
        ext = stage.GetPrimAtPath(f"/World/buildings/exterior/{b.name}")
        assert len(UsdGeom.Mesh(ext).GetFaceVertexCountsAttr().Get()) == b.indices.size // 3


def test_export_without_patches_writes_no_patch_scope(tmp_path):
    """A scene without patches (or a caller that never built them) exports as before."""
    pytest.importorskip("pxr")
    from pxr import Usd

    from aodt_py.exporters.aodt_usd_exporter import AodtUsdExporter

    scene = SimpleNamespace(
        buildings=BuildingCollection(buildings={"b": _prism("b", SQUARE)}, frame=LayerFrame.LOCAL),
        terrain=_terrain(), interiors=None, mobility=None, vegetation=None, frame=None,
    )
    out = tmp_path / "scene.usd"
    AodtUsdExporter().export(scene, str(out), units="m")
    assert not Usd.Stage.Open(str(out)).GetPrimAtPath("/World/ground_patches").IsValid()


def test_tile_ground_patches_follow_their_building():
    """Each patch goes, whole, to its building's tile; one without a tiled building is not written."""
    from aodt_py.exporters.tiled_usd_exporter import _tile_ground_patches

    pa = SimpleNamespace(name="a")
    pb = SimpleNamespace(name="b")
    tiles = _tile_ground_patches(SimpleNamespace(ground_patches={"a": pa, "b": pb}), 3, {"a": 2})
    assert tiles == [None, None, {"a": pa}]
    assert _tile_ground_patches(SimpleNamespace(), 2, {"a": 0}) == [None, None]


def test_tiled_export_keeps_a_border_patch_whole_in_its_building_tile(tmp_path):
    """A footprint across a tile border yields one patch, in its building's tile, with the full area."""
    pytest.importorskip("pxr")
    pyproj = pytest.importorskip("pyproj")
    from pxr import Usd, UsdGeom

    from aodt_py.exporters.tiled_usd_exporter import TiledUsdExporter
    from aodt_py.scene_data import SceneFrame

    crs = "EPSG:32654"
    ax, ay = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(139.5, 35.5)
    frame = SceneFrame(scene_crs=crs, anchor_lat=35.5, anchor_lon=139.5,
                       anchor_x=float(ax), anchor_y=float(ay), vertical_datum="ellipsoid")
    # two tiles along x, split at x = 100 m
    terrain = _terrain(x0=-60.0, x1=260.0, y0=-60.0, y1=160.0)
    across = [(92.0, 20.0), (122.0, 20.0), (122.0, 50.0), (92.0, 50.0)]
    buildings = [_prism("across", across, z0=8.0), _prism("west", SQUARE, z0=4.0)]
    scene = _export_scene(buildings, terrain, frame=frame)
    master = tmp_path / "scene.usd"
    TiledUsdExporter().export(scene, str(master), units="cm", mode="num_tiles", num_tiles=2)

    stage = Usd.Stage.Open(str(master))
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    tiles = [p for p in stage.GetPrimAtPath("/World").GetChildren() if p.GetName().startswith("tile_")]
    assert len(tiles) == 2
    found: dict[str, list[str]] = {}
    for tile in tiles:
        scope = tile.GetChild("ground_patches")
        for prim in (scope.GetChildren() if scope.IsValid() else []):
            found.setdefault(prim.GetName(), []).append(tile.GetName())
            assert tile.GetPrimAtPath(f"buildings/exterior/{prim.GetName()}").IsValid()
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            pts = np.array([xf.Transform(p) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()]) * mpu
            idx = np.asarray(UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
            fp = Polygon(across if prim.GetName() == "across" else SQUARE)
            assert gp.patch_xy_area(pts, idx) == pytest.approx(fp.area, rel=1e-6)
    assert sorted(found) == ["across", "west"]
    assert len(found["across"]) == 1 and len(found["west"]) == 1
    assert found["across"] != found["west"]


def _lifted_quad(x0: float, x1: float, y0: float, y1: float, corner_z) -> TerrainMesh:
    """Four-vertex ground as the normalizer makes it, each corner at its own height.

    Corners lifted by different heights (the local geoid height) tilt the
    ground and leave its two triangles on two different planes.
    """
    verts = np.array([[x1, y1, corner_z[0]], [x0, y1, corner_z[1]],
                      [x0, y0, corner_z[2]], [x1, y0, corner_z[3]]], dtype=np.float64)
    return TerrainMesh(vertices=verts, indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
                       frame=LayerFrame.LOCAL, vertical_crs="ellipsoid", synthetic=True)


def _world_mesh(prim, mpu: float) -> tuple[np.ndarray, np.ndarray]:
    """Points (metres, master frame) and face-vertex indices of a mesh prim."""
    from pxr import Usd, UsdGeom

    xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pts = np.array([xf.Transform(p) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()]) * mpu
    idx = np.asarray(UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get(), dtype=np.uint32)
    return pts, idx


def test_tiled_export_keeps_the_lifted_ground_under_bases_and_patches(tmp_path):
    """A tilted 4-vertex ground is exported as itself, cut at the tile borders.

    The building is grounded on the ground and its patch built on it; in the
    tiled export the base sits on the exported ground under it (within 1 mm)
    and the patch 2 mm above it.
    """
    pytest.importorskip("pxr")
    pyproj = pytest.importorskip("pyproj")
    from pxr import Usd, UsdGeom

    from aodt_py.exporters.tiled_usd_exporter import TiledUsdExporter
    from aodt_py.harmonizers.terrain_buildings import TerrainBuildingHarmonizer
    from aodt_py.scene_data import SceneFrame

    crs = "EPSG:32654"
    ax, ay = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(139.5, 35.5)
    frame = SceneFrame(scene_crs=crs, anchor_lat=35.5, anchor_lon=139.5,
                       anchor_x=float(ax), anchor_y=float(ay), vertical_datum="ellipsoid")
    terrain = _lifted_quad(-60.0, 260.0, -60.0, 160.0, (36.68, 36.52, 36.40, 36.61))
    source = terrain.vertices.copy()
    # across the quad's diagonal and across both borders of the 2 x 2 grid (x = 100 m, y = 50 m)
    footprint = [(80.0, 30.0), (130.0, 30.0), (130.0, 70.0), (80.0, 70.0)]
    scene = SimpleNamespace(
        buildings=BuildingCollection(buildings={"b": _prism("b", footprint, z0=36.0)}, frame=LayerFrame.LOCAL),
        terrain=terrain, interiors=None, mobility=None, vegetation=None, frame=frame,
    )
    TerrainBuildingHarmonizer().run(scene)
    scene.ground_patches = gp.generate_ground_patches(scene)
    master = tmp_path / "scene.usd"
    TiledUsdExporter().export(scene, str(master), units="cm", mode="num_tiles", num_tiles=4)
    np.testing.assert_array_equal(terrain.vertices, source)

    stage = Usd.Stage.Open(str(master))
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    tiles = [p for p in stage.GetPrimAtPath("/World").GetChildren() if p.GetName().startswith("tile_")]
    assert len(tiles) == 4
    grounds = [_world_mesh(tile.GetChild("ground_plane"), mpu) for tile in tiles]
    offsets = np.cumsum([0] + [pts.shape[0] for pts, _ in grounds[:-1]])
    exported = TerrainMesh(vertices=np.concatenate([pts for pts, _ in grounds]),
                           indices=np.concatenate([idx + np.uint32(o) for (_, idx), o in zip(grounds, offsets)]))

    found = [t for t in tiles if t.GetPrimAtPath("buildings/exterior/b").IsValid()]
    assert len(found) == 1
    base, _ = _world_mesh(found[0].GetPrimAtPath("buildings/exterior/b"), mpu)
    patch, _ = _world_mesh(found[0].GetPrimAtPath("ground_patches/b"), mpu)
    base_z = base[:, 2].min()
    probe = np.concatenate([base[np.abs(base[:, 2] - base_z) < 1e-3, :2], patch[:, :2]])
    under = _terrain_z(exported, probe)
    assert np.all(np.isfinite(under))
    # grounded at the lowest ground under the footprint: the base touches the exported ground there
    assert abs(base_z - under.min()) <= 1e-3
    gap = patch[:, 2] - _terrain_z(exported, patch[:, :2])
    np.testing.assert_allclose(gap, LIFT, atol=5e-5)

    # each tile carries the terrain itself: on its planes, wound up as it, covering it once
    for pts, idx in grounds:
        np.testing.assert_allclose(pts[:, 2], _terrain_z(terrain, pts[:, :2]), atol=5e-5)
        assert np.all(gp._signed_area2(pts[idx.reshape(-1, 3).astype(np.int64)]) > 0.0)
    area = sum(gp.patch_xy_area(pts, idx) for pts, idx in grounds)
    assert area == pytest.approx(320.0 * 220.0, rel=1e-6)


@pytest.mark.parametrize("wound_down", [True, False])
def test_tile_clip_keeps_each_triangle_plane_of_a_triangulated_terrain(wound_down):
    """The tile clip works on any triangle mesh; any other terrain keeps its centroid split.

    The pieces lie on the source surface, inside their rectangle, wound as
    the source, and the rectangles' pieces cover the terrain once. A
    triangulated terrain is still split into whole source triangles.
    """
    from aodt_py.exporters.tiled_usd_exporter import _clip_terrain_to_rect, _split_terrain

    terrain = _terrain(wound_down=wound_down)
    sign = np.sign(gp._signed_area2(terrain.vertices[terrain.indices.reshape(-1, 3).astype(np.int64)]))
    assert np.all(sign == sign[0])
    xs = (-60.0, 13.7, 101.3, 160.0)
    ys = (-60.0, 41.9, 160.0)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        for y0, y1 in zip(ys[:-1], ys[1:]):
            v, i = _clip_terrain_to_rect(terrain.vertices, terrain.indices, x0, x1, y0, y1)
            assert v.dtype == np.float64 and i.dtype == np.uint32
            tris = v[i.reshape(-1, 3).astype(np.int64)]
            assert np.all((v[:, 0] >= x0) & (v[:, 0] <= x1) & (v[:, 1] >= y0) & (v[:, 1] <= y1))
            assert np.all(np.sign(gp._signed_area2(tris)) == sign[0])
            pts = np.concatenate([v, tris.mean(axis=1)])
            np.testing.assert_allclose(pts[:, 2], _terrain_z(terrain, pts[:, :2]), atol=1e-9)
            assert gp.patch_xy_area(v, i) == pytest.approx((x1 - x0) * (y1 - y0), rel=1e-9)
            assert np.unique(v, axis=0).shape[0] == v.shape[0]

    tiles = _split_terrain(terrain, 3, 2, -60.0, 220.0, -60.0, 220.0)
    assert sum(t.triangle_count for t in tiles) == terrain.triangle_count
    rows = {tuple(r) for r in terrain.vertices}
    for t in tiles:
        assert all(tuple(r) in rows for r in t.vertices)


def test_one_tile_ground_is_the_lifted_quad_itself():
    """With one tile over the scene extent, the tile ground is the 4-vertex ground, unchanged."""
    from aodt_py.exporters.tiled_usd_exporter import _split_terrain

    quad = _lifted_quad(-60.0, 260.0, -60.0, 160.0, (36.68, 36.52, 36.40, 36.61))
    tiles = _split_terrain(quad, 1, 1, -60.0, 320.0, -60.0, 220.0)
    assert len(tiles) == 1
    np.testing.assert_array_equal(tiles[0].vertices, quad.vertices)
    np.testing.assert_array_equal(tiles[0].indices, quad.indices)
    assert tiles[0].indices.dtype == np.uint32


def test_usd_reimport_leaves_patches_out(tmp_path):
    """Re-importing an exported stage does not merge the patches into the terrain."""
    pytest.importorskip("pxr")
    from aodt_py.exporters.aodt_usd_exporter import AodtUsdExporter
    from aodt_py.importers.usd_scene import _extract_meshes

    scene = _export_scene([_prism("convex", SQUARE, z0=4.0)], _terrain())
    out = tmp_path / "scene.usd"
    AodtUsdExporter().export(scene, str(out), units="cm")
    buildings, terrain, _ = _extract_meshes([str(out)], terrain_included=True)
    assert sorted(terrain) == ["ground_plane"]
    assert sorted(buildings) == ["convex"]


def test_watertight_gate_and_bottom_cap_unchanged():
    """The composed-shell gate still passes on the building after the stage; the cap is there."""
    from aodt_py.mesh_utils import has_bottom_cap, validate_watertight_shell

    v = np.array([[0, 0, 4], [10, 0, 4], [10, 20, 4], [0, 20, 4],
                  [0, 0, 19], [10, 0, 19], [10, 20, 19], [0, 20, 19]], dtype=np.float64)
    idx = np.array([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
                    1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7], dtype=np.uint32)
    box = BuildingMesh(name="box", vertices=v, indices=idx)
    assert validate_watertight_shell(box.vertices, box.indices) == (True, [])
    patches = gp.generate_ground_patches(_scene([box], _terrain()))
    assert list(patches) == ["box"]
    assert validate_watertight_shell(box.vertices, box.indices) == (True, [])
    assert has_bottom_cap(box.vertices, box.indices)
    assert box.indices.size == 36


GML_TILE = SCRIPT_DIR / "gml_src" / "53393589_bldg_6697_2_op.gml"


def test_repository_gml_tile_every_building_gets_its_patch(tmp_path):
    """LoD2 grounds come from GroundSurface, LoD1 from the lowest faces; one keyed prim each."""
    pytest.importorskip("pxr")
    pytest.importorskip("pycitygml")
    from pxr import Usd, UsdGeom

    from aodt_py.scene_builder import SceneBuilder
    from aodt_py.surface_hash import BUILDING_GROUND_HASH

    scene = SceneBuilder()
    scene.set_crs(epsg_in=6697, epsg_out=32654)
    scene.import_buildings("gml", files=[str(GML_TILE)])
    scene.validate()
    scene.normalize()
    scene.harmonize()
    faces = {b.name: b.indices.size // 3 for b in scene.buildings}
    scene.build_ground_patches()
    assert len(scene.ground_patches) == len(scene.buildings)
    lod2 = 0
    for b in scene.buildings:
        tags = b.surface_tags
        if tags is not None and (tags == gp.GROUND_SURFACE_TAG).any():
            lod2 += 1
            tris = b.vertices[b.indices.reshape(-1, 3).astype(np.int64)][tags == gp.GROUND_SURFACE_TAG]
        else:
            tris = gp.footprint_triangles_of(b.vertices, b.indices, tags, tol=gp.LOD1_BASE_TOL_M)
        tris = tris[np.abs(gp._signed_area2(tris)) > 1e-12]
        area = shapely.union_all(shapely.polygons(tris[:, :, :2])).area
        patch = scene.ground_patches[b.name]
        assert gp.patch_xy_area(patch.vertices, patch.indices) == pytest.approx(area, rel=1e-6)
        assert b.indices.size // 3 == faces[b.name]
    assert 0 < lod2 < len(scene.buildings)

    out = tmp_path / "gml.usd"
    scene.export(str(out), units="cm")
    stage = Usd.Stage.Open(str(out))
    kids = stage.GetPrimAtPath("/World/ground_patches").GetChildren()
    assert len(kids) == len(scene.buildings)
    for prim in kids[:20]:
        pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("GlobalSurfaceHash")
        assert list(pv.Get()) == [BUILDING_GROUND_HASH]
        assert prim.GetAttribute("ObjectType").Get() == "terrain"
