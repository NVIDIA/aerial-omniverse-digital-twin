# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for coplanar-face re-triangulation."""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import pytest

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

# retriangulate_coplanar needs the compiled triangulator; is_closed_manifold
# lives in mesh_utils (which needs geometry_tools).
pytest.importorskip("triangulation_tools")
pytest.importorskip("geometry_tools")

from aodt_py.mesh_coplanar import face_cleanliness_stats, retriangulate_coplanar
from aodt_py.mesh_utils import is_closed_manifold


# Unit-cube corners, then per-face centres appended below.
_CORNERS = np.array(
    [
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ],
    dtype=np.float64,
)
# Each face's corner indices, wound CCW as seen from outside.
_FACES = [
    [0, 3, 2, 1],  # bottom (-z)
    [4, 5, 6, 7],  # top (+z)
    [0, 1, 5, 4],  # front (-y)
    [2, 3, 7, 6],  # back (+y)
    [0, 4, 7, 3],  # left (-x)
    [1, 2, 6, 5],  # right (+x)
]


def _fan_subdivided_cube():
    """Watertight cube whose faces each fan from an interior centre vertex.

    Produces 14 vertices (8 corners + 6 centres) and 24 triangles -- a valid
    closed 2-manifold with crossing spokes and a redundant vertex per face.
    """
    verts = list(_CORNERS)
    tris: list[list[int]] = []
    for face in _FACES:
        centre = len(verts)
        verts.append(_CORNERS[face].mean(axis=0))
        for k in range(4):
            tris.append([centre, face[k], face[(k + 1) % 4]])
    return np.asarray(verts, dtype=np.float64), np.asarray(
        tris, dtype=np.uint32
    ).reshape(-1)


def _signed_volume(vertices: np.ndarray, indices: np.ndarray) -> float:
    f = indices.reshape(-1, 3)
    a, b, c = vertices[f[:, 0]], vertices[f[:, 1]], vertices[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def test_cube_faces_collapse_to_two_triangles_each():
    verts, idx = _fan_subdivided_cube()
    assert is_closed_manifold(idx)  # sanity: input is watertight

    result = retriangulate_coplanar(verts, idx)
    assert result is not None
    out_v, out_i, stats = result

    assert is_closed_manifold(out_i)
    assert out_i.reshape(-1, 3).shape[0] == 12  # 6 faces * 2 triangles
    assert out_v.shape[0] == 8  # interior face centres dropped
    # Geometry and outward orientation preserved.
    assert _signed_volume(out_v, out_i) == pytest.approx(1.0)
    # All 6 faces cleaned; none fell back to raw.
    assert stats == {"faces": 6, "faces_clean": 6, "faces_raw": 0}


def test_cleanliness_stats_flag_interior_vertices():
    # Fan-subdivided cube: every face carries one interior (Steiner) vertex.
    verts, idx = _fan_subdivided_cube()
    dirty = face_cleanliness_stats(verts, idx)
    assert dirty["ok"] == 1
    assert dirty["faces"] == 6
    assert dirty["steiner_faces"] == 6
    assert dirty["interior_verts"] == 6
    assert dirty["excess_tris"] == 12  # 2 * interior verts

    # After cleaning, no face has interior vertices.
    out_v, out_i, _ = retriangulate_coplanar(verts, idx)
    clean = face_cleanliness_stats(out_v, out_i)
    assert clean["faces"] == 6
    assert clean["steiner_faces"] == 0
    assert clean["interior_verts"] == 0
    assert clean["excess_tris"] == 0


def test_already_clean_cube_is_stable():
    verts, idx = _fan_subdivided_cube()
    once = retriangulate_coplanar(verts, idx)
    assert once is not None
    twice = retriangulate_coplanar(once[0], once[1])
    assert twice is not None
    assert twice[1].reshape(-1, 3).shape[0] == 12
    assert _signed_volume(twice[0], twice[1]) == pytest.approx(1.0)
    assert twice[2]["faces_raw"] == 0


def test_non_manifold_input_returns_none():
    # A lone triangle has three edges each used once -> not a closed manifold.
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    idx = np.array([0, 1, 2], dtype=np.uint32)
    assert retriangulate_coplanar(verts, idx) is None
    assert face_cleanliness_stats(verts, idx)["ok"] == 0


def _box_mesh():
    vertices = _CORNERS * [20.0, 10.0, 9.0]
    faces = np.asarray([[q[0], q[1], q[2]] for q in _FACES] +
                       [[q[0], q[2], q[3]] for q in _FACES], dtype=np.uint32)
    return vertices, faces.ravel()


def _slice(vertices, indices, heights, **kwargs):
    from aodt_py.mesh_coplanar import slice_coplanar_faces
    return slice_coplanar_faces(vertices, indices, np.asarray(heights), **kwargs)


def _normals(vertices, indices):
    f = indices.reshape(-1, 3)
    n = np.cross(vertices[f[:, 1]] - vertices[f[:, 0]],
                 vertices[f[:, 2]] - vertices[f[:, 0]])
    return n / np.linalg.norm(n, axis=1)[:, None]


def _assert_preserved(source_v, source_i, out_v, out_i, parents):
    assert is_closed_manifold(out_i)
    assert np.isfinite(out_v).all()
    np.testing.assert_allclose(out_v.min(axis=0), source_v.min(axis=0), atol=1e-8)
    np.testing.assert_allclose(out_v.max(axis=0), source_v.max(axis=0), atol=1e-8)
    center = source_v.mean(axis=0)
    assert _signed_volume(out_v - center, out_i) == pytest.approx(
        _signed_volume(source_v - center, source_i), rel=1e-9, abs=1e-9)
    assert len(parents) == out_i.size // 3
    assert parents.min() >= 0 and parents.max() < source_i.size // 3
    n = _normals(source_v, source_i)[parents]
    points = out_v[out_i.reshape(-1, 3)]
    origins = source_v[source_i.reshape(-1, 3)[parents, 0]]
    assert np.max(np.abs(np.einsum('nvi,ni->nv', points - origins[:, None], n))) < 1e-7
    assert np.all(np.einsum('ij,ij->i', _normals(out_v, out_i), n) > 1 - 1e-10)


@pytest.mark.parametrize('geometry', ['vertical', 'tilted', 'pitched', 'near_horizontal', 'very_near_horizontal'])
def test_slice_preserves_planar_geometry_at_any_orientation(geometry):
    vertices, indices = _box_mesh()
    if geometry == 'tilted':
        vertices[:, 0] += .3 * vertices[:, 2]
        vertices[:, 1] += .1 * vertices[:, 2]
    elif geometry == 'pitched':
        vertices[:, 2] += .2 * vertices[:, 0]
    elif geometry in ('near_horizontal', 'very_near_horizontal'):
        slope = 1e-5 if geometry == 'near_horizontal' else 1e-7
        vertices[:, 2] += slope * vertices[:, 0]
    vertices += [2300.0, 3100.0, 0.0]
    before = vertices.copy()
    heights = ([slope * 10, .1, 3.1] if 'horizontal' in geometry else [.1, 3.1, 6.1])
    out_v, out_i, parents = _slice(vertices, indices, heights)
    np.testing.assert_array_equal(vertices, before)
    if geometry == 'very_near_horizontal':
        # The first level is 1 um above the floor: within storage noise, so
        # the floor ring is absorbed onto the level instead of being cut.
        assert np.count_nonzero(np.isclose(out_v[:, 2], heights[0], atol=1e-12)) >= 4
        assert np.abs(out_v[:, 2].min() - heights[0]) < 5e-5
        return
    _assert_preserved(vertices, indices, out_v, out_i, parents)


def test_slice_has_shared_vertices_and_no_redundant_diagonal_fragments():
    vertices, indices = _box_mesh()
    out_v, out_i, parents = _slice(vertices, indices, [.1, 3.1, 6.1])
    assert out_i.size // 3 == 36
    assert len(out_v) == 20
    assert len(np.unique(out_i)) == len(out_v)
    for z in [.1, 3.1, 6.1]:
        assert np.count_nonzero(np.isclose(out_v[:, 2], z)) == 4
    _assert_preserved(vertices, indices, out_v, out_i, parents)


@pytest.mark.parametrize('shape', ['concave', 'courtyard', 'curved'])
def test_slice_preserves_nonrectangular_footprints(shape):
    building_compose = pytest.importorskip('building_compose')
    holes = []
    if shape == 'concave':
        ring = np.array([[0, 0], [10, 0], [10, 3], [3, 3], [3, 10], [0, 10]], dtype=float)
    elif shape == 'courtyard':
        ring = np.array([[0, 0], [12, 0], [12, 12], [0, 12]], dtype=float)
        holes = [np.array([[3, 3], [3, 7], [7, 7], [7, 3]], dtype=float)]
    else:
        theta = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        ring = 10 * np.column_stack([np.cos(theta), np.sin(theta)])
    source = building_compose.compose_buildings(
        [ring], [holes], np.array([0.0]), np.array([9.0]), simplify_tol_m=0)[0]
    vertices = np.asarray(source['vertices'])
    indices = np.asarray(source['triangles']).ravel()
    out_v, out_i, parents = _slice(vertices, indices, [.1, 3.1, 6.1])
    _assert_preserved(vertices, indices, out_v, out_i, parents)
    if shape == 'curved':
        n = _normals(out_v, out_i)
        assert len(np.unique(np.round(n[np.abs(n[:, 2]) < .1], 7), axis=0)) == 32


def test_slice_preserves_material_and_source_polygon_seams():
    vertices, indices = _box_mesh()
    labels = np.arange(indices.size // 3)
    out_v, out_i, parents = _slice(vertices, indices, [.1, 3.1], face_groups=labels)
    _assert_preserved(vertices, indices, out_v, out_i, parents)
    source = vertices[indices.reshape(-1, 3)[parents]]
    q = out_v[out_i.reshape(-1, 3)].mean(axis=1) - source[:, 0]
    e0, e1 = source[:, 1] - source[:, 0], source[:, 2] - source[:, 0]
    aa = np.einsum('ij,ij->i', e0, e0)
    ab = np.einsum('ij,ij->i', e0, e1)
    bb = np.einsum('ij,ij->i', e1, e1)
    qa = np.einsum('ij,ij->i', q, e0)
    qb = np.einsum('ij,ij->i', q, e1)
    u, v = (bb * qa - ab * qb) / (aa * bb - ab * ab), (aa * qb - ab * qa) / (aa * bb - ab * ab)
    assert np.all(u >= -1e-9) and np.all(v >= -1e-9) and np.all(u + v <= 1 + 1e-9)
    assert set(parents) == set(labels)


def test_slice_open_planar_surface_preserves_its_boundary():
    vertices, indices = _box_mesh()
    faces = indices.reshape(-1, 3)[[2, 8]].ravel()
    out_v, out_i, parents = _slice(vertices, faces, [.1, 3.1])
    assert out_i.size // 3 == 6
    np.testing.assert_allclose(out_v[:, 1], 0.0, atol=1e-10)
    np.testing.assert_allclose(_normals(out_v, out_i), np.tile([0, -1, 0], (6, 1)), atol=1e-10)
    assert len(parents) == 6


def test_slice_noop_and_repeated_heights():
    vertices, indices = _box_mesh()
    out_v, out_i, parents = _slice(vertices, indices, [])
    np.testing.assert_array_equal(out_v, vertices)
    np.testing.assert_array_equal(out_i, indices)
    np.testing.assert_array_equal(parents, np.arange(indices.size // 3))
    a = _slice(vertices, indices, [3.1, .1, 3.1, 0, 9])
    b = _slice(vertices, indices, [.1, 3.1])
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize('bad', ['nan', 'index', 'float_indices', 'length', 'degenerate', 'winding', 'labels', 'heights'])
def test_slice_rejects_invalid_input_without_fallback(bad):
    vertices, indices = _box_mesh()
    heights, kwargs = [.1], {}
    if bad == 'nan':
        vertices[0, 0] = np.nan
    elif bad == 'index':
        indices[0] = len(vertices)
    elif bad == 'float_indices':
        indices = indices.astype(float)
    elif bad == 'length':
        indices = indices[:-1]
    elif bad == 'degenerate':
        indices[0] = indices[1]
    elif bad == 'winding':
        indices[:3] = indices[:3][::-1]
    elif bad == 'labels':
        kwargs['face_groups'] = np.array([1])
    else:
        heights = [np.inf]
    with pytest.raises(ValueError):
        _slice(vertices, indices, heights, **kwargs)


def test_slice_triangulation_failure_is_not_a_legacy_mesh(monkeypatch):
    import triangulation_tools
    vertices, indices = _box_mesh()
    monkeypatch.setattr(triangulation_tools, 'triangulateMulti', lambda *a: (
        np.array([], dtype=np.uint32), np.array([], dtype=np.uint32)))
    with pytest.raises(RuntimeError, match='(?i)triangulat'):
        _slice(vertices, indices, [.1, 3.1])


def _normal_spread(vertices, indices, source_normals, parents):
    n = _normals(vertices, indices)
    _, labels = np.unique(np.round(source_normals[parents], 7), axis=0, return_inverse=True)
    worst = 0.0
    for label in np.unique(labels):
        normals = n[labels == label]
        dots = normals @ normals.T
        cross = np.linalg.norm(np.cross(normals[:, None], normals[None, :]), axis=-1)
        worst = max(worst, float(np.degrees(np.arctan2(cross, dots)).max()))
    return worst


def test_slice_prevents_float32_normal_jumps_on_narrow_walls():
    from pxr import Usd, UsdGeom
    vertices, indices = _box_mesh()
    x, y = vertices[:, 0] / 20.0, vertices[:, 1] / 10.0
    vertices[:, 0] = -1335.52 - .075 * x - 8 * y
    vertices[:, 1] = 2936.6245 - .022 * x + 27 * y
    before_n = _normals(vertices, indices)
    sliver = vertices[[0, 5, 4]].copy()
    sliver[1:] = vertices[0] + (sliver[1:] - vertices[0]) * (.1 / 9)
    old_v = np.concatenate([sliver, vertices[[0, 1, 5]]])
    old_i = np.arange(6, dtype=np.uint32)
    old_parent = np.array([2, 2])
    new_v, new_i, new_parent = _slice(vertices, indices, [.1, 3.1, 6.1])
    stage = Usd.Stage.CreateInMemory()
    def roundtrip(name, points):
        mesh = UsdGeom.Mesh.Define(stage, '/' + name)
        mesh.GetPointsAttr().Set(points * 100)
        return np.asarray(mesh.GetPointsAttr().Get(), dtype=float) * .01
    assert _normal_spread(roundtrip('old', old_v), old_i, before_n, old_parent) > 1.0
    assert _normal_spread(roundtrip('new', new_v), new_i, before_n, new_parent) < .001


def _interior_scene(textured=False):
    from types import SimpleNamespace
    from aodt_py.scene_data import BuildingMesh
    vertices, indices = _box_mesh()
    labels = np.tile(np.arange(6), 2)
    building = BuildingMesh(
        name='test_building', vertices=vertices, indices=indices,
        surface_tags=labels.copy(), material_tags=labels + 10, polygon_index=labels + 20,
        global_surface_hash=np.arange(len(labels), dtype=np.uint64),
        textures=['texture.png'] if textured else None,
        polygon_uv=np.arange(len(vertices) * 2, dtype=float).reshape(-1, 2) if textured else None,
        texture_index=np.zeros(len(vertices), dtype=np.int32) if textured else None,
    )
    return SimpleNamespace(buildings=[building])


def test_interior_integration_preserves_metadata_textures_and_interior_mesh(monkeypatch):
    import copy
    from aodt_py.generators import interiors
    scene = _interior_scene(textured=True)
    source = copy.deepcopy(scene.buildings[0])
    with monkeypatch.context() as m:
        m.setattr(interiors, 'slice_coplanar_faces', lambda v, i, z, **kw: (
            v.copy(), i.copy(), np.arange(i.size // 3)))
        expected = interiors.generate_interiors(copy.deepcopy(scene))
    actual = interiors.generate_interiors(scene)
    b = scene.buildings[0]
    np.testing.assert_array_equal(actual[b.name].vertices, expected[b.name].vertices)
    np.testing.assert_array_equal(actual[b.name].indices, expected[b.name].indices)
    np.testing.assert_array_equal(b._tex_vertices, source.vertices)
    np.testing.assert_array_equal(b._tex_indices, source.indices)
    np.testing.assert_array_equal(b._tex_uv, source.polygon_uv)
    np.testing.assert_array_equal(b._tex_texture_index, source.texture_index)
    assert len(b.surface_tags) == b.indices.size // 3
    np.testing.assert_array_equal(b.material_tags, b.surface_tags + 10)
    np.testing.assert_array_equal(b.polygon_index, b.surface_tags + 20)
    assert b.global_surface_hash is None


def test_interior_slicing_error_keeps_exterior_unsliced_and_still_builds_interior(monkeypatch, caplog):
    from aodt_py.generators import interiors
    scene = _interior_scene()
    b = scene.buildings[0]
    original = (b.vertices.copy(), b.indices.copy(), b.surface_tags.copy(), b.global_surface_hash.copy())
    def fail(*args, **kwargs):
        raise ValueError('ambiguous planar boundary')
    monkeypatch.setattr(interiors, 'slice_coplanar_faces', fail)
    with caplog.at_level('WARNING'):
        result = interiors.generate_interiors(scene)
    assert b.name in result
    for actual, expected in zip((b.vertices, b.indices, b.surface_tags, b.global_surface_hash), original):
        np.testing.assert_array_equal(actual, expected)
    assert any('test_building' in r.message and 'ambiguous planar boundary' in r.message
               and 'unsliced' in r.message for r in caplog.records)


def test_strict_regions_do_not_accumulate_curvature():
    from aodt_py.mesh_coplanar import _coplanar_regions
    angles = np.deg2rad(np.arange(11, dtype=float))
    xy = 10 * np.column_stack([np.cos(angles), np.sin(angles)])
    vertices = np.vstack([np.column_stack([xy, np.zeros(len(xy))]),
                          np.column_stack([xy, np.full(len(xy), 2.0)])])
    faces = np.asarray([t for i in range(len(xy) - 1)
                        for t in [(i, i + 1, i + 12), (i, i + 12, i + 11)]])
    loose = _coplanar_regions(vertices, faces, .9995, .01, closed=False)
    strict = _coplanar_regions(vertices, faces, .9995, .01, closed=False, strict=True)
    assert loose is not None and strict is not None
    assert len(loose.normals) == 1
    assert len(strict.normals) > 1


def test_slice_does_not_weld_distinct_touching_shells():
    v, i = _box_mesh()
    vertices = np.concatenate([v, v + [20, 10, 0]])
    indices = np.concatenate([i, i + len(v)])
    out_v, out_i, parents = _slice(vertices, indices, [.1, 3.1])
    _assert_preserved(vertices, indices, out_v, out_i, parents)
    assert len(np.unique(out_v, axis=0)) < len(out_v)


def test_slice_keeps_nearby_boundary_branches_topologically_distinct():
    vertices = np.array([[0, 0, 0], [1e-9, 0, .25], [0, 0, 3]], dtype=float)
    indices = np.array([0, 1, 2], dtype=np.uint32)
    out_v, out_i, parents = _slice(vertices, indices, [1.25])
    assert out_i.size // 3 == 3
    assert len(out_v) == 5
    np.testing.assert_array_equal(parents, np.zeros(3, dtype=np.uint32))
    assert np.isfinite(_normals(out_v, out_i)).all()


def test_slice_preserves_a_hole_touching_the_outer_boundary():
    vertices = np.array([[0, 0, 0], [4, 0, 0], [4, 0, 4], [0, 0, 4],
                         [1, 0, 1], [1, 0, 2]], dtype=float)
    indices = np.array([[0, 1, 4], [1, 2, 4], [2, 5, 4], [2, 3, 5], [3, 0, 5]],
                       dtype=np.uint32).ravel()
    out_v, out_i, parent = _slice(vertices, indices, [.5, 1.5, 2.5])
    f = out_i.reshape(-1, 3)
    area = np.linalg.norm(np.cross(out_v[f[:, 1]] - out_v[f[:, 0]],
                                   out_v[f[:, 2]] - out_v[f[:, 0]]), axis=1).sum() * .5
    assert area == pytest.approx(15.5)
    assert len(parent) == len(f)
    assert out_i.size > indices.size


def test_slice_empty_mesh_is_empty():
    v = np.empty((0, 3))
    i = np.empty(0, dtype=np.uint32)
    out_v, out_i, parents = _slice(v, i, [.1])
    assert out_v.shape == (0, 3) and out_i.size == 0 and parents.size == 0


def test_slice_nonmanifold_mesh_is_an_error():
    vertices, indices = _box_mesh()
    with pytest.raises(ValueError, match='non-manifold'):
        _slice(vertices, np.r_[indices, indices[:3]], [.1])


def test_slice_invalid_region_is_an_error(monkeypatch):
    from aodt_py import mesh_coplanar
    vertices, indices = _box_mesh()
    monkeypatch.setattr(mesh_coplanar, '_region_polygon', lambda *args: None)
    with pytest.raises(ValueError, match='trace planar region'):
        _slice(vertices, indices, [.1])


def test_interior_invalid_metadata_does_not_reach_native_slicer(monkeypatch, caplog):
    import logging
    from aodt_py.generators import interiors
    scene = _interior_scene()
    scene.buildings[0].material_tags = np.array([1, 2])
    original = scene.buildings[0].vertices.copy()
    def unexpected(*args, **kwargs):
        pytest.fail('contour extraction must not run after metadata validation fails')
    monkeypatch.setattr(interiors.tessellation_tools, 'extract_z_contours', unexpected)
    with caplog.at_level(logging.WARNING, logger=interiors.logger.name):
        assert interiors.generate_interiors(scene) == {}
    np.testing.assert_array_equal(scene.buildings[0].vertices, original)
    assert any('test_building' in r.getMessage() and 'material_tags' in r.getMessage()
               for r in caplog.records if r.levelno == logging.WARNING)


def test_interior_contours_preserve_source_numbering_and_shared_endpoints(monkeypatch):
    from aodt_py.generators import interiors
    scene = _interior_scene()
    original = scene.buildings[0].vertices.copy()
    native_orientation = interiors.tessellation_tools.building_orientation

    def checked_orientation(vertices, rings):
        np.testing.assert_array_equal(vertices[:len(original)], original)
        pairs = rings.reshape(-1, 2)
        assert len(np.unique(rings)) < len(rings)
        assert np.all(pairs[:, 0] != pairs[:, 1])
        return native_orientation(vertices, rings)

    monkeypatch.setattr(interiors.tessellation_tools, 'building_orientation', checked_orientation)
    assert scene.buildings[0].name in interiors.generate_interiors(scene)


def test_contour_extraction_failure_skips_only_that_building(monkeypatch, caplog):
    import copy
    import logging
    from aodt_py.generators import interiors
    scene = _interior_scene()
    bad = copy.deepcopy(scene.buildings[0])
    bad.name = 'bad_building'
    bad.vertices = bad.vertices + [100.0, 0.0, 0.0]
    scene.buildings.insert(0, bad)
    original_v, original_i = bad.vertices.copy(), bad.indices.copy()
    real = interiors.tessellation_tools.extract_z_contours
    def fail_for_bad(vertices, indices, levels):
        if vertices[:, 0].min() >= 100.0:
            raise ValueError('invalid contour input')
        return real(vertices, indices, levels)
    monkeypatch.setattr(interiors.tessellation_tools, 'extract_z_contours', fail_for_bad)
    with caplog.at_level(logging.WARNING, logger=interiors.logger.name):
        result = interiors.generate_interiors(scene)
    # The bad building is skipped untouched; the next one still gets its interior.
    assert 'bad_building' not in result
    assert 'test_building' in result
    np.testing.assert_array_equal(bad.vertices, original_v)
    np.testing.assert_array_equal(bad.indices, original_i)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert sum('bad_building' in m and 'invalid contour input' in m for m in warnings) == 1
    assert any('failed for 1 building(s)' in m for m in warnings)


def test_slice_guard_rejects_pinch_column_overfull():
    # Two boxes sharing a corner column whose vertical extents differ: the
    # index mesh is manifold, but slicing both at one level creates matching
    # cut endpoints and a welded 4-face edge -- the slicer must refuse to
    # add that defect class.
    from aodt_py.mesh_validate import index_components, repair_shell, shell_defects

    va, fa = _box_mesh()
    vb, fb = _box_mesh()
    vb = vb * [1.0, 1.0, 6.0 / 9.0] + [20.0, 10.0, 0.0]
    v = np.vstack([va, vb])
    i = np.concatenate([fa, fb + len(va)])
    with pytest.raises(RuntimeError, match='defects'):
        _slice(v, i, [3.1])
    vr, fr, _ = repair_shell(v, i)
    parts = index_components(vr, fr)
    assert len(parts) == 2
    for pv, pf in parts:
        sv, si, _ = _slice(pv, pf.ravel(), [3.1])
        assert shell_defects(sv, si)['overfull_edges'] == 0



def test_flatten_regions_removes_mm_warp_but_keeps_real_facets():
    from aodt_py.mesh_coplanar import flatten_regions
    vertices, indices = _box_mesh()
    warped = vertices.copy()
    warped[5, 1] -= 3e-3          # corner pushed 3 mm out of the front (y=0) and right (x=20) walls
    out, stats = flatten_regions(warped, indices, max_move_m=5e-3, dist_tol_m=5e-3)
    assert stats['vertices_moved'] >= 1 and stats['max_move_mm'] <= 5.0
    n = _normals(out, indices)
    # every face is exactly planar again: both triangles of each quad share a normal
    for q in range(6):
        assert np.allclose(n[q], n[q + 6], atol=1e-9)
    # the fitted plane is a least-squares one: the corner ends between its old and new position
    assert np.linalg.norm(out[5] - vertices[5]) < 3e-3
    assert np.abs(out - warped).max() <= 5e-3 + 1e-9

    # a genuinely slanted wall (2 deg) is a separate region and is not touched
    slanted = vertices.copy()
    slanted[[5, 6], 0] += 9.0 * np.tan(np.radians(2.0))       # top of right wall leans 2 deg
    out2, stats2 = flatten_regions(slanted, indices, max_move_m=5e-3, dist_tol_m=5e-3)
    np.testing.assert_allclose(out2, slanted)

    # a warp larger than the tolerance is left alone
    big = vertices.copy()
    big[5, 1] -= 2e-2
    out3, stats3 = flatten_regions(big, indices, max_move_m=5e-3, dist_tol_m=5e-3)
    np.testing.assert_allclose(out3, big)


def test_flatten_regions_leaves_an_open_mesh_with_a_boundary_sliver():
    """A sliver on an open boundary leaves the mesh unflattened, without an error.

    The zero-area face's longest edge has no second face, so there is no
    flush neighbour to absorb it into; the shell gate then goes on to its
    other candidates instead of raising.
    """
    from aodt_py.mesh_coplanar import flatten_regions
    from aodt_py.shell_gate import gate_shell
    vertices = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [3, 0, 0]], dtype=np.float64)
    indices = np.array([0, 1, 2, 0, 2, 3, 0, 1, 4])
    out, stats = flatten_regions(vertices, indices)
    np.testing.assert_array_equal(out, vertices)
    assert stats['regions'] == 0
    assert gate_shell(vertices, indices).status == 'rejected'


def _repaired_candidate_groups(vertices, faces, groups):
    """Area per group of the shell gate's repair-only candidate."""
    from aodt_py.shell_gate import _candidates
    for v, f, parent, stats, repaired in _candidates(vertices, faces, 5e-3, groups[:, None], False):
        if repaired and stats is None:
            tri = f.reshape(-1, 3)
            area = 0.5 * np.linalg.norm(np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), axis=1)
            return {int(g): float(area[groups[parent] == g].sum()) for g in np.unique(groups[parent])}
    raise AssertionError('no repair candidate')


def test_dissolve_keeps_partly_overlapping_faces_of_different_groups(caplog):
    """Two coplanar squares of different groups overlapping by half stay as they are.

    No group covers the union, so one group for the whole union would tag
    the other square's area wrongly; the cluster is kept and logged.
    """
    import logging
    vertices = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0],
                         [1, 0, 0], [3, 0, 0], [3, 2, 0], [1, 2, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    with caplog.at_level(logging.INFO, logger='aodt_py.mesh_coplanar'):
        area = _repaired_candidate_groups(vertices, faces, np.array([1, 1, 2, 2]))
    assert area == pytest.approx({1: 4.0, 2: 4.0})
    assert any('different face groups' in r.getMessage() for r in caplog.records)


def test_dissolve_still_merges_a_doubled_surface_of_two_groups():
    """The same square twice, two triangulations, two groups: dissolved into one copy."""
    vertices = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3]])
    area = _repaired_candidate_groups(vertices, faces, np.array([1, 1, 2, 2]))
    assert area == pytest.approx({1: 4.0})


def test_interior_repair_removes_grid_cut_artifacts_and_keeps_open_boundary():
    """A slab with a needle, a 2 mm seam and a T-junction (what cutLines
    leaves along the contour) comes out clean; its boundary stays open."""
    from aodt_py.generators.interiors import _repair_interior
    from aodt_py.mesh_validate import shell_defects
    # 4 x 4 slab: two quads sharing edge (1,4); the right quad is fanned from
    # a vertex 2 mm off vertex 4 (seam) and a vertex on edge (1,4) (T-junction);
    # plus a needle along the bottom edge.
    v = np.array([[0, 0, 0], [2, 0, 0], [4, 0, 0], [0, 4, 0], [2, 4, 0], [4, 4, 0],
                  [2, 4.002, 0],            # 6: 2 mm seam twin of 4
                  [2, 1.5, 0],              # 7: T-junction vertex on edge (1,4)
                  [1.0, 0.00005, 0]], dtype=float)  # 8: needle apex on bottom edge
    f = np.array([[0, 1, 4], [0, 4, 3],                       # left quad
                  [1, 2, 7], [2, 5, 7], [5, 6, 7],            # right quad fanned from 7
                  [0, 8, 1]], dtype=np.uint32)                # needle
    d0 = shell_defects(v, f)
    assert d0['t_junctions'] and d0['near_duplicate_vertex_pairs'] and d0['zero_area_tris']
    v2, f2, ok = _repair_interior(v, f.reshape(-1))
    assert ok
    d = shell_defects(v2, f2)
    assert d['t_junctions'] == 0 and d['near_duplicate_vertex_pairs'] == 0
    assert d['zero_area_tris'] == 0 and d['overfull_edges'] == 0
    assert d['open_edges'] > 0                # still an open slab
    assert np.isclose(abs(_signed_area(v2, f2)), 16.0, atol=1e-2)   # seam weld moves the rim by <= 5 mm


def _signed_area(v, f):
    f = np.asarray(f).reshape(-1, 3)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return 0.5 * n[:, 2].sum()


def test_reslicing_a_sliced_shell_at_the_same_levels_is_a_no_op():
    """A floor-sliced shell read back from float32 USD and sliced again at
    the same levels must not grow hairline strips next to the old rings."""
    from aodt_py.mesh_validate import shell_defects
    v, i = _box_mesh()
    sv, si, _ = _slice(v, i.reshape(-1), [3.1, 6.1])
    n_first = len(si) // 3
    # float32 storage in cm, as the exporter does, then back to metres
    stored = (np.asarray(sv, dtype=np.float32) * 100.0).astype(np.float32) / np.float32(100.0)
    rv, ri, _ = _slice(stored.astype(np.float64), si, [3.1, 6.1])
    assert len(ri) // 3 == n_first
    assert shell_defects(rv, ri)['ok']
    assert np.abs(np.sort(np.unique(np.round(rv[:, 2], 6))) - np.array([0, 3.1, 6.1, 9.0])).max() < 1e-4


def test_contour_input_puts_existing_vertex_rings_on_the_level():
    from aodt_py.generators.interiors import _snap_vertices_to_levels
    z = np.array([0.0, 0.0, 3.1000002, 3.0999998, 3.102, 9.0])   # a ring at 3.1 with float32 noise
    v = np.column_stack([np.arange(len(z)), np.zeros(len(z)), z])
    out = _snap_vertices_to_levels(v, np.array([3.1, 6.1]))
    np.testing.assert_array_equal(out[:, 2], [0.0, 0.0, 3.1, 3.1, 3.102, 9.0])
    np.testing.assert_array_equal(out[:, :2], v[:, :2])
    assert v[2, 2] == 3.1000002                                   # input untouched


def _pitched_roof_building(pitch_deg, ring_z):
    """Closed shell with a single roof plane pitched at *pitch_deg*, split
    into two strips by a vertex ring at height *ring_z*. Returns the
    building and the x of the ring.

    The building is 300 m long so that at 2 degrees its ridge (11.5 m) leaves
    the headroom ``floor_levels`` requires above a second slab."""
    from aodt_py.scene_data import BuildingMesh
    length, width, eave = 300.0, 20.0, 1.0
    t = np.tan(np.radians(pitch_deg))
    x_ring = (ring_z - eave) / t
    z_far = eave + length * t
    v = np.array([
        [0, 0, 0], [length, 0, 0], [length, width, 0], [0, width, 0],      # 0-3 base
        [0, 0, eave], [x_ring, 0, ring_z], [length, 0, z_far],              # 4-6 roof y=0
        [length, width, z_far], [x_ring, width, ring_z], [0, width, eave],  # 7-9 roof y=W
    ], dtype=np.float64)
    polygons = [[0, 1, 2, 3], [0, 3, 9, 4], [1, 2, 7, 6], [0, 1, 6, 5, 4],
                [3, 2, 7, 8, 9], [4, 5, 8, 9], [5, 6, 7, 8]]
    centre = v.mean(axis=0)
    tris = []
    for poly in polygons:
        fan = [[poly[0], poly[k], poly[k + 1]] for k in range(1, len(poly) - 1)]
        n = np.cross(v[poly[1]] - v[poly[0]], v[poly[2]] - v[poly[0]])
        if np.dot(n, v[poly].mean(axis=0) - centre) < 0:   # convex: orient outward
            fan = [f[::-1] for f in fan]
        tris += fan
    labels = np.zeros(len(tris), dtype=np.int32)
    building = BuildingMesh(
        name='pitched', vertices=v, indices=np.asarray(tris, dtype=np.uint32).ravel(),
        surface_tags=labels.copy(), material_tags=labels.copy(), polygon_index=labels.copy(),
    )
    return building, x_ring


def test_slab_outline_on_a_vertex_ring_of_a_shallow_roof_is_exact(monkeypatch):
    """A slab level that coincides with a roof vertex ring is contoured on
    the slab plane itself. Moving the contour plane up by dz and only
    restoring z shifts the outline by dz / tan(pitch) (0.29 m for 1 cm at
    2 degrees); the outline must stay within 1 mm of the exact plane."""
    from types import SimpleNamespace
    from aodt_py.generators import interiors
    level = 0.1 + interiors.FLOOR_HEIGHT        # second slab, from the base at 0
    building, x_ring = _pitched_roof_building(2.0, level)
    seen = []
    native_orientation = interiors.tessellation_tools.building_orientation

    def capture(vertices, rings):
        seen.append((np.array(vertices), np.array(rings)))
        return native_orientation(vertices, rings)

    monkeypatch.setattr(interiors.tessellation_tools, 'building_orientation', capture)
    interiors.generate_interiors(SimpleNamespace(buildings=[building]))
    assert len(seen) == 1
    vertices, rings = seen[0]
    pts = vertices[rings]
    on_slab = pts[np.abs(pts[:, 2] - level) < 1e-6]
    assert len(on_slab)
    # The slab section is the rectangle x_ring..300 by 0..20.
    assert on_slab[:, 0].min() == pytest.approx(x_ring, abs=1e-3)
    assert on_slab[:, 0].max() == pytest.approx(300.0, abs=1e-3)
    assert on_slab[:, 1].min() == pytest.approx(0.0, abs=1e-3)
    assert on_slab[:, 1].max() == pytest.approx(20.0, abs=1e-3)


def test_floor_levels_reuse_existing_rings_within_1cm():
    from aodt_py.generators.interiors import _reuse_existing_rings
    ring = np.array([3.1031, 3.1031, 3.1030999, 3.1031001])   # a ring 3.1 mm above the computed level
    z = np.concatenate([[0.0, 0.0, 0.0, 9.0, 9.0], ring])
    out = _reuse_existing_rings(np.array([3.1, 6.1]), z)
    assert out[0] == pytest.approx(3.1031, abs=1e-6) and out[1] == 6.1
    # two stray vertices are not a ring
    np.testing.assert_array_equal(_reuse_existing_rings(np.array([3.1]), np.array([0, 3.103, 3.107, 9.0])), [3.1])


def test_corner_overlap_of_triangles_sharing_one_vertex():
    from aodt_py.mesh_coplanar import _corners_overlap

    P2 = np.array([[0, 0], [2, 0], [0, 2], [-2, 0], [-1, 1], [2, 1], [1, 2], [0, -2], [1, 1]],
                  dtype=np.float64)
    fa = np.array([[0, 1, 2]] * 5)    # the corner at vertex 0 spans 0..90 degrees
    fb = np.array([
        [0, 4, 3],   # 135..180 degrees: apart
        [0, 5, 6],   # inside the first corner: overlap
        [0, 3, 7],   # 180..270 degrees: apart
        [0, 8, 7],   # 270 round to 45 degrees: overlaps 0..45
        [3, 0, 7],   # the same as the third, apex listed second: apart
    ])
    in_b = (fa[:, :, None] == fb[:, None, :]).any(axis=2)
    assert _corners_overlap(P2, fa, fb, in_b).tolist() == [False, True, False, True, False]
    flat, other = np.array([[0, 1, 3]]), np.array([[0, 5, 6]])   # a flat corner is always measured
    assert _corners_overlap(P2, flat, other, (flat[:, :, None] == other[:, None, :]).any(axis=2)).tolist() == [True]


def _shed_mesh():
    """Closed shed: 10 x 10 m footprint, a single roof plane rising from 6 m
    (x = 0) to 9 m (x = 10), fanned from an interior roof vertex at (5, 5, 7.5)."""
    a0, b0, c0, d0 = [0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]
    A, B, C, D, R = [0, 0, 6], [10, 0, 9], [10, 10, 9], [0, 10, 6], [5, 5, 7.5]
    vertices = np.array([a0, b0, c0, d0, A, B, C, D, R], dtype=np.float64)
    faces = np.array([[0, 3, 2], [0, 2, 1],            # floor
                      [0, 1, 5], [0, 5, 4],            # y = 0
                      [1, 2, 6], [1, 6, 5],            # x = 10
                      [2, 3, 7], [2, 7, 6],            # y = 10
                      [3, 0, 4], [3, 4, 7],            # x = 0
                      [8, 4, 5], [8, 5, 6], [8, 6, 7], [8, 7, 4]])   # roof fan
    centre = vertices.mean(axis=0)
    tri = vertices[faces]
    outward = np.einsum('ij,ij->i', np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                        tri.mean(axis=1) - centre) > 0
    assert outward.all()
    return vertices, faces.astype(np.uint32).ravel()


def test_ring_snap_does_not_move_a_vertex_off_a_sloped_plane():
    # The roof's interior vertex lies 30 um above a level. Moving it onto the
    # level (z only) would take it off the roof plane and split the roof;
    # every output face must stay on its source face's plane.
    vertices, indices = _shed_mesh()
    out_v, out_i, parents = _slice(vertices, indices, [3.1, 7.5 - 3e-5])
    _assert_preserved(vertices, indices, out_v, out_i, parents)


def test_strip_rebuilds_a_run_through_a_vertex_shared_by_two_rings(monkeypatch):
    # The wall of test_slice_preserves_a_hole_touching_the_outer_boundary, with
    # a vertex X in the middle of the bottom edge. The hole touches the outer
    # ring at the corner P, so P is on both rings. If the strip polygon leaves
    # X out (an intersection that drops collinear vertices), the run P..Q of
    # the outer ring must put it back.
    from shapely.geometry import MultiPolygon, Polygon

    def ring_without_collinear(coords):
        pts = [np.asarray(c, dtype=float) for c in coords[:-1]]

        def turn(a, b, c):
            return (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        keep = [p for k, p in enumerate(pts) if turn(pts[k - 1], p, pts[(k + 1) % len(pts)]) != 0]
        return [tuple(p) for p in keep]

    def without_collinear(geom):
        parts = [Polygon(ring_without_collinear(g.exterior.coords),
                         [ring_without_collinear(r.coords) for r in g.interiors])
                 for g in getattr(geom, 'geoms', [geom]) if not g.is_empty]
        return parts[0] if len(parts) == 1 else MultiPolygon(parts)

    vertices = np.array([[0, 0, 0], [4, 0, 0], [4, 0, 4], [0, 0, 4],
                         [1, 0, 1], [1, 0, 2], [2, 0, 0]], dtype=float)
    indices = np.array([[0, 6, 4], [6, 1, 4], [1, 2, 4], [2, 5, 4], [2, 3, 5], [3, 0, 5]],
                       dtype=np.uint32).ravel()
    intersection = Polygon.intersection
    monkeypatch.setattr(Polygon, 'intersection',
                        lambda self, other, *a, **k: without_collinear(intersection(self, other, *a, **k)))
    out_v, out_i, parents = _slice(vertices, indices, [.5, 1.5, 2.5])
    f = out_i.reshape(-1, 3)
    on_x = np.flatnonzero(np.all(out_v == vertices[6], axis=1))
    assert len(on_x) == 1 and np.isin(f, on_x).any()
    area = np.linalg.norm(np.cross(out_v[f[:, 1]] - out_v[f[:, 0]],
                                   out_v[f[:, 2]] - out_v[f[:, 0]]), axis=1).sum() * .5
    assert area == pytest.approx(15.5)
