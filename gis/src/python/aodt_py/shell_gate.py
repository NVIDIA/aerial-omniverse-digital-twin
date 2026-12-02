# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source-agnostic export gate for exterior building shells.

Every building the pipeline emits -- composed from OSM parts, parsed from
CityGML, or read back from USD -- goes through :func:`gate_shell`, which
tries a short list of candidates (coplanar re-triangulation, make-manifold
repair, raw) and accepts the first one that satisfies the export contract
(:func:`aodt_py.mesh_validate.shell_defects`) *and* preserves the input's
closedness, volume, extent and size. A shell that no candidate can bring
under the contract is either kept with a warning (closed but defective) or
rejected (holes) for the caller's fallback.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterator, Optional

import numpy as np

from .mesh_coplanar import flatten_regions, retriangulate_coplanar
from .mesh_validate import (
    WELD_TOL_M,
    _edge_tables,
    index_components,
    repair_shell,
    shell_defects,
    signed_volume,
    split_components,
    weld_vertices,
)

if TYPE_CHECKING:
    from .scene_data import BuildingCollection, BuildingMesh

logger = logging.getLogger(__name__)

GATE_KEYS = (
    "open_edges",
    "overfull_edges",
    "winding_conflicts",
    "zero_area_tris",
    "duplicate_faces",
    "near_duplicate_vertex_pairs",
    "bad_junctions",
    "t_junctions",
)

# Surveyed (GML) and re-imported (USD) shells arrive as polygon islands whose
# shared edges agree only to mm; weld them before anything else.
SOURCE_WELD_TOL_M = 5e-3
VOLUME_REL_TOL = 5e-3
MAX_FACE_GROWTH = 3
MAX_SPLIT_PIECES = 16

Shell = tuple[np.ndarray, np.ndarray, np.ndarray]  # vertices, flat uint32 indices, parent


@dataclass
class GateResult:
    """Outcome of :func:`gate_shell`."""

    status: str                    # clean | repaired | split | residual | rejected | empty
    shells: list[Shell] = field(default_factory=list)
    defects: dict = field(default_factory=dict)
    stats: Optional[dict] = None   # retriangulate_coplanar stats of the chosen candidate
    reasons: list[str] = field(default_factory=list)
    invariants: dict = field(default_factory=dict)
    repaired: bool = False
    touched: bool = True           # False when the raw input was returned as-is

    @property
    def accepted(self) -> bool:
        """True when ``shells`` should replace the input geometry."""
        return self.status in ("clean", "repaired", "split", "residual")

    def contract(self) -> dict:
        """Compact per-building record for :attr:`BuildingMesh.contract`."""
        residual = {k: int(self.defects[k]) for k in GATE_KEYS if self.defects.get(k)}
        return {"status": self.status, "repaired": self.repaired, "touched": self.touched,
                "residual": residual}


def _is_closed(F) -> bool:
    undirected, _ = _edge_tables(np.asarray(F, dtype=np.int64).reshape(-1, 3))
    return all(len(ts) == 2 for ts in undirected.values())


def _candidates(V, F, weld_tol_m, face_groups, retriangulate, prefer_raw=False) -> Iterator[tuple]:
    """Yield ``(vertices, faces, parent, stats, repaired)`` lazily, best first."""
    if prefer_raw:
        # Imported geometry that already passes is left as it came, up to
        # the merge of exactly coincident vertices (polygon islands).
        P0, F0 = weld_vertices(V, F, WELD_TOL_M)
        yield P0, F0, np.arange(len(F0)), None, False
    Pw, Fw = weld_vertices(V, F, weld_tol_m)
    # Faces the source meant to be flat but recorded with noise up to the
    # weld tolerance are flattened first (vertices move <= weld_tol_m), so the
    # re-triangulated faces are exactly planar and edges keep constant normals.
    Pw, _ = flatten_regions(Pw, Fw, max_move_m=weld_tol_m, dist_tol_m=weld_tol_m)
    ident = np.arange(len(Fw))

    def _retri(v, f, parent, groups):
        if not retriangulate:
            return None
        try:
            out = retriangulate_coplanar(v, f, face_groups=groups, return_parent=True)
        except Exception:  # never let cleanup lose a shell
            logger.exception("shell gate: coplanar re-triangulation raised; skipping candidate")
            return None
        if out is None:
            return None
        cv, ci, cstats, cparent = out
        return cv, ci.reshape(-1, 3), parent[cparent], cstats

    c = _retri(Pw, Fw, ident, face_groups)
    if c is not None:
        yield (*c, False)
    rv, rf, _, rparent = repair_shell(Pw, Fw, weld_tol_m, return_parent=True, face_groups=face_groups)
    rgroups = None if face_groups is None else face_groups[rparent]
    c = _retri(rv, rf, rparent, rgroups)
    if c is not None:
        yield (*c, True)
    yield rv, rf, rparent, None, True
    if not prefer_raw:
        yield V, F, np.arange(len(F)), None, False


def _split(v, f, parent, pieces) -> Optional[list[Shell]]:
    # A building is a handful of solids at most; hundreds of pieces means
    # polygon islands, which no per-piece check will rescue.
    if len(pieces) > MAX_SPLIT_PIECES:
        return None
    for pv, pf, _ in pieces:
        s = shell_defects(pv, pf)
        if not (s["ok"] and s["components"] == 1):
            return None
    return [(pv, pf.reshape(-1).astype(np.uint32), parent[sel]) for pv, pf, sel in pieces]


def _gate_candidate(v, f, parent):
    """``(shells, defects)``: accepted shell list (split if needed) or None."""
    d = shell_defects(v, f)
    if d["ok"]:
        if d["components"] == 1:
            return [(v, f.reshape(-1).astype(np.uint32), parent)], d
        pieces = split_components(v, f, return_parent=True)
        if len(pieces) >= 2:
            shells = _split(v, f, parent, pieces)
            if shells is not None:
                return shells, d
        return None, d
    # Repair's unpinch cuts pinched shells into coincident-but-distinct
    # pieces that a welded re-check would merge back; gate each raw-index
    # component on its own.
    pieces = index_components(v, f, return_parent=True)
    if len(pieces) >= 2:
        shells = _split(v, f, parent, pieces)
        if shells is not None:
            return shells, d
    return None, d


def _check_invariants(ref: dict, shells: list[Shell], weld_tol_m: float) -> list[str]:
    """Reasons a candidate must not replace the input, empty when it may."""
    bad = []
    n_faces = sum(len(i) // 3 for _, i, _ in shells)
    if n_faces > MAX_FACE_GROWTH * ref["faces"] + 12:
        bad.append("invariant:face_growth")
    lo = np.min([v.min(axis=0) for v, _, _ in shells], axis=0)
    hi = np.max([v.max(axis=0) for v, _, _ in shells], axis=0)
    slack = weld_tol_m + 1e-6
    if (lo < ref["lo"] - slack).any() or (hi > ref["hi"] + slack).any():
        bad.append("invariant:aabb")
    if ref["closed"]:
        vols = [signed_volume(v, i) for v, i, _ in shells]
        # Every output shell keeps the input's winding, outward or inward
        # (a zero-volume input is left to the volume check).
        sign = np.sign(ref["volume"])
        if sign != 0 and any(vol * sign < 0 for vol in vols):
            bad.append("invariant:orientation")
        elif abs(sum(abs(vol) for vol in vols) - abs(ref["volume"])) > VOLUME_REL_TOL * abs(ref["volume"]):
            bad.append("invariant:volume")
    return bad


def gate_shell(
    vertices,
    indices,
    *,
    weld_tol_m: float = WELD_TOL_M,
    face_groups: Optional[np.ndarray] = None,
    retriangulate: bool = True,
    prefer_raw: bool = False,
) -> GateResult:
    """Bring one exterior shell under the export contract.

    Candidates are tried lazily (coplanar re-triangulation of the welded
    input, re-triangulation of its make-manifold repair, the repair alone,
    the raw input -- or the raw input first with *prefer_raw*, for imported
    geometry that must not be touched when it already passes); the first that passes :func:`shell_defects` -- as one
    shell or as individually clean components -- and keeps the input's
    closedness, orientation, volume (0.5 %), extent and face count is
    returned. Otherwise the closed candidate with the fewest defect classes
    is returned as ``residual`` (caller keeps it and warns), or the result
    is ``rejected`` when every candidate has holes.
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if F.size == 0 or V.size == 0:
        return GateResult("empty", reasons=["empty"])
    if face_groups is not None:
        face_groups = np.asarray(face_groups).reshape(len(F), -1)

    _, Fw0 = weld_vertices(V, F, weld_tol_m)
    ref = {
        "faces": len(F), "lo": V.min(axis=0), "hi": V.max(axis=0),
        "closed": _is_closed(Fw0), "volume": signed_volume(V, F),
    }

    best = None
    for ai, (v, f, parent, stats, repaired) in enumerate(
        _candidates(V, F, weld_tol_m, face_groups, retriangulate, prefer_raw)
    ):
        shells, d = _gate_candidate(v, f, parent)
        invariants: list[str] = []
        if shells is not None:
            invariants = _check_invariants(ref, shells, weld_tol_m)
            if not invariants:
                status = "split" if len(shells) > 1 else ("repaired" if repaired else "clean")
                return GateResult(status, shells, d, stats, [], ref | {"violations": []}, repaired,
                                  touched=repaired or stats is not None)
        n_nonzero = sum(1 for k in GATE_KEYS if d[k]) + (d["components"] != 1) + len(invariants)
        # Closed candidates always outrank open ones: a shell with holes
        # routes to the caller's fallback, a closed defective shell is kept.
        key = (d["open_edges"] > 0, n_nonzero, ai)
        if best is None or key < best[0]:
            best = (key, v, f, parent, stats, repaired, d, invariants)

    _, bv, bf, bparent, bstats, brepaired, bd, binv = best
    reasons = [k for k in GATE_KEYS if bd[k]] + (["components"] if bd["components"] != 1 else []) + binv
    shell = (bv, bf.reshape(-1).astype(np.uint32), bparent)
    touched = brepaired or bstats is not None
    if bd["open_edges"] > 0:
        return GateResult("rejected", [shell], bd, bstats, reasons, ref | {"violations": binv}, brepaired, touched)
    return GateResult("residual", [shell], bd, bstats, reasons, ref | {"violations": binv}, brepaired, touched)


# ---------------------------------------------------------------------------
# BuildingMesh integration
# ---------------------------------------------------------------------------

PER_FACE_ATTRS = ("surface_tags", "material_tags", "polygon_index")
PER_VERTEX_ATTRS = ("polygon_uv", "texture_index")


def face_attributes(b: "BuildingMesh") -> tuple[dict[str, np.ndarray], Optional[np.ndarray]]:
    """Validated per-face attributes of *b* and their stacked group matrix.

    Raises ``ValueError`` for malformed per-face or per-vertex arrays.
    """
    for name, shape in (("polygon_uv", (len(b.vertices), 2)), ("texture_index", (len(b.vertices),))):
        value = getattr(b, name)
        if value is not None and (np.shape(value) != shape or not np.isfinite(value).all()):
            raise ValueError(f"{name} must contain finite per-vertex data with shape {shape}")
    attributes: dict[str, np.ndarray] = {}
    face_count = b.indices.size // 3
    for name in PER_FACE_ATTRS:
        value = getattr(b, name)
        if value is None:
            continue
        value = np.asarray(value)
        if (value.ndim != 1 or len(value) not in (1, face_count)
                or not np.issubdtype(value.dtype, np.integer)):
            raise ValueError(f"{name} must contain one integer ID or one per triangle")
        attributes[name] = np.broadcast_to(value, (face_count,)) if len(value) == 1 else value
    groups = np.column_stack(list(attributes.values())) if attributes else None
    return attributes, groups


def snapshot_textures(b: "BuildingMesh") -> None:
    """Keep the raw textured geometry for export before the shell is rewritten.

    Idempotent: the first snapshot (the importer's vertex/UV correspondence)
    wins, since later stages weld or re-triangulate and break per-vertex UVs.
    """
    if b._tex_vertices is not None:
        return
    if b.textures is None and b.polygon_uv is None and b.texture_index is None:
        return
    b._tex_vertices = b.vertices.copy()
    b._tex_indices = b.indices.copy()
    if b.polygon_uv is not None:
        b._tex_uv = b.polygon_uv.copy()
    if b.texture_index is not None:
        b._tex_texture_index = b.texture_index.copy()


def _apply_shell(b: "BuildingMesh", shell: Shell, attributes: dict[str, np.ndarray], name: str) -> "BuildingMesh":
    from .scene_data import BuildingMesh

    v, i, parent = shell
    out = BuildingMesh(name=name, vertices=np.ascontiguousarray(v), indices=i,
                       textures=b.textures)
    for attr, values in attributes.items():
        setattr(out, attr, np.ascontiguousarray(values[parent]))
    return out


def _split_names(buildings: "BuildingCollection", name: str, n: int) -> list[str]:
    """Names of the *n* pieces of a split building, none already in use.

    Piece ``k`` is ``<name>_c<k>``, or ``<name>_c<k>_<j>`` with the smallest
    free ``j`` when another building has that name, since
    :meth:`BuildingCollection.add` replaces by name.
    """
    names: list[str] = []
    for k in range(n):
        base = cand = f"{name}_c{k}"
        j = 0
        while cand in buildings.buildings or cand in names:
            j += 1
            cand = f"{base}_{j}"
        if cand != base:
            logger.info("shell gate: %s piece %d named %s (%s is taken)", name, k, cand, base)
        names.append(cand)
    return names


def _split_texture_snapshots(b: "BuildingMesh", shells: list[Shell], weld_tol_m: float) -> Optional[list]:
    """Texture snapshot ``(vertices, indices, uv, texture_index)`` of each piece of a split building.

    The pieces' ``parent`` arrays point at the faces the gate ran on, but
    re-triangulation keeps one source face per flat region, so they do not
    list every source face. Each welded component of the snapshot therefore
    goes whole to the piece holding most of the faces that descend from it
    (a component no piece descends from stays with piece 0), and every
    textured triangle is exported once. An entry is ``None`` for a piece
    without textured faces. Returns ``None`` when the snapshot is not the
    mesh the gate ran on, since its faces then do not match ``parent``.
    """
    tv, ti = b._tex_vertices, b._tex_indices
    if not (np.array_equal(ti, b.indices) and np.array_equal(tv, b.vertices)):
        return None
    faces = np.asarray(ti, dtype=np.int64).reshape(-1, 3)
    pieces = split_components(tv, faces, weld_tol_m, return_parent=True)
    comp = np.empty(len(faces), dtype=np.int64)
    for c, (_, _, sel) in enumerate(pieces):
        comp[sel] = c
    votes = np.zeros((len(pieces), len(shells)), dtype=np.int64)
    for k, (_, _, parent) in enumerate(shells):
        np.add.at(votes, (comp[parent], k), 1)
    piece_of = np.argmax(votes, axis=1)[comp]
    out: list = []
    for k in range(len(shells)):
        sel = np.flatnonzero(piece_of == k)
        if not len(sel):
            out.append(None)
            continue
        used, inv = np.unique(faces[sel].reshape(-1), return_inverse=True)
        out.append((
            tv[used], inv.reshape(-1).astype(np.uint32),
            None if b._tex_uv is None else b._tex_uv[used],
            None if b._tex_texture_index is None else b._tex_texture_index[used],
        ))
    return out


def clean_building_collection(
    buildings: "BuildingCollection",
    *,
    weld_tol_m: float = SOURCE_WELD_TOL_M,
    skip_gated: bool = True,
) -> dict[str, int]:
    """Run :func:`gate_shell` over every building not yet under contract.

    Accepted shells replace the building geometry in place (per-face
    attributes remapped, per-vertex texture data moved to the export
    snapshot); split shells become ``<name>_c<k>`` (``<name>_c<k>_<j>`` when
    another building has that name), each with the snapshot of its own part
    (:func:`_split_texture_snapshots`); rejected shells are kept
    unchanged with a warning. Each building's :attr:`BuildingMesh.contract`
    records the outcome. A building whose attributes or gate run raise is
    kept unchanged (contract left unset), logged at WARNING and counted as
    ``failed``; the remaining buildings are still processed. Returns
    per-status counts.
    """
    counts: dict[str, int] = {}
    for name in list(buildings.names):
        b = buildings[name]
        if skip_gated and b.contract is not None:
            counts["skipped"] = counts.get("skipped", 0) + 1
            continue
        try:
            attributes, groups = face_attributes(b)
            snapshot_textures(b)
            res = gate_shell(b.vertices, b.indices, weld_tol_m=weld_tol_m, face_groups=groups,
                             prefer_raw=True)
        except Exception as exc:  # one malformed building must not abort the export
            counts["failed"] = counts.get("failed", 0) + 1
            logger.warning("shell gate: %s skipped, geometry left unchanged (%s: %s)",
                           name, type(exc).__name__, exc)
            continue
        counts[res.status] = counts.get(res.status, 0) + 1
        if res.status == "residual":
            logger.warning("shell gate: %s kept with residual defects (%s)", name, ", ".join(res.reasons))
        elif not res.accepted:
            logger.warning("shell gate: %s not brought under contract (%s); geometry left unchanged",
                           name, ", ".join(res.reasons) or res.status)
            b.contract = res.contract()
            continue

        shells = res.shells
        names = [name] if len(shells) == 1 else _split_names(buildings, name, len(shells))
        children = [_apply_shell(b, s, attributes, n) for s, n in zip(shells, names)]
        tex = None
        if len(children) > 1 and b._tex_vertices is not None:
            tex = _split_texture_snapshots(b, shells, weld_tol_m)
            if tex is None:
                logger.warning("shell gate: %s split in %d pieces; its texture snapshot is not the gated "
                               "mesh, so no piece keeps textures", name, len(children))
        for k, child in enumerate(children):
            child.contract = res.contract()
            child.global_surface_hash = None
            if len(children) == 1:
                child._tex_vertices, child._tex_indices = b._tex_vertices, b._tex_indices
                child._tex_uv, child._tex_texture_index = b._tex_uv, b._tex_texture_index
            elif tex is not None and tex[k] is not None:
                child._tex_vertices, child._tex_indices, child._tex_uv, child._tex_texture_index = tex[k]
            else:
                child.textures = None
        if len(children) > 1:
            del buildings.buildings[name]
        for child in children:
            buildings.add(child)

    if counts.get("failed"):
        logger.warning("shell gate: %d building(s) skipped after errors, exported ungated",
                       counts["failed"])
    logger.info("shell gate: %s", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "no buildings")
    return counts
