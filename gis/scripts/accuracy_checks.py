# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Georeferencing accuracy checks against independent references.

Runs real GML jobs on the fixtures in ``tests/gml_src`` and compares the
outputs with the *source* coordinates (parsed straight from the CityGML
``posList`` elements) and with PROJ's own geoid model — never with the
pipeline's own transforms. Run inside the container::

    ./container/run.sh python scripts/accuracy_checks.py --out /tmp/acc
    ./container/run.sh python scripts/accuracy_checks.py --out /tmp/acc --only datum vertical

Checks
------
datum      asim:crs is the datum-preserving UTM (EPSG:6691 for JGD2011) and
           building vertices, shifted by the anchor and reprojected with
           asim:crs -> WGS-84, land on the GML source vertices (cm level).
vertical   with elevation + egm96: terrain is ellipsoidal (z - N is a plausible
           orthometric height) and GML building bases sit on the terrain.
grounding  no terrain: bases at the local geoid height (the flat ground is height 0
           of the source heights) and asim:vertical_datum "ellipsoid"; with terrain:
           bases sit on the lowest terrain under their base footprint
           (the harmonizer's rule, same helper).
errors     missing geoid grid -> RuntimeError; asim:crs without an anchor ->
           ValueError on Cesium export.
cesium     3D Tiles region bounding volumes enclose the GML footprint bbox and
           writes preview.html for a visual check over OSM imagery.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pyproj
from pxr import Sdf, Usd, UsdGeom
from pyproj.transformer import TransformerGroup
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
GML_SRC = REPO / "tests" / "gml_src"
TOKYO = [str(GML_SRC / "53393589_bldg_6697_2_op.gml"),
         str(GML_SRC / "53393599_bldg_6697_2_op.gml")]
HELSINKI = [str(GML_SRC / "hel.gml")]

log = logging.getLogger("accuracy")
RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ---------------------------------------------------------------------------
# Source-of-truth readers
# ---------------------------------------------------------------------------

_POSLIST = re.compile(r"<gml:posList[^>]*>([^<]+)</gml:posList>")


def gml_points(files: list[str], lonlat_order: bool) -> np.ndarray:
    """All posList vertices as (lon, lat, h) — GML stores lat lon h for
    EPSG:6697 (authority order) and E N h for the Helsinki EPSG:3879 file."""
    pts = []
    for f in files:
        text = Path(f).read_text(encoding="utf-8", errors="ignore")
        for m in _POSLIST.finditer(text):
            vals = np.fromstring(m.group(1), sep=" ")
            if vals.size % 3:
                continue
            pts.append(vals.reshape(-1, 3))
    arr = np.vstack(pts)
    return arr if lonlat_order else arr[:, [1, 0, 2]]


def usd_world_points(stage, root: str):
    """World-space vertices (metres) of every Mesh under *root*, plus per-prim
    arrays keyed by prim path."""
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    per_prim = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        if not pts:
            continue
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        arr = np.array([xf.Transform(p) for p in pts], dtype=np.float64) * mpu
        per_prim[prim.GetPath().pathString] = arr
    allpts = np.vstack(list(per_prim.values())) if per_prim else np.zeros((0, 3))
    return allpts, per_prim


def read_georef(usd_path: Path) -> dict:
    stage = Usd.Stage.Open(str(usd_path))
    prim = stage.GetPrimAtPath("/World/ground_plane")
    out = {}
    for name in ("asim:crs", "asim:center_lat", "asim:center_lon",
                 "asim:vertical_datum", "asim:center_z"):
        out[name] = prim.GetAttribute(name).Get() if prim.HasAttribute(name) else None
    meta = json.loads((usd_path.parent / f"{usd_path.stem}_metadata.json").read_text())
    out["anchor_x"], out["anchor_y"] = meta.get("anchor_x"), meta.get("anchor_y")
    out["stage"] = stage
    return out


def geoid_undulation(lon: float, lat: float, geoid_epsg: int = 5773,
                     geog2d: str = "EPSG:4326", geog3d: str = "EPSG:4979") -> float:
    """N = h_ellipsoidal - H_orthometric straight from PROJ's grid (independent
    of aodt_py). Default EGM96 on WGS-84; pass geoid_epsg=6695 with the JGD2011
    codes (6668/6667) for GSIGEO2011, which is what EPSG:6697 heights use."""
    group = TransformerGroup(f"{geog2d}+{geoid_epsg}", geog3d,
                             always_xy=True, allow_ballpark=False)
    if not group.best_available or not group.transformers:
        raise RuntimeError("EGM96 grid unavailable — cannot compute undulation")
    _, _, h = group.transformers[0].transform(lon, lat, 0.0)
    if not math.isfinite(h) or abs(h) < 0.5:
        raise RuntimeError(f"implausible undulation {h!r} — grid not applied")
    return float(h)


# ---------------------------------------------------------------------------
# Job runners
# ---------------------------------------------------------------------------

def run_gml(out_dir: Path, name: str, files: list[str], **extra) -> Path:
    from aodt_py.jobs import gml as gml_job
    usd = out_dir / f"{name}.usd"
    tiles_ok = (
        "cesium3dtiles" not in extra.get("export_formats", [])
        or (Path(extra["cesium3dtiles_output"]) / "tileset.json").exists()
    )
    force = extra.pop("force", False)
    if usd.exists() and tiles_ok and not force:
        log.info("reusing %s", usd)
        return usd
    # The checks read geometry and georeferencing only; map.osm is not needed, and
    # writing it would download the extent from the public Overpass servers.
    cfg = {"job": "gml", "output": str(usd), "input_files": files,
           "disable_interiors": True, "export_formats": ["usd"], "publish_map_osm": False}
    cfg.update(extra)
    log.info("running gml job %s: %s", name, {k: v for k, v in cfg.items() if k != "input_files"})
    gml_job.run(cfg)
    return usd


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_datum(out: Path) -> None:
    usd = run_gml(out, "tokyo_flat", TOKYO)
    g = read_georef(usd)
    record("datum.crs_is_epsg6691", g["asim:crs"] == "EPSG:6691",
           f"asim:crs={g['asim:crs']!r} (JGD2011 / UTM 54N expected, not WGS-84 32654)")

    # Independent reference: GML lat/lon -> EPSG:6691 via PROJ only.
    src = gml_points(TOKYO, lonlat_order=False)
    to_utm = pyproj.Transformer.from_crs("EPSG:6668", g["asim:crs"], always_xy=True)
    ex, ey = to_utm.transform(src[:, 0], src[:, 1])
    ref = np.column_stack([ex, ey])

    pts, _ = usd_world_points(g["stage"], "/World/buildings/exterior")
    got = pts[:, :2] + np.array([g["anchor_x"], g["anchor_y"]])
    d, _ = cKDTree(ref).query(got, k=1)
    p50, p95, mx = np.percentile(d, 50), np.percentile(d, 95), d.max()
    record("datum.vertex_match_cm", p95 < 0.05,
           f"{len(got)} USD verts vs {len(ref)} GML verts: NN dist p50={p50*100:.2f}cm "
           f"p95={p95*100:.2f}cm max={mx*100:.1f}cm (mesh cutting may add a few new vertices)")

    # Round trip through asim:crs -> WGS-84 must reproduce the anchor lat/lon.
    to_geo = pyproj.Transformer.from_crs(g["asim:crs"], "EPSG:4326", always_xy=True)
    lon, lat = to_geo.transform(g["anchor_x"], g["anchor_y"])
    err = pyproj.Geod(ellps="GRS80").inv(lon, lat, g["asim:center_lon"], g["asim:center_lat"])[2]
    record("datum.anchor_roundtrip", err < 0.01,
           f"anchor (x,y)->WGS84 vs asim:center_lat/lon: {err*100:.2f} cm")


def check_vertical(out: Path) -> None:
    usd = run_gml(out, "tokyo_elev", TOKYO, include_elevation=True,
                  ground_source="terrarium", vertical_datum="egm96")
    g = read_georef(usd)
    record("vertical.datum_attr", g["asim:vertical_datum"] == "ellipsoid",
           f"asim:vertical_datum={g['asim:vertical_datum']!r}")

    N = geoid_undulation(g["asim:center_lon"], g["asim:center_lat"])
    terrain, _ = usd_world_points(g["stage"], "/World/ground_plane")
    i = np.argmin(np.hypot(terrain[:, 0], terrain[:, 1]))
    z_anchor = terrain[i, 2]
    ortho = z_anchor - N
    record("vertical.terrain_ellipsoidal_at_anchor", -5.0 < ortho < 80.0,
           f"terrain z={z_anchor:.2f} m, EGM96 N={N:.2f} m -> orthometric {ortho:.2f} m "
           f"(Tokyo 23-ku ground is ~0-60 m; a value near {N:.0f} m too high means N was applied twice, "
           f"near {-N:.0f} m too low means not applied)")

    # DEM vs surveyed bases (informational, not pass/fail): GML heights are
    # JGD2011 orthometric, so convert with the GSIGEO2011 undulation before
    # comparing against the (ellipsoidal) terrain. Bases are grounded onto the
    # terrain, so this reports the DEM-vs-source disagreement that grounding
    # absorbs.
    _, per = usd_world_points(g["stage"], "/World/buildings/exterior")
    N_jgd = geoid_undulation(g["asim:center_lon"], g["asim:center_lat"],
                             geoid_epsg=6695, geog2d="EPSG:6668",
                             geog3d="EPSG:6667")
    src = gml_points(TOKYO, lonlat_order=False)
    to_utm = pyproj.Transformer.from_crs("EPSG:6668", g["asim:crs"], always_xy=True)
    ex, ey = to_utm.transform(src[:, 0], src[:, 1])
    tree = cKDTree(np.column_stack([ex, ey]))
    sampler = _terrain_sampler(g["stage"])
    gaps = []
    for arr in per.values():
        base = arr[np.argmin(arr[:, 2])]
        js = tree.query_ball_point(
            base[:2] + np.array([g["anchor_x"], g["anchor_y"]]), r=0.05)
        if js:
            surveyed = float(src[js, 2].min()) + N_jgd
            gaps.append(
                float(sampler.sample(base[:2].reshape(1, 2))[0]) - surveyed)
    gaps = np.array(gaps)
    record("vertical.dem_vs_survey_median_m", True,
           f"terrain - surveyed base (GML h + GSIGEO2011 N={N_jgd:.2f}): "
           f"median={np.median(gaps):+.2f} m, p10={np.percentile(gaps,10):+.2f} "
           f"p90={np.percentile(gaps,90):+.2f} over {len(gaps)} buildings "
           f"(informational: the DEM-vs-source offset grounding absorbs; "
           f"Terrarium is a surface model biased upward by rooftops)")


def check_grounding_flat(out: Path) -> None:
    flat = read_georef(run_gml(out, "tokyo_flat", TOKYO))
    bld, per = usd_world_points(flat["stage"], "/World/buildings/exterior")
    bases = np.array([a[:, 2].min() for a in per.values()])
    # The flat ground is height 0 of the source (JGD2011) heights, lifted
    # onto the geoid like the buildings: bases sit at the local GSIGEO2011
    # undulation, an ellipsoidal height.
    undulation = geoid_undulation(flat["asim:center_lon"], flat["asim:center_lat"],
                                  geoid_epsg=6695, geog2d="EPSG:6668",
                                  geog3d="EPSG:6667")
    record("grounding.flat_bases_on_geoid", np.abs(bases - undulation).max() < 0.5,
           f"no terrain: base z range [{bases.min():.2f}, {bases.max():.2f}] m, "
           f"GSIGEO2011 N at the anchor {undulation:.2f} m")
    record("grounding.flat_ellipsoidal", flat["asim:vertical_datum"] == "ellipsoid",
           f"asim:vertical_datum={flat['asim:vertical_datum']!r}")


def _terrain_sampler(stage):
    """TerrainSampler over the USD /World/ground_plane mesh (world metres)."""
    from aodt_py.terrain_sampler import TerrainSampler
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    prim = stage.GetPrimAtPath("/World/ground_plane")
    mesh = UsdGeom.Mesh(prim)
    xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pts = np.array(
        [xf.Transform(p) for p in mesh.GetPointsAttr().Get()],
        dtype=np.float64,
    ) * mpu
    idx = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    return TerrainSampler(pts, idx)


def _usd_building_meshes(stage, root: str):
    """``{prim path: (world vertices in metres, triangle indices)}`` for
    every Mesh under *root*; polygons are fan-triangulated."""
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    out = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        idx = mesh.GetFaceVertexIndicesAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        if not pts or not idx:
            continue
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default())
        arr = np.array([xf.Transform(p) for p in pts], dtype=np.float64) * mpu
        idx = np.asarray(idx, dtype=np.int64)
        counts = (np.asarray(counts, dtype=np.int64) if counts
                  else np.full(len(idx) // 3, 3, dtype=np.int64))
        tris = []
        start = 0
        for n in counts:
            face = idx[start:start + n]
            tris += [[face[0], face[k], face[k + 1]] for k in range(1, n - 1)]
            start += n
        out[prim.GetPath().pathString] = (
            arr, np.asarray(tris, dtype=np.int64).reshape(-1))
    return out


def check_grounding_elev(out: Path) -> None:
    from aodt_py.harmonizers.terrain_buildings import (
        lowest_terrain_under_footprint,
    )
    elev = read_georef(run_gml(out, "tokyo_elev", TOKYO, include_elevation=True,
                               ground_source="terrarium", vertical_datum="egm96"))
    sampler = _terrain_sampler(elev["stage"])
    meshes = _usd_building_meshes(elev["stage"], "/World/buildings/exterior")
    diffs = []
    for arr, tris in meshes.values():
        # Same rule as the harmonizer: lowest terrain under the base
        # footprint.
        th, _ = lowest_terrain_under_footprint(sampler, arr, tris)
        diffs.append(float(arr[:, 2].min()) - th)
    diffs = np.array(diffs)
    record("grounding.elev_bases_on_terrain",
           len(diffs) > 0 and np.percentile(np.abs(diffs), 90) < 0.2,
           f"with terrain: USD base z - lowest terrain z under the base "
           f"footprint: p50={np.median(diffs):+.3f} m "
           f"p90(|.|)={np.percentile(np.abs(diffs), 90):.3f} m "
           f"over {len(diffs)} buildings (bases are snapped to the terrain)")


def check_grounding(out: Path) -> None:
    check_grounding_flat(out)
    check_grounding_elev(out)


def check_errors(out: Path) -> None:
    # (a) missing geoid grid: fresh process with PROJ_NETWORK=OFF and a PROJ_DATA
    # holding only proj.db (so PROJ itself works but no grids are present).
    data = out / "proj_nogrids"
    data.mkdir(exist_ok=True)
    shutil.copy(Path(pyproj.datadir.get_data_dir()) / "proj.db", data / "proj.db")
    # Point only pyproj at the grid-less dir (rasterio bundles its own PROJ
    # whose proj.db layout differs, so a global PROJ_DATA would break it).
    env = dict(os.environ, PROJ_NETWORK="OFF")
    # The child must run the aodt_py this process runs: a sys.path entry
    # added at run time (the test bootstrap adds one) is not inherited.
    import aodt_py
    src_python = str(Path(aodt_py.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (src_python, env.get("PYTHONPATH")) if p
    )
    code = textwrap.dedent(f"""
        import sys
        import pyproj
        pyproj.datadir.set_data_dir({str(data)!r})
        from aodt_py.jobs import gml
        try:
            gml.run({{"job": "gml", "output": {str(out / 'nogrid.usd')!r},
                     "input_files": {TOKYO!r}, "include_elevation": True,
                     "ground_source": "terrarium", "vertical_datum": "egm96",
                     "disable_interiors": True, "export_formats": ["usd"]}})
        except RuntimeError as e:
            print("RUNTIME_ERROR:", e); sys.exit(0)
        print("NO_ERROR"); sys.exit(1)
    """)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    record("errors.missing_geoid_grid", r.returncode == 0 and "RUNTIME_ERROR" in tail,
           tail[:300] or r.stderr.strip().splitlines()[-1][:300])

    # (b) asim:crs but no anchor -> ValueError before any glTF work.
    from aodt_py.cesium3dtiles.helpers import export_usd_to_cesium3dtiles
    p = out / "noanchor.usd"
    stage = Usd.Stage.CreateNew(str(p))
    UsdGeom.Xform.Define(stage, "/World")
    gp = UsdGeom.Xform.Define(stage, "/World/ground_plane").GetPrim()
    gp.CreateAttribute("asim:crs", Sdf.ValueTypeNames.String).Set("EPSG:32654")
    stage.GetRootLayer().Save()
    try:
        export_usd_to_cesium3dtiles(p, out / "noanchor_tiles")
        record("errors.cesium_no_anchor", False, "export did not raise")
    except (ValueError, RuntimeError) as e:
        # Fails early in export_usd_to_cesium3dtiles (RuntimeError naming
        # asim:center_lat/lon); _build_mago_cmd's ValueError is the second guard.
        msg = str(e).lower()
        record("errors.cesium_no_anchor", "center_lat" in msg or "anchor" in msg,
               f"{type(e).__name__}: {str(e)[:160]}")
    assert not (out / "noanchor_tiles").exists() or not any((out / "noanchor_tiles").iterdir()), \
        "export wrote output before failing"


def _tileset_regions(tiles: Path) -> dict[str, list[float]]:
    regions = {}
    for ts in tiles.rglob("tileset.json"):
        raw = ts.read_bytes()
        if raw[:2] == b"\x1f\x8b":  # cesium3dtiles_gzip=True writes gzipped tilesets
            raw = gzip.decompress(raw)
        bv = json.loads(raw).get("root", {}).get("boundingVolume", {})
        if "region" in bv:
            regions[str(ts.relative_to(tiles))] = bv["region"]
    return regions


def check_cesium(out: Path) -> None:
    cases = {
        "tokyo": (TOKYO, dict(include_elevation=True, ground_source="terrarium",
                              vertical_datum="egm96"), "EPSG:6668", False),
        "helsinki": (HELSINKI, dict(include_elevation=True), "EPSG:3879", True),
    }
    for name, (files, extra, src_crs, lonlat) in cases.items():
        tiles = out / f"{name}_tiles"
        run_gml(out, f"{name}_cesium", files, export_formats=["usd", "cesium3dtiles"],
                cesium3dtiles_output=str(tiles), cesium3dtiles_b3dm=False, **extra)
        src = gml_points(files, lonlat_order=lonlat)
        if src_crs != "EPSG:6668":
            tx = pyproj.Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
            lon, lat = tx.transform(src[:, 0], src[:, 1])
        else:
            lon, lat = src[:, 0], src[:, 1]
        bbox = np.radians([lon.min(), lat.min(), lon.max(), lat.max()])
        regions = _tileset_regions(tiles)
        bregions = {k: v for k, v in regions.items() if "exterior" in k} or regions
        if not bregions:
            record(f"cesium.{name}.region", False, f"no tileset.json with a region under {tiles}")
            continue
        w = min(r[0] for r in bregions.values()); s = min(r[1] for r in bregions.values())
        e = max(r[2] for r in bregions.values()); n = max(r[3] for r in bregions.values())
        # slack: 30 m in radians at this latitude
        lat0 = math.degrees((s + n) / 2)
        dlat = 30.0 / 111_320.0; dlon = dlat / math.cos(math.radians(lat0))
        dl = np.radians([dlon, dlat, dlon, dlat])
        contains = (w <= bbox[0] + dl[0] and s <= bbox[1] + dl[1]
                    and e >= bbox[2] - dl[2] and n >= bbox[3] - dl[3])
        tight = (w >= bbox[0] - dl[0] and s >= bbox[1] - dl[1]
                 and e <= bbox[2] + dl[2] and n <= bbox[3] + dl[3])
        off_m = np.array([(w - bbox[0]) * math.cos(math.radians(lat0)), s - bbox[1],
                          (e - bbox[2]) * math.cos(math.radians(lat0)), n - bbox[3]]) * 6_371_000
        record(f"cesium.{name}.region_vs_gml_bbox", contains and tight,
               f"tile region - GML bbox edges (W,S,E,N) = {np.round(off_m, 1).tolist()} m "
               f"(|.| < 30 m expected; a consistent ~1-2 m sign pattern is a datum/Terrarium shift, "
               f"hundreds of metres is an axis or anchor bug)")
        _write_preview(tiles, name, math.degrees((w + e) / 2), lat0)
    print(textwrap.dedent(f"""
        Visual check:
          cd {out} && python -m http.server 8088
          open http://localhost:8088/tokyo_tiles/preview.html  (and helsinki_tiles/)
        Buildings render over OSM imagery (no token). Set window.CESIUM_ION_TOKEN in the
        page to get Cesium World Imagery + OSM Buildings for a 3D comparison. Toggle
        'Show OSM Buildings' and look for a systematic offset between our tiles and
        theirs: <1 m is noise, 1-2 m consistent shift is a datum/Terrarium problem."""))


def _write_preview(tiles: Path, name: str, lon: float, lat: float) -> None:
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>{name} tiles</title>
<script src="https://cesium.com/downloads/cesiumjs/releases/1.120/Build/Cesium/Cesium.js"></script>
<link href="https://cesium.com/downloads/cesiumjs/releases/1.120/Build/Cesium/Widgets/widgets.css" rel="stylesheet">
<style>html,body,#c{{width:100%;height:100%;margin:0}}#ui{{position:absolute;top:8px;left:8px;background:#fff8;padding:6px;font:13px sans-serif}}</style>
</head><body><div id="c"></div><div id="ui">
<label><input type=checkbox id=osmb> Show OSM Buildings (needs ion token)</label><br>
<label><input type=range id=alpha min=0 max=1 step=0.05 value=1> tile opacity</label></div>
<script>
if (window.CESIUM_ION_TOKEN) Cesium.Ion.defaultAccessToken = window.CESIUM_ION_TOKEN;
const opts = {{timeline:false, animation:false}};
if (window.CESIUM_ION_TOKEN) {{ opts.terrain = Cesium.Terrain.fromWorldTerrain(); }}
else {{ opts.baseLayer = new Cesium.ImageryLayer(
  new Cesium.OpenStreetMapImageryProvider({{url:"https://tile.openstreetmap.org/"}})); }}
const viewer = new Cesium.Viewer("c", opts);
(async () => {{
  const ts = await Cesium.Cesium3DTileset.fromUrl("./tileset.json");
  viewer.scene.primitives.add(ts);
  await viewer.zoomTo(ts);
  document.getElementById("alpha").oninput = e =>
    ts.style = new Cesium.Cesium3DTileStyle({{color:`color('white', ${{e.target.value}})`}});
  let osmb;
  document.getElementById("osmb").onchange = async e => {{
    if (e.target.checked && !osmb) {{ osmb = await Cesium.createOsmBuildingsAsync(); viewer.scene.primitives.add(osmb); }}
    if (osmb) osmb.show = e.target.checked;
  }};
}})();
viewer.camera.setView({{destination: Cesium.Cartesian3.fromDegrees({lon}, {lat}, 1500)}});
</script></body></html>"""
    (tiles / "preview.html").write_text(html)


CHECKS = {"datum": check_datum, "vertical": check_vertical, "grounding": check_grounding,
          "errors": check_errors, "cesium": check_cesium}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="work/output directory (reused between runs)")
    ap.add_argument("--only", nargs="*", choices=sorted(CHECKS), help="subset of checks")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO if a.v else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.only or CHECKS:
        print(f"\n=== {name} ===")
        try:
            CHECKS[name](a.out)
        except Exception as e:  # keep going; the summary shows what broke
            record(f"{name}.crashed", False, f"{type(e).__name__}: {e}")
            if a.v:
                logging.exception("check %s crashed", name)
    print("\n=== summary ===")
    for name, ok, _ in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(ok for _, ok, _ in RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
