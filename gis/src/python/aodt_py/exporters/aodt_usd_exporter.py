# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export scene to AODT USD format."""

from __future__ import annotations

import datetime
import logging
import os
import pathlib
import re
import shutil
import tempfile
from typing import TYPE_CHECKING

import numpy as np
from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdUtils
from PIL import Image

from .. import aodt_usd
from ..crs import exported_vertical_datum
from ..surface_hash import BUILDING_GROUND_HASH, INTERIOR_FLOOR_HASH
from .. import texture_utils
from ..config import version as _AODT_VERSION
from ..usd_metadata_writer import UsdMetadataWriter
from ..utils import (
    add_attribute_if_not_present,
    add_default_materials_to_stage,
    assert_local_frame,
    get_world_checksum,
)

if TYPE_CHECKING:
    from ..scene_builder import SceneBuilder

logger = logging.getLogger(__name__)


def _sanitize_prim_name(name: str, fallback: str = "unnamed") -> str:
    """Normalize *name* into a valid USD prim name."""
    safe = re.sub(r"[^A-Za-z0-9_.]+", "_", str(name))
    safe = re.sub(r"_+", "_", safe).strip("_")
    if not safe or safe[0].isdigit():
        safe = f"n_{safe}" if safe else fallback
    return safe


class AodtUsdExporter:
    """Write a scene as a single AODT USD stage."""

    def export(self, scene: "SceneBuilder", path: str, **kwargs) -> None:
        """Write *scene* as AODT USD to *path*."""
        units = kwargs.get("units", "m")
        use_cm = units == "cm"
        scaler = 100.0 if use_cm else 1.0

        if os.path.isfile(path):
            os.remove(path)
        elif os.path.isdir(path):
            logger.warning("Output path is a directory, removing: %s", path)
            shutil.rmtree(path)

        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        if use_cm:
            UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.LinearUnits.centimeters)
        else:
            UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.LinearUnits.meters)
        stage.SetTimeCodesPerSecond(1.0)

        _write_world(stage)
        _write_buildings(stage, scene, scaler)
        _write_terrain(stage, scene, scaler)
        _write_ground_patches(stage, scene, scaler)
        _write_vegetation(stage, scene, scaler, path)
        _write_mobility(stage, scene, scaler)
        _write_scenario(stage, mobility_enabled=_scene_has_mobility(scene))
        _write_scopes(stage)
        _write_lighting(stage)
        _write_materials(stage)
        georef_prim_path = kwargs.get("georef_prim_path", "/World")
        _write_georeferencing(scene, stage, georef_prim_path=georef_prim_path)
        if georef_prim_path == "/World":
            _write_georeferencing(scene, stage, georef_prim_path="/World/ground_plane")
        _write_usd_metadata(
            scene, stage,
            pipeline_params=kwargs.get("pipeline_params"),
            input_hash=kwargs.get("input_hash"),
            input_hash_recipe=kwargs.get("input_hash_recipe"),
        )

        stage.GetRootLayer().Save()

        _write_textures(stage, scene, path, scaler, use_cm)
        if kwargs.get("write_metadata_file", True):
            _write_metadata_file(
                scene, path,
                input_hash=kwargs.get("input_hash"),
                input_hash_recipe=kwargs.get("input_hash_recipe"),
            )
        manifest = kwargs.get("input_manifest")
        if manifest is not None:
            try:
                from ..input_hash import write_manifest_sidecar
                out = write_manifest_sidecar(path, manifest)
                logger.info("Wrote input manifest: %s", out)
            except OSError as exc:
                logger.warning("Could not write input manifest sidecar: %s", exc)

        logger.debug("Exported AODT USD: %s", path)


def _get_scene_frame(scene: "SceneBuilder"):
    """Return the scene's coordinate frame, or None if unset."""
    return getattr(scene, "frame", None)


def _write_world(stage):
    """Define the ``/World`` xform with identity translate, rotate, and scale."""
    world = UsdGeom.Xform.Define(stage, "/World")
    world.AddTranslateOp().Set(value=(0, 0, 0))
    world.AddRotateXYZOp().Set(Gf.Vec3d(0, 0, 0))
    world.AddScaleOp().Set((1, 1, 1))


def _write_buildings(stage, scene: "SceneBuilder", scaler: float):
    """Write exterior building meshes under ``/World/buildings`` and their interiors."""
    if scene.buildings is None or len(scene.buildings) == 0:
        return

    bldg_scope = UsdGeom.Xform.Define(stage, "/World/buildings")
    _set_building_rf_attrs(bldg_scope.GetPrim(), "building")

    ext_scope = UsdGeom.Xform.Define(stage, "/World/buildings/exterior")
    _set_building_rf_attrs(ext_scope.GetPrim(), "building")

    int_scope = UsdGeom.Xform.Define(stage, "/World/buildings/interior")
    _set_building_rf_attrs(int_scope.GetPrim(), "buildingInterior")

    for b in scene.buildings:
        safe_name = _sanitize_prim_name(b.name, fallback="b_unnamed")
        prim_path = f"/World/buildings/exterior/{safe_name}"
        mesh = UsdGeom.Mesh.Define(stage, prim_path)
        mesh.GetPointsAttr().Set(scaler * b.vertices)
        mesh.GetFaceVertexCountsAttr().Set(
            np.full(b.indices.shape[0] // 3, 3, dtype=np.int32)
        )
        mesh.GetFaceVertexIndicesAttr().Set(b.indices)
        mesh.GetSubdivisionSchemeAttr().Set("none")

        aodt_usd.set_aodt_properties(
            mesh,
            rf_mesh=True,
            diffuse=True,
            diffraction=True,
            transmission=False,
            object_type="building",
        )
        add_attribute_if_not_present(
            mesh.GetPrim(), "AerialRFdS", Sdf.ValueTypeNames.Float, 1,
            "The average area of the diffuse surface element (in square meters)",
            "Diffuse surface element area",
        )
        aodt_usd.add_aodt_material_arrays(mesh, b.surface_tags, b.global_surface_hash)

        if b.polygon_index is not None:
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "polygonId", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform
            ).Set(b.polygon_index)

    _write_interiors(stage, scene, scaler)


def _write_interiors(stage, scene: "SceneBuilder", scaler: float):
    """Write interior meshes under ``/World/buildings/interior``."""
    if not scene.interiors:
        return

    for interior in scene.interiors.values():
        if interior.is_empty:
            continue
        safe_name = _sanitize_prim_name(interior.name, fallback="interior_unnamed")
        prim_path = f"/World/buildings/interior/{safe_name}"
        mesh = UsdGeom.Mesh.Define(stage, prim_path)
        mesh.GetPointsAttr().Set(scaler * interior.vertices)
        mesh.GetFaceVertexCountsAttr().Set(
            np.full(interior.triangle_count, 3, dtype=np.int32)
        )
        mesh.GetFaceVertexIndicesAttr().Set(interior.indices)
        mesh.GetSubdivisionSchemeAttr().Set("none")

        aodt_usd.set_aodt_properties(
            mesh,
            rf_mesh=False,
            diffuse=False,
            diffraction=False,
            transmission=True,
            object_type="buildingInterior",
        )
        # Every slab carries the reserved interior floor key: one value per
        # prim, so one assignment entry covers all slabs and a calibration
        # can leave them out by their tile id (see surface_hash.py).
        aodt_usd.add_aodt_material_arrays(
            mesh, np.full(interior.triangle_count, 32, dtype=np.int32),
            constant_hash=INTERIOR_FLOOR_HASH,
        )

    logger.debug("Wrote %d interior meshes", len(scene.interiors))


def _write_textures(main_stage, scene: "SceneBuilder", path: str, scaler: float, use_cm: bool):
    """Build a textured USDZ sidecar and reference it from the main stage."""
    if scene.buildings is None:
        return

    textures: list[tuple] = []
    missing_total = 0
    for b in scene.buildings:
        if b.textures is None:
            continue
        missing_b = 0
        for tex_path in b.textures:
            try:
                with Image.open(tex_path) as im:
                    textures.append((im.size, tex_path))
            except FileNotFoundError:
                missing_b += 1
            except Exception as e:
                logger.warning("Cannot open texture '%s': %s", tex_path, e)
        if missing_b:
            logger.debug("Skipping %d missing texture(s) for building %s", missing_b, b.name)
            missing_total += missing_b
    if missing_total:
        logger.info(
            "Skipped %d missing texture(s) across %d buildings (likely missing CityGML appearance/ folder)",
            missing_total, len(scene.buildings),
        )

    if not textures:
        return

    logger.info("Packaging %d textures...", len(textures))

    output_dir = pathlib.Path(path).parent
    output_name = pathlib.Path(path).stem
    assets_folder_name = output_name + "_assets"
    final_assets_dir = output_dir / assets_folder_name
    final_assets_dir.mkdir(exist_ok=True, parents=True)

    tmp_dir = pathlib.Path(tempfile.mkdtemp())
    local_tex_usd = tmp_dir / (output_name + ".textures.usd")
    local_tex_usdz = tmp_dir / (output_name + ".textures.usdz")
    usdz_rel_path = f"{assets_folder_name}/{output_name}.textures.usdz"

    texstage = Usd.Stage.CreateNew(str(local_tex_usd))
    UsdGeom.SetStageUpAxis(texstage, UsdGeom.Tokens.z)
    if use_cm:
        UsdGeom.SetStageMetersPerUnit(texstage, UsdGeom.LinearUnits.centimeters)
    else:
        UsdGeom.SetStageMetersPerUnit(texstage, UsdGeom.LinearUnits.meters)

    tex_root = UsdGeom.Xform.Define(texstage, "/textured")
    texstage.SetDefaultPrim(tex_root.GetPrim())

    textable = texture_utils.build_materials(texstage, textures, tmp_dir)

    for b in scene.buildings:
        if b.textures is None and b.polygon_uv is None:
            continue

        # Use pre-z-slice snapshot if available (build_interiors mutates geometry)
        verts = b._tex_vertices if b._tex_vertices is not None else b.vertices
        idxs = b._tex_indices if b._tex_indices is not None else b.indices
        uv_src = b._tex_uv if b._tex_uv is not None else b.polygon_uv
        tex_idx_src = b._tex_texture_index if b._tex_texture_index is not None else b.texture_index

        safe_name = _sanitize_prim_name(b.name, fallback="b_unnamed")
        prim_path = f"/textured/{safe_name}"
        mesh = UsdGeom.Mesh.Define(texstage, prim_path)
        mesh.GetPointsAttr().Set(scaler * verts)
        mesh.GetFaceVertexCountsAttr().Set(
            np.full(idxs.shape[0] // 3, 3, dtype=np.int32)
        )
        mesh.GetFaceVertexIndicesAttr().Set(idxs)
        mesh.GetSubdivisionSchemeAttr().Set("none")

        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())

        uv = uv_src.copy() if uv_src is not None else None

        if b.textures and uv is not None:
            if tex_idx_src is not None:
                texture_indices = tex_idx_src[idxs]
            else:
                texture_indices = np.full(idxs.shape, -1)

            texture_faces = texture_indices[::3]

            for i, tex_path in enumerate(b.textures):
                if tex_path not in textable:
                    continue
                atlas = textable[tex_path]
                vertex_subset = idxs[np.nonzero(texture_indices == i)]
                uv[vertex_subset, 0] = uv[vertex_subset, 0] * atlas[3] + atlas[1]
                uv[vertex_subset, 1] = uv[vertex_subset, 1] * atlas[4] + atlas[2]

                subset_faces = np.array(np.nonzero(texture_faces == i))
                subgeom = UsdGeom.Subset.Define(texstage, f"{prim_path}/part_{i}")
                subgeom.GetIndicesAttr().Set(subset_faces)
                subgeom.GetElementTypeAttr().Set("face")
                subgeom.CreateFamilyNameAttr().Set(UsdShade.Tokens.materialBind)
                UsdShade.MaterialBindingAPI.Apply(subgeom.GetPrim())
                UsdShade.MaterialBindingAPI(subgeom).Bind(atlas[0])

        if uv is not None:
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            ).Set(uv)

    texstage.GetRootLayer().Save()

    ap = Sdf.AssetPath(str(local_tex_usd))
    UsdUtils.CreateNewUsdzPackage(ap, str(local_tex_usdz))

    final_usdz = final_assets_dir / (output_name + ".textures.usdz")
    try:
        shutil.copyfile(str(local_tex_usdz), str(final_usdz))
    except Exception as e:
        logger.warning("Could not copy USDZ to %s: %s", final_usdz, e)

    ref_prim = main_stage.OverridePrim("/visual")
    ref_prim.GetReferences().AddReference(f"./{usdz_rel_path}")
    main_stage.GetRootLayer().Save()

    shutil.rmtree(tmp_dir, ignore_errors=True)
    logger.info("Packaged textures into %s", final_usdz)


def _write_terrain(stage, scene: "SceneBuilder", scaler: float):
    """Write the terrain mesh as ``/World/ground_plane``, or an empty xform if none."""
    if scene.terrain is None or scene.terrain.is_empty:
        UsdGeom.Xform.Define(stage, "/World/ground_plane")
        return

    terrain_mesh = UsdGeom.Mesh.Define(stage, "/World/ground_plane")
    terrain_mesh.GetPointsAttr().Set(scaler * scene.terrain.vertices)
    terrain_mesh.GetFaceVertexCountsAttr().Set(
        np.full(scene.terrain.triangle_count, 3, dtype=np.int32)
    )
    terrain_mesh.GetFaceVertexIndicesAttr().Set(scene.terrain.indices)
    terrain_mesh.GetSubdivisionSchemeAttr().Set("none")

    aodt_usd.set_aodt_properties(
        terrain_mesh,
        rf_mesh=True,
        diffuse=False,
        diffraction=False,
        transmission=False,
        object_type="terrain",
    )
    # Per-face location keys like the buildings (zeros when the scene has no
    # frame, e.g. a synthetic ground plane), so ground surfaces can be
    # assigned and calibrated apart from the interiors.
    aodt_usd.add_aodt_material_arrays(terrain_mesh, None)


def _write_ground_patches(stage, scene: "SceneBuilder", scaler: float):
    """Write each building's ground patch as ``/World/ground_patches/<name>``.

    A patch is a copy of the terrain inside the building's footprint,
    lifted 2 mm (``generators/ground_patches.py``); the terrain mesh and
    the building keep their own geometry. The patch is written as terrain:
    RF mesh on, diffuse, diffraction and transmission off, ObjectType
    ``terrain``, the terrain's zero tags, and one constant key,
    ``BUILDING_GROUND_HASH``. It lies outside ``/World/buildings``, so the
    rules that act on the interiors do not touch it. Its prim name is the
    building's exterior prim name.
    """
    patches = getattr(scene, "ground_patches", None)
    if not patches:
        return

    UsdGeom.Xform.Define(stage, "/World/ground_patches")
    written = 0
    for patch in patches.values():
        if patch.is_empty:
            continue
        safe_name = _sanitize_prim_name(patch.name, fallback="b_unnamed")
        mesh = UsdGeom.Mesh.Define(stage, f"/World/ground_patches/{safe_name}")
        mesh.GetPointsAttr().Set(scaler * patch.vertices)
        mesh.GetFaceVertexCountsAttr().Set(
            np.full(patch.triangle_count, 3, dtype=np.int32)
        )
        mesh.GetFaceVertexIndicesAttr().Set(patch.indices)
        mesh.GetSubdivisionSchemeAttr().Set("none")

        aodt_usd.set_aodt_properties(
            mesh,
            rf_mesh=True,
            diffuse=False,
            diffraction=False,
            transmission=False,
            object_type="terrain",
        )
        aodt_usd.add_aodt_material_arrays(
            mesh, np.zeros(patch.triangle_count, dtype=np.int32),
            constant_hash=BUILDING_GROUND_HASH,
        )
        written += 1

    logger.debug("Wrote %d ground patches", written)


def _write_vegetation(stage, scene: "SceneBuilder", scaler: float, usd_path: str):
    """Write vegetation as a PointInstancer referencing a copied prototype USD."""
    if scene.vegetation is None or scene.vegetation.is_empty:
        return
    if scene.vegetation.positions_local is None:
        logger.warning("Vegetation has no local positions — call normalize() first")
        return

    veg = scene.vegetation
    proto = veg.prototype
    n = veg.count

    usd_scope = veg.usd_path  # e.g. "/World/vegetation"
    veg_scope = UsdGeom.Scope.Define(stage, usd_scope)
    veg_scope.GetPrim().CreateAttribute(
        "ObjectType", Sdf.ValueTypeNames.String,
    ).Set(veg.object_type)

    proto_src = proto.path if proto else str(
        pathlib.Path(__file__).parent.parent / "assets" / "street_tree.usda"
    )
    proto_name = proto.name if proto else "street_tree"

    output_dir = pathlib.Path(usd_path).parent
    proto_filename = pathlib.Path(proto_src).name
    proto_dest = output_dir / proto_filename
    if not proto_dest.exists():
        shutil.copy2(proto_src, proto_dest)

    instancer_path = f"{usd_scope}/{proto_name.title().replace('_', '')}Instancer"
    instancer = UsdGeom.PointInstancer.Define(stage, instancer_path)

    protos_path = f"{instancer_path}/Prototypes"
    stage.DefinePrim(protos_path, "Scope")

    _proto_stage = Usd.Stage.Open(str(proto_dest))
    default_prim = _proto_stage.GetDefaultPrim() if _proto_stage else None
    ref_prim_name = default_prim.GetName() if default_prim else proto_name.title().replace("_", "")
    del _proto_stage
    proto_prim_path = f"{protos_path}/{ref_prim_name}"
    proto_prim = stage.DefinePrim(proto_prim_path, "Xform")
    proto_prim.GetReferences().AddReference(f"./{proto_filename}", f"/{ref_prim_name}")

    instancer.CreatePrototypesRel().SetTargets([proto_prim_path])

    proto_indices = np.zeros(n, dtype=np.int32)
    instancer.CreateProtoIndicesAttr().Set(proto_indices)

    ground_offset = (proto.ground_offset_m * scaler) if proto else 0.0

    positions = veg.positions_local.copy() * scaler
    if ground_offset > 0:
        scales_z = veg.scales[:, 2] if veg.scales is not None else np.ones(n)
        positions[:, 2] += ground_offset * scales_z
    assert_local_frame(
        positions,
        what=f"instancer positions {instancer_path}",
        meters_per_unit=1.0 / scaler,
    )
    gf_positions = [Gf.Vec3f(*p) for p in positions]
    instancer.CreatePositionsAttr().Set(gf_positions)

    if veg.orientations is not None:
        quats = []
        for deg in veg.orientations:
            rad = float(np.radians(deg))
            half = rad / 2.0
            quats.append(Gf.Quath(
                float(np.cos(half)), 0.0, 0.0, float(np.sin(half)),
            ))
        instancer.CreateOrientationsAttr().Set(quats)

    if veg.scales is not None:
        gf_scales = [Gf.Vec3f(*s) for s in veg.scales]
        instancer.CreateScalesAttr().Set(gf_scales)

    if veg.global_surface_hash is not None:
        primvars = UsdGeom.PrimvarsAPI(instancer)
        hash_pv = primvars.CreatePrimvar(
            "GlobalSurfaceHash",
            Sdf.ValueTypeNames.UInt64Array,
        )
        hash_pv.Set(veg.global_surface_hash)

    logger.info("Exported %d instances as PointInstancer at %s", n, instancer_path)


def _write_mobility(stage, scene: "SceneBuilder", scaler: float):
    """Write the mobility-domain mesh at ``/World/mobility_domain``."""
    if scene.mobility is None:
        return

    mob = scene.mobility
    if mob.vertices.size == 0:
        return

    mesh = UsdGeom.Mesh.Define(stage, "/World/mobility_domain")
    mv = mob.vertices
    mesh.GetPointsAttr().Set(scaler * mv)
    mesh.GetFaceVertexCountsAttr().Set(
        np.full(mob.indices.shape[0] // 3, 3, dtype=np.int32)
    )
    mesh.GetFaceVertexIndicesAttr().Set(mob.indices)
    mesh.GetSubdivisionSchemeAttr().Set("none")

    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "MobilityType", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform
    ).Set(mob.mobility_type)


def _scene_has_mobility(scene: "SceneBuilder") -> bool:
    """True if the scene has a non-empty mobility mesh."""
    mob = getattr(scene, "mobility", None)
    return mob is not None and getattr(mob, "vertices", None) is not None \
        and mob.vertices.size > 0


def _write_scenario(stage, *, mobility_enabled: bool = True):
    """Write scenario info and set it as the stage default prim."""
    scenario = aodt_usd.write_scenario_info(stage, mobility_enabled=mobility_enabled)
    stage.SetDefaultPrim(scenario.GetPrim())


def _write_scopes(stage):
    """Define Materials, UEs, RUs, Panels, and DUs scopes."""
    stage.DefinePrim("/Materials", "Scope")
    standard = stage.DefinePrim("/Materials/standard")
    try:
        standard.GetReferences().ClearReferences()
    except Exception as e:
        logger.debug("Failed to clear references on /Materials/standard: %s", e, exc_info=True)

    stage.DefinePrim("/UEs", "Scope")
    stage.DefinePrim("/RUs", "Scope")
    stage.DefinePrim("/Panels", "Scope")
    stage.DefinePrim("/DUs", "Scope")


def _write_lighting(stage):
    """Define a ``/dome_light`` DomeLight with intensity 1000."""
    light_prim = stage.DefinePrim("/dome_light", "DomeLight")
    light = UsdLux.DomeLight(light_prim)
    light.GetIntensityAttr().Set(1000)


def _write_materials(stage):
    """Add default AODT materials to the stage."""
    add_default_materials_to_stage(stage)


def _write_georeferencing(
    scene: "SceneBuilder",
    stage,
    georef_prim_path: str = "/World",
):
    """Stamp CRS, center lat/lon/z, and vertical datum onto *georef_prim_path*."""
    frame = _get_scene_frame(scene)
    if frame is None:
        return

    prim = stage.GetPrimAtPath(georef_prim_path)
    if not prim or not prim.IsValid():
        prim = stage.DefinePrim(georef_prim_path, "Xform")
    if frame.scene_crs is not None:
        add_attribute_if_not_present(
            prim,
            "asim:crs",
            Sdf.ValueTypeNames.String,
            str(frame.scene_crs),
            "",
        )
    if frame.anchor_lat is not None and frame.anchor_lon is not None:
        add_attribute_if_not_present(
            prim,
            "asim:center_lat",
            Sdf.ValueTypeNames.Double,
            float(frame.anchor_lat),
            "",
        )
        add_attribute_if_not_present(
            prim,
            "asim:center_lon",
            Sdf.ValueTypeNames.Double,
            float(frame.anchor_lon),
            "",
        )
    add_attribute_if_not_present(
        prim,
        "asim:center_z",
        Sdf.ValueTypeNames.Double,
        0.0,
        "",
    )
    add_attribute_if_not_present(
        prim,
        "asim:vertical_datum",
        Sdf.ValueTypeNames.String,
        exported_vertical_datum(frame.vertical_datum),
        "",
    )


def _write_metadata_file(
    scene: "SceneBuilder",
    usd_path: str,
    *,
    input_hash: str | None = None,
    input_hash_recipe: str | None = None,
) -> None:
    """Write a sidecar JSON metadata file next to the USD."""
    import json
    from pathlib import Path

    frame = _get_scene_frame(scene)
    if frame is None:
        return

    meta: dict = {}
    if frame.scene_crs is not None:
        meta["crs"] = str(frame.scene_crs)
    if frame.anchor_lat is not None:
        meta["center_lat"] = float(frame.anchor_lat)
    if frame.anchor_lon is not None:
        meta["center_lon"] = float(frame.anchor_lon)
    meta["center_z"] = 0.0
    meta["vertical_datum"] = exported_vertical_datum(frame.vertical_datum)
    if frame.anchor_x is not None and frame.anchor_y is not None:
        meta["anchor_x"] = float(frame.anchor_x)
        meta["anchor_y"] = float(frame.anchor_y)
    meta["date_created"] = datetime.datetime.now().isoformat()
    if input_hash is not None:
        meta["input_hash"] = input_hash
    if input_hash_recipe is not None:
        meta["input_hash_recipe"] = input_hash_recipe
    try:
        from ..code_version import collect_code_versions
        meta["code_version"] = collect_code_versions()
    except Exception as exc:
        logger.warning("Could not collect code versions for metadata file: %s", exc)

    out = Path(usd_path).parent / f"{Path(usd_path).stem}_metadata.json"
    try:
        out.write_text(json.dumps(meta, indent=2))
        logger.info("Wrote metadata file: %s", out)
    except OSError as exc:
        logger.warning("Could not write metadata file %s: %s", out, exc)


def _write_usd_metadata(
    scene: "SceneBuilder",
    stage,
    pipeline_params: str | None = None,
    *,
    input_hash: str | None = None,
    input_hash_recipe: str | None = None,
):
    """Write GIS metadata to the root layer's customLayerData."""
    import json as _json

    frame = _get_scene_frame(scene)
    map_crs = "Unknown"
    if frame is not None and frame.scene_crs is not None:
        map_crs = str(frame.scene_crs)

    metadata: dict = {
        "gis:dateOfCreation": datetime.datetime.now().isoformat(),
        "gis:mapCRS": map_crs,
        "gis:version": _AODT_VERSION,
        "gis:worldChecksum": get_world_checksum(stage),
    }
    if pipeline_params is not None:
        metadata["gis:pipelineParams"] = pipeline_params
    if input_hash is not None:
        metadata["gis:inputHash"] = input_hash
    if input_hash_recipe is not None:
        metadata["gis:inputHashRecipe"] = input_hash_recipe
    try:
        from ..code_version import collect_code_versions
        metadata["gis:codeVersion"] = _json.dumps(
            collect_code_versions(), sort_keys=True, separators=(",", ":")
        )
    except Exception as exc:
        logger.warning("Could not collect code versions for USD metadata: %s", exc)

    try:
        writer = UsdMetadataWriter()
        writer.write_to_stage_root_layer(stage, metadata)
    except Exception as exc:
        logger.warning("Could not write USD metadata: %s", exc)


def _set_building_rf_attrs(prim, object_type: str):
    """Set ObjectType and AerialRF attributes on a building-scope prim."""
    add_attribute_if_not_present(
        prim, "ObjectType", Sdf.ValueTypeNames.String, object_type, ""
    )
    add_attribute_if_not_present(
        prim, "AerialRFDiffraction", Sdf.ValueTypeNames.Bool, True, ""
    )
    add_attribute_if_not_present(
        prim, "AerialRFDiffuse", Sdf.ValueTypeNames.Bool, True, ""
    )
    add_attribute_if_not_present(
        prim, "AerialRFMesh", Sdf.ValueTypeNames.Bool, True, ""
    )
    add_attribute_if_not_present(
        prim, "AerialRFTransmission", Sdf.ValueTypeNames.Bool, False, ""
    )
