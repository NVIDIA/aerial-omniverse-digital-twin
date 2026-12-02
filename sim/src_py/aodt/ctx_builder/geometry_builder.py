# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AODT context builder to build geometry context."""

from dataclasses import dataclass, field
import logging
import time
from typing import List, Dict, Optional, Tuple
from enum import Enum, auto
import numpy as np
from numpy.typing import NDArray
import trimesh
from pxr import UsdGeom, Usd
from aodt.fetcher.world_prim import WorldPrim, read_ground_bounds
from aodt.fetcher.scenario_prim import ScenarioPrim
from aodt.fetcher.scatterer_prim import ScattererPrim
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.stage.material_reader import (
    build_meshes_from_prims,
    build_vegetation_info,
    read_vegetation_meshes,
    VegMaterialParams,
    BldgTerrainMeshResult,
    BuildMeshVecResults,
    MeshArrays,
    INTERIOR_OBJECT_TYPE,
    ground_patch_prims,
    interior_default_material_id,
)
from aodt.stage.world_reader import get_all_building_prims
from aodt.fetcher.prim_composer import SimPrimContainer
from aodt.ctx_builder.material_builder import (
    build_material_map,
    build_vegetation_material_map,
)
from aodt.emsolver import (  # type: ignore[attr-defined]
    MaterialMap,
    VegetationMaterialITURMap,
    MeshVec,
    Mesh,
    GeometryInfo,
    EMMaterial,
    VegetationInfoVec,
)
from aodt.mobility import BoundingAreaInfo  # type: ignore[attr-defined]
from aodt.utils import Float3, I32Vec, numpy_to_float3_vec  # type: ignore[attr-defined]
from aodt.calibration.models import (
    SimConfigCalibration,
)

# Standard Y-up → Z-up rotation: Rx(90°)
#
#   Rx(90°) = [[1,  0,  0],
#              [0,  0, -1],
#              [0,  1,  0]]
#
# For row-vector vertices (N, 3): v_new = v_old @ Rx(90°)^T
# Pre-computed transpose for direct matrix multiply:
_GLTF_Y_UP_TO_Z_UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)


@dataclass
class GeometryContextContainer:
    """Container for the geometry context."""

    geometry_info: GeometryInfo
    spawn_zone: BoundingAreaInfo
    # Points and face indices of every building and terrain prim read for
    # geometry_info, by prim path, for readers that need the same prims again
    mesh_arrays: Dict[str, MeshArrays] = field(default_factory=dict)
    # u64 bit patterns carried in an int64 view, see build_geo_info_calibration.
    list_of_hashes: Optional[NDArray[np.int64]] = None


def _read_trimesh_from_gltf(gltf_path: str) -> Result[trimesh.Trimesh]:
    """Read mesh from gLTF file."""
    try:
        if not gltf_path:
            logging.error("ScattererPrim has empty gltf_path")
            return Failure(-1)

        logging.debug(f"Loading scatterer mesh from: {gltf_path}")
        scene = trimesh.load(gltf_path, force="scene")

        # 3. Extract mesh geometry
        # If scene contains multiple meshes, concatenate them
        if isinstance(scene, trimesh.Scene):
            if hasattr(scene, "to_mesh"):
                mesh_data = scene.to_mesh()
            else:
                mesh_data = scene.dump(concatenate=True)
        elif isinstance(scene, trimesh.Trimesh):
            mesh_data = scene
        else:
            logging.error(f"Failed to load gLTF as Trimesh: {type(scene)}")
            return Failure(-1)

        if not isinstance(mesh_data, trimesh.Trimesh):
            logging.error(f"Failed to load gLTF as Trimesh: {type(mesh_data)}")
            return Failure(-1)

        if (
            mesh_data.is_empty
            or len(mesh_data.vertices) == 0
            or len(mesh_data.faces) == 0
        ):
            logging.error("Loading gLTF for scatterer results in an empty mesh.")
            return Failure(-1)

        return Success(mesh_data)

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to load gLTF file: {e}")
        return Failure(-1)


# pylint: disable-next=too-many-return-statements
def _build_scatterer_meshes(  # noqa: C901
    world_prim: WorldPrim,
    scatterer_prim: ScattererPrim,
    material_dict: MaterialMap,
    enable_dynamic_scattering: bool,
) -> Result[MeshVec]:
    """Build scatterer meshes from ScattererPrim and gLTF file.

    Args:
        world_prim: WorldPrim containing USD stage metadata (up-axis, meters_per_unit)
        scatterer_prim: ScattererPrim containing gLTF path and RF properties
        material_dict: MaterialMap for validating material tags
        enable_dynamic_scattering: Whether dynamic scattering is enabled

    Returns:
        Result containing MeshVec with scatterer mesh on success, Failure on error
    """
    if not enable_dynamic_scattering:
        logging.info("Dynamic scattering is disabled, skipping scatterer meshes")
        return Success(MeshVec())

    try:
        # Check stage coordinate system (assume Z-up when no stage is available)
        stage = world_prim.stage
        stage_up_axis = UsdGeom.GetStageUpAxis(stage) if stage is not None else "Z"
        if stage_up_axis != "Z":
            logging.warning(
                f"USD stage up-axis is '{stage_up_axis}', but scatterers expect Z-up. "
                "This may cause incorrect orientation."
            )

        rf_props = scatterer_prim.rf_properties
        if not rf_props.aerial_rf_mesh:
            logging.info("Scatterer RF mesh is disabled, skipping scatterer meshes")
            return Success(MeshVec())

        # 2. Load gLTF file
        match _read_trimesh_from_gltf(scatterer_prim.geometry.asset):
            case Success(value=mesh_data):
                pass
            case Failure(code=c):
                logging.error(f"Failed to load gLTF file: {c}")
                return Failure(c)

        # 4. Get vertices and faces
        # trimesh vertices are in meters, faces are triangle indices
        vertices = mesh_data.vertices.astype(np.float64)  # (N, 3)
        faces = mesh_data.faces  # (M, 3) triangle indices

        # 5. Apply coordinate transform: gLTF Y-up → USD Z-up
        # gLTF 2.0 spec defines Y-up, right-handed coordinates.
        # trimesh.load() applies any node transforms (e.g., car.glb has
        # scale 0.01 + rotate -90°Y), so vertices are already in glTF
        # Y-up space in meters.
        #
        # Standard conversion is Rx(90°):
        #   X → X   (preserves horizontal orientation)
        #   Y → Z   (up axis remapped)
        #   Z → -Y  (sign flip preserves right-handedness)
        #
        # For row-vector vertices (N, 3): v_new = v_old @ Rx(90°)^T
        # Using the pre-computed _GLTF_Y_UP_TO_Z_UP constant.
        if stage_up_axis == "Z":
            vertices = vertices @ _GLTF_Y_UP_TO_Z_UP

        # 6. Scale vertices according to USD stage units
        # gLTF is in meters, USD may use different units
        meters_per_unit = world_prim.meters_per_unit
        if meters_per_unit != 1.0:
            # Convert from meters to USD units
            scale_factor = 1.0 / meters_per_unit
            vertices = vertices * scale_factor
            logging.debug(
                f"Scaled scatterer mesh by {scale_factor:.3f} "
                f"(meters_per_unit={meters_per_unit})"
            )

        # 7. Expand faces to per-vertex list (flatten triangles)
        # Convert from indexed faces to explicit vertex list per triangle
        num_triangles = len(faces)
        mesh_vertices = vertices[faces].reshape(-1, 3).astype(np.float32)

        # 8. Set material tags (support per-triangle or single tag)
        material_tags = scatterer_prim.materials.material_tag
        if not material_tags:
            logging.error("ScattererPrim has empty material_tag list")
            return Failure(-1)

        material_ids = np.zeros((num_triangles,), dtype=np.int32)
        if len(material_tags) == 1:
            material_ids.fill(material_tags[0])
        elif len(material_tags) == num_triangles:
            material_ids[:] = np.array(material_tags, dtype=np.int32)
        else:
            logging.error(
                "Material tags length mismatch for scatterer: "
                f"expected {num_triangles} or 1, got {len(material_tags)}"
            )
            return Failure(-1)

        # Validate material tags exist in material_dict
        material_id_map = {v[0]: v[1] for v in material_dict.values()}
        if not all(tag in material_id_map for tag in material_ids):
            logging.error(
                "Invalid material tags in scatterer. "
                f"Available: {list(material_id_map.keys())}"
            )
            return Failure(-1)

        # 9. Create Mesh object and set properties
        mesh = Mesh()
        mesh.mesh_vertices = numpy_to_float3_vec(mesh_vertices)
        mesh.triangle_material_ids = I32Vec(material_ids)

        # 10. Set RF properties from ScattererPrim
        mesh.is_diffusion = rf_props.aerial_rf_diffuse
        mesh.diffuse_dS_sqm = rf_props.aerial_rf_ds
        mesh.is_diffraction = False  # Disabled for vehicles
        mesh.is_transmission = False  # Disabled for vehicles

        # 11. Package into MeshVec
        scatterer_meshes = MeshVec()
        scatterer_meshes.append(mesh)

        unique_tags = np.unique(material_ids)
        logging.info(
            f"Loaded scatterer mesh: {num_triangles} triangles, "
            f"material_tags={unique_tags.tolist()}, "
            f"diffuse={mesh.is_diffusion}, dS={mesh.diffuse_dS_sqm:.2f}"
        )

        return Success(scatterer_meshes)

    except FileNotFoundError as e:
        logging.error(f"gLTF file not found: {e}")
        return Failure(-1)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to build scatterer meshes: {e}")
        return Failure(-1)


@dataclass
class BldgAndTerrainPrims:
    """Container for building and terrain prims."""

    bldg_prims: List[Usd.Prim]
    terrain_prims: List[Usd.Prim]


def _get_bldg_and_terrain_prims_per_window(
    world_prim: WorldPrim,
) -> Result[BldgAndTerrainPrims]:
    """Get building and terrain prims per window."""
    if world_prim.stage is None:
        logging.error("No USD stage available — USD map opened failed.")
        return Failure(-1)
    world_in_usd = world_prim.stage.GetPrimAtPath("/World")
    if not world_in_usd.IsValid():
        logging.error("World prim '/World' not found in USD map")
        return Failure(-1)

    bldg_prims = []
    terrain_prims = []
    # Building ground patches go after every ground plane: terrain meshes
    # keep the indices they had on a map without patches
    patch_prims = []
    for tile_prim in world_in_usd.GetChildren():
        if not tile_prim.IsValid():
            logging.error("USD map contains an invalid prim under '/World'")
            return Failure(-1)
        tile_path = tile_prim.GetPath().pathString
        tile_name = tile_path.split("/")[-1]
        if tile_name not in world_prim.bbox_window.tiles:
            continue
        bldg_root_prim = tile_prim.GetChild("buildings")
        ground_plane_prim = tile_prim.GetChild("ground_plane")
        if not bldg_root_prim.IsValid() or not ground_plane_prim.IsValid():
            logging.error("Building or ground plane prim not found in USD map")
            return Failure(-1)
        try:
            bldgs = get_all_building_prims(bldg_root_prim)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Failed to get all building prims: {e}")
            return Failure(-1)
        bldg_prims.extend(bldgs)
        terrain_prims.append(ground_plane_prim)
        patch_prims.extend(ground_patch_prims(tile_prim))

    return Success(
        BldgAndTerrainPrims(
            bldg_prims=bldg_prims, terrain_prims=terrain_prims + patch_prims
        )
    )


def _fallback_material_name(
    material_dict: MaterialMap | VegetationMaterialITURMap,
) -> str:
    """Name of the material with id 0, the first entry of the default file."""
    for name, value in material_dict.items():
        if value[0] == 0:
            return str(name)
    return "<no material with id 0>"


def _material_name_by_id(material_dict: MaterialMap, material_id: int) -> str:
    """Name of the material with the given id."""
    for name, value in material_dict.items():
        if value[0] == material_id:
            return str(name)
    return f"<no material with id {material_id}>"


def _mesh_kind(object_type: str, is_terrain: bool) -> str:
    """Mesh type of the fallback line: building, interior or terrain."""
    if is_terrain:
        return "terrain"
    if object_type == INTERIOR_OBJECT_TYPE:
        return "interior"
    return "building"


def _fallback_counts_by_mesh_type(
    building_results: BuildMeshVecResults, terrain_results: BuildMeshVecResults
) -> Dict[str, Tuple[int, int]]:
    """Hashed and fallback triangle counts for building, interior and terrain.

    Interiors are the building prims whose ObjectType is ``buildingInterior``
    or that sit under an interior scope.
    """
    counts = {"building": (0, 0), "interior": (0, 0), "terrain": (0, 0)}
    for results, is_terrain in ((building_results, False), (terrain_results, True)):
        for object_type, num_hashed in results.hashed_triangles.items():
            kind = _mesh_kind(object_type, is_terrain)
            prev_hashed, prev_fallback = counts[kind]
            counts[kind] = (
                prev_hashed + num_hashed,
                prev_fallback + results.fallback_triangles.get(object_type, 0),
            )
    return counts


def _unknown_tag_counts_by_mesh_type(
    building_results: BuildMeshVecResults, terrain_results: BuildMeshVecResults
) -> Dict[str, int]:
    """Unknown-MaterialTag triangle counts for building, interior and terrain."""
    counts = {"building": 0, "interior": 0, "terrain": 0}
    for results, is_terrain in ((building_results, False), (terrain_results, True)):
        for object_type, num in results.unknown_tag_triangles.items():
            counts[_mesh_kind(object_type, is_terrain)] += num
    return counts


def _interior_sentence(
    fallback_name: str, interior_fallback_name: str, num_interior: int
) -> str:
    """Clause naming the interior default when it differs from the first entry."""
    if num_interior == 0 or interior_fallback_name in ("", fallback_name):
        return ""
    return f"; interior triangles use '{interior_fallback_name}' instead"


def _log_unknown_tags(
    section: str,
    fallback_name: str,
    counts: Dict[str, int],
    interior_fallback_name: str = "",
) -> None:
    """Log in one WARNING how many tagged triangles had an unknown MaterialTag.

    Nothing when every MaterialTag is in the loaded set.

    Args:
        section: YAML section of the materials, e.g. ``sim.Materials``
        fallback_name: Name of the material with id 0
        counts: By mesh type, triangles whose tag is not in the loaded set
        interior_fallback_name: Name of the material interior triangles took
    """
    counts = {kind: n for kind, n in counts.items() if n > 0}
    num_unknown = sum(counts.values())
    if num_unknown == 0:
        return
    per_type = ", ".join(f"{kind} {n}" for kind, n in counts.items())
    interior = _interior_sentence(
        fallback_name, interior_fallback_name, counts.get("interior", 0)
    )
    logging.warning(
        f"Material fallback: {num_unknown} triangles carry a MaterialTag with no "
        f"entry in {section} and use '{fallback_name}', the first entry of "
        f"{section}.default ({per_type}){interior}."
    )


def _log_material_fallback(
    section: str,
    fallback_name: str,
    noun: str,
    counts: Dict[str, Tuple[int, int]],
    qualifier: str = "",
    interior_fallback_name: str = "",
) -> None:
    """Log in one line how many elements fell back to the material with id 0.

    WARNING when at least one element has no assignment entry, INFO otherwise;
    nothing when no element was read through a hash.

    Args:
        section: YAML section of the materials, e.g. ``sim.Materials``
        fallback_name: Name of the material with id 0
        noun: What is counted, singular, e.g. ``triangle``
        counts: By mesh type, (elements read through a hash, elements among
            them without an assignment entry). Types with no element are left
            out; a single type named "" gives no per-type breakdown.
        qualifier: Words after the plural noun, e.g. ``with a GlobalSurfaceHash``
        interior_fallback_name: Name of the material the "interior" type fell
            back to, when it is not ``fallback_name``
    """
    counts = {kind: c for kind, c in counts.items() if c[0] > 0}
    num_hashed = sum(c[0] for c in counts.values())
    num_fallback = sum(c[1] for c in counts.values())
    if num_hashed == 0:
        return
    what = f"{noun}s {qualifier}".rstrip()
    by_type = list(counts) != [""]
    if num_fallback == 0:
        per_type = ", ".join(f"{kind} {c[0]}" for kind, c in counts.items())
        logging.info(
            f"Material assignment: every {noun} assigned in {section} "
            f"({num_hashed} {what}{': ' + per_type if by_type else ''})."
        )
        return
    per_type = ", ".join(f"{kind} {c[1]} of {c[0]}" for kind, c in counts.items())
    interior = _interior_sentence(
        fallback_name, interior_fallback_name, counts.get("interior", (0, 0))[1]
    )
    logging.warning(
        f"Material fallback: {num_fallback} of {num_hashed} {what} have no entry "
        f"in the {section} assignment files and use '{fallback_name}', the first "
        f"entry of {section}.default{' (' + per_type + ')' if by_type else ''}"
        f"{interior}."
    )


def _build_bldg_terrain_meshes(
    world_prim: WorldPrim,
    material_dict: MaterialMap,
    material_assignment: Dict[int, int],
    require_si: bool,  # Whether to require spatial indices
) -> Result[BldgTerrainMeshResult]:
    """Build building and terrain meshes from WorldPrim and MaterialMap."""
    logging.debug("Reading building and terrain meshes from stage")
    start_buildings = time.time()

    match _get_bldg_and_terrain_prims_per_window(world_prim):
        case Success(value=bldg_and_terrain_prims):
            bldg_prims = bldg_and_terrain_prims.bldg_prims
            terrain_prims = bldg_and_terrain_prims.terrain_prims
        case Failure(code=c):
            logging.error(f"Failed to get building and terrain prims: {c}")
            return Failure(c)

    try:
        # Convert material_dict to id-based lookup
        material_id_map: Dict[int, EMMaterial] = {
            v[0]: v[1] for v in material_dict.values()
        }
        xform_cache = UsdGeom.XformCache()
        interior_id = interior_default_material_id(material_dict)

        logging.debug("Building meshes for buildings")
        start_meshes = time.time()
        building_results = build_meshes_from_prims(
            bldg_prims,
            material_id_map,
            xform_cache,
            material_assignment,
            require_si,
            interior_default_id=interior_id,
        )
        if not building_results.is_success or len(building_results.mesh_vec) == 0:
            logging.error("No building meshes correctly built.")
            return Failure(-1)
        logging.debug(
            f"Built meshes for buildings and terrain in {(time.time() - start_meshes):.3f}s"
        )

        logging.debug("Building meshes for terrain")
        start_meshes = time.time()
        terrain_results = build_meshes_from_prims(
            terrain_prims, material_id_map, xform_cache, material_assignment, require_si
        )
        if not terrain_results.is_success or len(terrain_results.mesh_vec) == 0:
            logging.error("No terrain meshes correctly built.")
            return Failure(-1)
        logging.debug(
            f"Built meshes for terrain in {(time.time() - start_meshes):.3f}s"
        )

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Error building meshes for buildings and terrain: {e}")
        return Failure(-1)

    logging.debug(
        f"Read building and terrain meshes in {(time.time() - start_buildings):.3f}s"
    )

    fallback_name = _fallback_material_name(material_dict)
    interior_name = _material_name_by_id(material_dict, interior_id)
    _log_material_fallback(
        "sim.Materials",
        fallback_name,
        "triangle",
        _fallback_counts_by_mesh_type(building_results, terrain_results),
        qualifier="with a GlobalSurfaceHash",
        interior_fallback_name=interior_name,
    )
    _log_unknown_tags(
        "sim.Materials",
        fallback_name,
        _unknown_tag_counts_by_mesh_type(building_results, terrain_results),
        interior_fallback_name=interior_name,
    )

    return Success(
        BldgTerrainMeshResult(
            bldg_meshes=building_results.mesh_vec,
            bldg_spatial_indices=building_results.spatial_indices,
            terrain_meshes=terrain_results.mesh_vec,
            terrain_spatial_indices=terrain_results.spatial_indices,
            mesh_arrays={**building_results.mesh_arrays, **terrain_results.mesh_arrays},
            is_success=True,
        )
    )


class AODTMode(Enum):
    """AODT mode."""

    SIM = auto()  # Simulation mode
    CAL = auto()  # Calibration mode


@dataclass
class BuildGeoInfoParams:  # pylint: disable=too-many-instance-attributes
    """Parameters for building GeometryInfo."""

    world_prim: WorldPrim
    scenario_prim: ScenarioPrim
    scatterer_prim: ScattererPrim
    material_dict: MaterialMap
    bldg_terrain_assignment: Dict[int, int]
    vegetation_material_dict: VegetationMaterialITURMap
    vegetation_assignment: Dict[int, int]
    mode: AODTMode


@dataclass
class BuildGeoInfoResults:
    """Results for building GeometryInfo."""

    geometry_info: GeometryInfo
    bldg_spatial_indices: Optional[List[NDArray[np.uint64]]] = None
    terrain_spatial_indices: Optional[List[NDArray[np.uint64]]] = None
    tree_spatial_indices: Optional[List[int]] = None
    mesh_arrays: Dict[str, MeshArrays] = field(default_factory=dict)


# pylint: disable-next=too-many-return-statements
def build_geometry_info_per_window(
    params: BuildGeoInfoParams,
) -> Result[BuildGeoInfoResults]:
    """Build GeometryInfo from BuildGeoInfoParams.

    This function:
    1. Reads building and terrain meshes from USD stage via params.world_prim.stage
    2. Builds scatterer meshes from gLTF file
    3. Builds vegetation meshes
    4. Assembles GeometryInfo

    Args:
        world_prim: WorldPrim containing the USD stage reference and meters_per_unit
        scenario_prim: ScenarioPrim containing simulation configuration
        scatterer_prim: ScattererPrim containing scatterer asset configuration
        material_dict: MaterialMap built from MaterialPrims via build_material_map()
        vegetation_material_dict: VegetationMaterialITURMap for vegetation materials
        bldg_terrain_assignment: Dict[int, int] mapping building and terrain materials
        vegetation_assignment: Dict[int, int] mapping vegetation materials

    Returns:
        Result containing BuildGeoInfoResults on success, Failure on error
    """
    try:
        stage = params.world_prim.stage
        if not stage:
            logging.error("No USD stage available in `build_geometry_info_per_window`.")
            return Failure(-1)

        require_si = params.mode == AODTMode.CAL

        # 1. Read building and terrain meshes
        match _build_bldg_terrain_meshes(
            params.world_prim,
            params.material_dict,
            params.bldg_terrain_assignment,
            require_si,
        ):
            case Success(value=bldg_terrain_mesh_result):
                building_mesh = bldg_terrain_mesh_result.bldg_meshes
                terrain_mesh = bldg_terrain_mesh_result.terrain_meshes
                building_spatial_indices = bldg_terrain_mesh_result.bldg_spatial_indices
                terrain_spatial_indices = (
                    bldg_terrain_mesh_result.terrain_spatial_indices
                )
            case Failure(code=c):
                logging.error(f"Failed to build building and terrain meshes: {c}")
                return Failure(c)

        # 2. Read scatterer meshes from gLTF
        match _build_scatterer_meshes(
            params.world_prim,
            params.scatterer_prim,
            params.material_dict,
            params.scenario_prim.sim_enable_dynamic_scattering,
        ):
            case Success(value=scatterer_mesh):
                pass
            case Failure(code=c):
                logging.error(f"Failed to build scatterer meshes: {c}")
                return Failure(c)

        # 3. Read vegetation meshes (requires USD stage). spatial indices from build_vegetation_info
        veg_results = read_vegetation_meshes(stage, params.vegetation_material_dict)
        if not veg_results.is_success:
            logging.error("Failed to read vegetation meshes")
            return Failure(-1)
        vegetation_mesh = veg_results.mesh_vec

        veg_info_res = build_vegetation_info(
            stage,
            VegMaterialParams(
                assignment=params.vegetation_assignment,
                default_material_id=0,
                require_si=require_si,
            ),
        )
        if not veg_info_res.is_success:
            logging.error("Failed to build vegetation info.")
            return Failure(-1)
        veg_info_vec = veg_info_res.vegetation_info_vec
        tree_spatial_indices = veg_info_res.spatial_indices
        _log_material_fallback(
            "sim.VegetationMaterials",
            _fallback_material_name(params.vegetation_material_dict),
            "vegetation instance",
            {"": (len(veg_info_vec), veg_info_res.num_fallback_instances)},
        )

        # 4. Get stage metadata
        meters_per_unit = params.world_prim.meters_per_unit
        logging.info(f"Stage up-axis: {UsdGeom.GetStageUpAxis(stage)}")
        logging.info(f"Meters per unit: {meters_per_unit:.5f}")

        # 5. Assemble GeometryInfo
        gi = GeometryInfo()
        gi.building_mesh = building_mesh
        gi.terrain_mesh = terrain_mesh
        gi.scatterer_mesh = scatterer_mesh
        gi.vegetation_mesh = vegetation_mesh
        gi.vegetation_info = veg_info_vec
        gi.material_dict = params.material_dict
        gi.vegetation_material_ITUR_dict = params.vegetation_material_dict
        gi.meters_per_unit = meters_per_unit

        building_triangle_count = sum(
            len(mesh.mesh_vertices) // 3 for mesh in building_mesh
        )
        terrain_triangle_count = sum(
            len(mesh.mesh_vertices) // 3 for mesh in terrain_mesh
        )
        logging.info(
            f"GeometryInfo built: {len(building_mesh)} buildings "
            f"({building_triangle_count} triangles), "
            f"{len(terrain_mesh)} terrain meshes ({terrain_triangle_count} triangles)"
        )

        if len(gi.scatterer_mesh) > 0:
            logging.debug(f"Scatterer mesh dS: {gi.scatterer_mesh[0].diffuse_dS_sqm}")
        if len(gi.vegetation_mesh) > 0:
            logging.debug(f"Vegetation mesh dS: {gi.vegetation_mesh[0].diffuse_dS_sqm}")
        logging.debug(f"First building dS: {gi.building_mesh[0].diffuse_dS_sqm}")

        return Success(
            BuildGeoInfoResults(
                geometry_info=gi,
                bldg_spatial_indices=building_spatial_indices if require_si else None,
                terrain_spatial_indices=terrain_spatial_indices if require_si else None,
                tree_spatial_indices=tree_spatial_indices if require_si else None,
                mesh_arrays=bldg_terrain_mesh_result.mesh_arrays,
            )
        )

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to build geometry info: {e}")
        return Failure(-1)


def _build_spawn_zone_from_stage(world: WorldPrim) -> Result[List[Float3]]:
    """Compute a rectangular spawn zone ring from ground_plane USD prims.

    The ring is the map footprint (``read_ground_bounds``, the box the
    cartesian configuration points are checked against) at its lowest z.
    """
    assert world.stage is not None
    bounds = world.ground_bounds
    if bounds is None:
        match read_ground_bounds(world.stage, world.bbox_window.tiles):
            case Success(value=read_bounds):
                bounds = read_bounds
            case Failure(code=c):
                if c == -2:
                    logging.error(
                        "No valid ground_plane prims found in any tile within the window"
                    )
                return Failure(-1)

    # Build rectangle in CCW order (bottom-left, bottom-right, top-right, top-left)
    z = bounds.min_z
    return Success(
        [
            Float3(bounds.min_x, bounds.min_y, z),
            Float3(bounds.max_x, bounds.min_y, z),
            Float3(bounds.max_x, bounds.max_y, z),
            Float3(bounds.min_x, bounds.max_y, z),
        ]
    )


def _build_spawn_zone(world: WorldPrim) -> Result[BoundingAreaInfo]:
    """Build the spawn zone for the scene.

    Uses user-provided spawn zone points if set, otherwise computes a rectangular
    bounding box from the ground_plane prims of all tiles in the window.
    """
    if world.spawn_zone:
        return Success(
            BoundingAreaInfo([Float3(v.x, v.y, v.z) for v in world.spawn_zone])
        )
    if world.stage is None:
        logging.error(
            "No spawn zone defined and no USD stage available to compute one. "
            "Set gis.spawn_zone.points_ccw in your sim config."
        )
        return Failure(-1)
    match _build_spawn_zone_from_stage(world):
        case Success(value=ring):
            return Success(BoundingAreaInfo(ring))
        case Failure(code=c):
            return Failure(c)


def _tri_hashes_cal(
    mesh_vec: MeshVec | List[Mesh],
    spatial_indices: List[NDArray[np.uint64]],
) -> Result[NDArray[np.uint64]]:
    """Collect stage hashes in mesh order, then triangle order."""
    if len(mesh_vec) != len(spatial_indices):
        logging.error(
            f"mesh_vec length ({len(mesh_vec)}) != "
            f"spatial_indices length ({len(spatial_indices)})"
        )
        return Failure(-1)

    count = sum(len(mesh.triangle_material_ids) for mesh in mesh_vec)
    hashes = np.empty(count, dtype=np.uint64)
    offset = 0
    for mesh_idx, mesh in enumerate(mesh_vec):
        indices = spatial_indices[mesh_idx]
        num_triangles = len(mesh.triangle_material_ids)

        if len(indices) != num_triangles:
            logging.error(
                f"Mesh {mesh_idx}: spatial_indices length "
                f"({len(indices)}) != triangle count ({num_triangles})"
            )
            return Failure(-1)

        end = offset + num_triangles
        hashes[offset:end] = np.asarray(indices).astype(np.uint64)
        offset = end

    return Success(hashes)


def _tree_hashes_cal(
    veg_info_vec: VegetationInfoVec,
    spatial_indices: List[int],
) -> Result[NDArray[np.uint64]]:
    """Collect stage hashes in vegetation instance order."""
    # if vegetation enabled, len(veg_info_vec) > 0
    if len(veg_info_vec) != len(spatial_indices):
        logging.error(
            f"veg_info_vec length ({len(veg_info_vec)}) != "
            f"spatial_indices length ({len(spatial_indices)})"
        )
        return Failure(-1)

    hashes = np.empty(len(veg_info_vec), dtype=np.uint64)
    for idx in range(len(veg_info_vec)):
        hashes[idx] = int(spatial_indices[idx]) & ((1 << 64) - 1)
    return Success(hashes)


def build_geo_info_calibration(
    geo_info_container: BuildGeoInfoResults,
) -> Result[NDArray[np.int64]]:
    """Collect the stage hashes calibration cannot derive from the meshes.

    One flat array: the building and terrain TRIANGLES first (buildings
    before terrain, mesh order then triangle order), then one entry per
    VEGETATION INSTANCE. The solver slices it by the mesh counts it already
    holds and derives every other column itself.
    """
    gi = geo_info_container.geometry_info
    if (
        not geo_info_container.bldg_spatial_indices
        or not geo_info_container.terrain_spatial_indices
    ):
        logging.error(
            "Spatial indices are required for calibration but detected None or empty."
        )
        return Failure(-1)

    if len(gi.building_mesh) != len(geo_info_container.bldg_spatial_indices) or len(
        gi.terrain_mesh
    ) != len(geo_info_container.terrain_spatial_indices):
        logging.error(
            "Building and terrain meshes must each match their spatial indices."
        )
        return Failure(-1)

    # Stage hashes are uint64. Building and terrain hashes are read as
    # np.uint64 arrays; vegetation hashes arrive as Python ints, so a negative
    # one was read through a signed type and can never match association.json
    # after calibration.
    veg_si = geo_info_container.tree_spatial_indices
    negative = sum(1 for h in (veg_si or []) if int(h) < 0)
    if negative:
        logging.error(
            f"{negative} vegetation stage hashes are negative; calibration "
            "needs the unsigned uint64 primvars:GlobalSurfaceHash values."
        )
        return Failure(-1)

    match _tri_hashes_cal(
        list(gi.building_mesh) + list(gi.terrain_mesh),
        geo_info_container.bldg_spatial_indices
        + geo_info_container.terrain_spatial_indices,
    ):
        case Success(value=tri_hashes):
            pass
        case Failure(code=_):
            logging.error("Failed to collect triangle hashes for calibration.")
            return Failure(-1)

    match _tree_hashes_cal(gi.vegetation_info, veg_si if veg_si else []):
        case Success(value=tree_hashes):
            pass
        case Failure(code=_):
            logging.error("Failed to collect vegetation hashes for calibration.")
            return Failure(-1)

    # u64 bit patterns VIEWED int64, never converted: the solver reads them
    # back as the same bits.
    return Success(np.concatenate([tri_hashes, tree_hashes]).view(np.int64))


def build_geometry_context(
    prim_container: SimPrimContainer,
    cal_cfg: Optional[SimConfigCalibration] = None,
) -> Result[GeometryContextContainer]:
    """Build GeometryContextContainer from prim container.

    This builds:
    1. MaterialMap from MaterialPrims
    2. VegetationMaterialITURMap from MaterialPrims (vegetation subset)
    3. GeometryInfo from WorldPrim + MaterialMaps

    Args:
        prim_container: SimPrimContainer with all prims

    Returns:
        Result containing GeometryContextContainer on success, Failure on error
    """
    # 1. Build MaterialMap from material prims
    match build_material_map(prim_container.material_container.materials):
        case Success(value=material_dict):
            pass
        case Failure(code=c):
            logging.error(f"Failed to build material map: {c}")
            return Failure(c)

    # 2. Build VegetationMaterialITURMap
    match build_vegetation_material_map(
        prim_container.vegetation_material_container.materials
    ):
        case Success(value=vegetation_material_dict):
            pass
        case Failure(code=c):
            logging.error(f"Failed to build vegetation material map: {c}")
            return Failure(c)

    # 3. Build GeometryInfo
    params = BuildGeoInfoParams(
        world_prim=prim_container.world_prim,
        scenario_prim=prim_container.scenario_prim,
        scatterer_prim=prim_container.scatterer_prim,
        material_dict=material_dict,
        bldg_terrain_assignment=prim_container.material_container.assignments,
        vegetation_material_dict=vegetation_material_dict,
        vegetation_assignment=prim_container.vegetation_material_container.assignments,
        mode=AODTMode.CAL if cal_cfg else AODTMode.SIM,
    )
    match build_geometry_info_per_window(params):
        case Success(value=geometry_info_container):
            pass
        case Failure(code=c):
            logging.error(f"Failed to build geometry info: {c}")
            return Failure(c)

    # 4. Build spawn zone
    match _build_spawn_zone(prim_container.world_prim):
        case Success(value=spawn_zone):
            pass
        case Failure(code=c):
            logging.error(f"Failed to build spawn zone: {c}")
            return Failure(c)

    geo_info_cal: NDArray[np.int64] | None = None
    if cal_cfg:
        match build_geo_info_calibration(geometry_info_container):
            case Success(value=cal_result):
                geo_info_cal = cal_result
            case Failure(code=c):
                logging.error(f"Failed to build geometry info calibration: {c}")
                return Failure(c)

    return Success(
        GeometryContextContainer(
            geometry_info=geometry_info_container.geometry_info,
            list_of_hashes=geo_info_cal,
            spawn_zone=spawn_zone,
            mesh_arrays=geometry_info_container.mesh_arrays,
        )
    )
