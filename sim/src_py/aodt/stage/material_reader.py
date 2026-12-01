# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=too-many-lines

"""Material stage read functionality."""

from dataclasses import dataclass, field
from typing import Tuple, List, Optional, Dict, Sequence, Union
import time
import logging
import numpy as np
from numpy.typing import NDArray
from pxr import Usd, Sdf, UsdGeom, Vt, Gf
from aodt.stage.prim_reader import (
    read_optional_attribute,
    read_prim_with_default,
    recursively_collect_prim_by_rule,
)
from aodt.stage.scenario_reader import read_enable_dynamic_scattering
from aodt.stage.world_reader import get_all_building_prims
from aodt.database import Material  # type: ignore[attr-defined]
from aodt.utils import I32Vec, numpy_to_float3_vec  # type: ignore[attr-defined]
from aodt.emsolver import (  # type: ignore[attr-defined]
    EMMaterial,
    MaterialMap,
    EMVegetationMaterial_ITUR,
    VegetationMaterialITURMap,
    MeshVec,
    Mesh,
    STREET_TREE,
    VegetationInfo,
    VegetationInfoVec,
    GeometryInfo,
    Matrix4x4,
)


def read_materials(stage: Usd.Stage) -> List[Material]:
    """
    Read materials from USD stage.

    Args:
        stage: USD stage to read from

    Returns:
        List of Material objects
    """
    materials: List[Material] = []

    # Get the materials prim
    materials_prim = stage.GetPrimAtPath(Sdf.Path("/Materials/standard"))
    if not materials_prim:
        logging.error("Did not find /Material/standard prim in stage.")
        return materials

    # Iterate through all child prims
    for material_prim in materials_prim.GetAllChildren():
        material = Material(
            label=material_prim.GetName(),
            itu_r_p2040_a=read_prim_with_default(material_prim, "a", float),
            itu_r_p2040_b=read_prim_with_default(material_prim, "b", float),
            itu_r_p2040_c=read_prim_with_default(material_prim, "c", float),
            itu_r_p2040_d=read_prim_with_default(material_prim, "d", float),
            scattering_xpd=read_prim_with_default(material_prim, "k_xpol", float),
            rms_roughness=read_prim_with_default(material_prim, "roughness_rms", float),
            scattering_coeff=read_prim_with_default(
                material_prim, "scattering_coeff", float
            ),
            exponent_alpha_r=read_prim_with_default(
                material_prim, "exponent_alpha_r", int
            ),
            exponent_alpha_i=read_prim_with_default(
                material_prim, "exponent_alpha_i", int
            ),
            lambda_r=read_prim_with_default(material_prim, "lambda_r", float),
            thickness_m=read_prim_with_default(material_prim, "thickness", float),
        )
        materials.append(material)

    return materials


# pylint: disable-next=too-many-return-statements, too-many-branches
def build_material_dictionary(  # noqa: C901
    stage: Usd.Stage,
) -> Tuple[MaterialMap, int]:
    """
    Build EM material parameters dictionary from materials.usda.

    Args:
        stage: USD stage containing the materials

    Returns:
        Tuple[MaterialMap, int]: A tuple containing a mapping of material names to
        (id, material properties) pairs and an error code (0 if success, < 0 if not).
    """
    material_dict = MaterialMap()
    warned_legacy_materials = False

    materials_prim = stage.GetPrimAtPath(Sdf.Path("/Materials/standard"))
    material_id = len(material_dict)

    for material in materials_prim.GetChildren():
        a = read_optional_attribute(material, "a", "ITU-R P.2040 a", float)
        if a is None:
            return material_dict, -1

        b = read_optional_attribute(material, "b", "ITU-R P.2040 b", float)
        if b is None:
            return material_dict, -2

        c = read_optional_attribute(material, "c", "ITU-R P.2040 c", float)
        if c is None:
            return material_dict, -3

        d = read_optional_attribute(material, "d", "ITU-R P.2040 d", float)
        if d is None:
            return material_dict, -4

        roughness_rms = read_optional_attribute(
            material, "roughness_rms", "RMS Roughness", float
        )
        if roughness_rms is None:
            return material_dict, -5

        k_xpol = read_optional_attribute(
            material, "k_xpol", "Scattering Cross-/Col-pol Power Ratio", float
        )
        if k_xpol is None:
            return material_dict, -6

        scattering_coeff = read_optional_attribute(
            material, "scattering_coeff", "Scattering Coefficient", float
        )
        if scattering_coeff is None:
            return material_dict, -7

        exponent_alpha_r = read_optional_attribute(
            material, "exponent_alpha_r", "Forward Scattering Lobe Exponent", int
        )
        if exponent_alpha_r is None:
            return material_dict, -8

        exponent_alpha_i = read_optional_attribute(
            material, "exponent_alpha_i", "Backward Scattering Lobe Exponent", int
        )
        if exponent_alpha_i is None:
            return material_dict, -9

        lambda_r = read_optional_attribute(
            material, "lambda_r", "Forward Scattering Lobe/Total Power Ratio", float
        )
        if lambda_r is None:
            return material_dict, -10

        thickness_m = read_optional_attribute(
            material, "thickness", "Thickness of the material", float
        )
        if thickness_m is None:
            return material_dict, -11
        # Legacy materials.usda does not have an id attribute (it is optional), so
        # in this case we use incrementing material_id every time we insert a
        # material into materials dict
        tag = read_optional_attribute(
            material, "id", "Material ID", int, required=False
        )

        if tag is None and not warned_legacy_materials:
            logging.info(
                "Did not find attribute id in materials.usda so continuing with "
                "legacy materials per building, rather than per triangle."
            )
            warned_legacy_materials = True

        id_val = material_id if warned_legacy_materials else tag
        material_name = material.GetName()
        logging.debug(f"material_tag={id_val}\tmaterial_name={material_name}")

        em_material = EMMaterial(
            a=a,
            b=b,
            c=c,
            d=d,
            roughness_rms=float(roughness_rms),
            k_xpol=float(k_xpol),
            scattering_coeff=float(scattering_coeff),
            exponent_alpha_R=int(exponent_alpha_r),
            exponent_alpha_I=int(exponent_alpha_i),
            lambda_R=float(lambda_r),
            thickness_m=float(thickness_m),
        )

        # The material ids must be unique so only insert if not already there
        if material_name not in material_dict:
            material_dict[material_name] = (id_val, em_material)
            material_id += 1

    logging.debug(f"Found {material_id} unique materials in {materials_prim.GetPath()}")
    return material_dict, 0


# pylint: disable-next=too-many-return-statements, too-many-branches
def build_vegetation_material_dictionary(  # noqa: C901
    stage: Usd.Stage,
) -> Tuple[VegetationMaterialITURMap, int]:
    """
    Build VegetationMaterialITUR dict from vegetation_materials.usda.

    Args:
        stage: USD stage containing the vegetation materials

    Returns:
        Tuple[VegetationMaterialITURMap, int]: A tuple containing a mapping of
        vegetation material names to (id, material properties) pairs.
        The error code (0 if success, < 0 if not).
    """
    material_dict = VegetationMaterialITURMap()

    materials_prim = stage.GetPrimAtPath(Sdf.Path("/Materials/vegetation"))
    if not materials_prim.IsValid():
        logging.warning("Did not find /Materials/vegetation prim in stage.")
        return material_dict, 0

    vegetation_material_id = len(material_dict)

    for material in materials_prim.GetChildren():
        a = read_optional_attribute(material, "A", "ITU-R P.833-10 A", float)
        if a is None:
            return material_dict, -1

        b = read_optional_attribute(material, "B", "ITU-R P.833-10 B", float)
        if b is None:
            return material_dict, -2

        c = read_optional_attribute(material, "C", "ITU-R P.833-10 C", float)
        if c is None:
            return material_dict, -3

        e = read_optional_attribute(material, "E", "ITU-R P.833-10 E", float)
        if e is None:
            return material_dict, -4

        g = read_optional_attribute(material, "G", "ITU-R P.833-10 G", float)
        if g is None:
            return material_dict, -5

        scattering_power_factor = read_optional_attribute(
            material, "scattering_power_factor", "Scattering Power Factor", float
        )
        if scattering_power_factor is None:
            return material_dict, -6

        k_xpol = read_optional_attribute(
            material, "k_xpol", "Scattering Cross-/Col-pol Power Ratio", float
        )
        if k_xpol is None:
            return material_dict, -7

        # Legacy vegetation_materials.usda does not have an id attribute (it is optional), so
        # in this case we use incrementing material_id every time we insert a
        # material into materials dict
        tag = read_optional_attribute(
            material,
            "id",
            "Identification number for the vegetation material",
            int,
            required=False,
        )
        if tag is None:
            logging.error(
                f"Did not find attribute id in vegetation_materials.usda for {material.GetPath()}"
            )
            return material_dict, -1

        id_val = tag
        material_name = material.GetName()
        logging.debug(f"material_tag={id_val}\tmaterial_name={material_name}")

        em_material = EMVegetationMaterial_ITUR(
            A=a,
            B=b,
            C=c,
            E=e,
            G=g,
            scattering_power_factor=float(scattering_power_factor),
            k_xpol=float(k_xpol),
        )

        # The material ids must be unique so only insert if not already there
        if material_name not in material_dict:
            material_dict[material_name] = (id_val, em_material)
            vegetation_material_id += 1

    logging.debug(
        f"Found {vegetation_material_id} unique vegetation materials in {materials_prim.GetPath()}"
    )
    return material_dict, 0


# pylint: disable-next=too-many-branches
def read_material_tags_per_triangle(  # noqa: C901
    node: Usd.Prim, num_triangles: int
) -> Optional[NDArray[np.int32]]:
    """Read per-triangle material tags from a prim."""
    attr = node.GetAttribute("primvars:MaterialTag")
    if not attr:
        logging.error(f"Missing material tags for {node.GetPath()}")
        return None

    material_tags = attr.Get()
    if material_tags is None or not isinstance(material_tags, Vt.IntArray):
        logging.error(f"Missing material tags for {node.GetPath()}")
        return None

    material_tags_array = np.array(material_tags, dtype=np.int32)

    if material_tags_array.size == num_triangles:
        return material_tags_array

    if material_tags_array.size == 1 and num_triangles > 0:
        return np.full((num_triangles,), material_tags_array[0], dtype=np.int32)

    logging.error(
        f"Material tags length mismatch for {node.GetPath()}: "
        f"expected {num_triangles} or 1, got {material_tags_array.size}"
    )
    return None


# pylint: disable-next=too-many-branches
def transform_vertices(  # noqa: C901
    points: NDArray[np.float64], xform_matrix: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Transform vertices using matrix multiplication."""
    homogeneous_points = np.column_stack([points, np.ones(len(points))])
    transformed = homogeneous_points @ xform_matrix.T
    return transformed[:, :3].astype(np.float64)


def _assign_material_ids(
    global_hash: Union[Sequence[int], NDArray[np.uint64]],
    material_assignment: Dict[int, int],
    default_material_id: int = 0,
) -> Tuple[NDArray[np.int32], int]:
    """Assign a material id to every triangle from its GlobalSurfaceHash.

    A hash with an entry in the assignment takes that entry's id; any other
    hash takes ``default_material_id``.

    Args:
        global_hash: Per-triangle ``primvars:GlobalSurfaceHash`` values
        material_assignment: Dictionary mapping hashes to material ids
        default_material_id: The 1st entry in `materials.json` from `SimConfig.Materials.default`.

    Returns:
        The per-triangle material ids, and the number of triangles whose hash
        had no entry and so took ``default_material_id``.
    """
    no_entry = -1  # material ids are positions in load order, never negative
    lookup = material_assignment.get
    ids = np.fromiter(
        (lookup(tri_hash, no_entry) for tri_hash in global_hash),
        dtype=np.int64,
        count=len(global_hash),
    )
    fallback = ids == no_entry
    ids[fallback] = default_material_id
    return ids.astype(np.int32), int(np.count_nonzero(fallback))


# Material that interior prims (floor slabs) take when their triangles have no
# assignment entry or an unknown MaterialTag, if the loaded set has it
INTERIOR_DEFAULT_MATERIAL = "concrete_floor"

# Reserved GlobalSurfaceHash values: the tile id with all 19 high bits set is
# never issued to a real tile, so keys in it mark a surface class rather than
# a location. The map pipeline writes INTERIOR_FLOOR_HASH on every interior
# slab and BUILDING_GROUND_HASH on every building ground patch, each as one
# constant primvar value per prim.
TILE_ID_BITS = 19
RESERVED_CLASS_BASE = ((1 << TILE_ID_BITS) - 1) << (64 - TILE_ID_BITS)
TILE_ID_MASK = RESERVED_CLASS_BASE
INTERIOR_FLOOR_HASH = RESERVED_CLASS_BASE | 1  # 0xFFFFE00000000001
BUILDING_GROUND_HASH = RESERVED_CLASS_BASE | 2  # 0xFFFFE00000000002

# Scope of the building ground patches, beside the ground plane: one
# terrain-class mesh per building, a copy of the terrain inside its
# footprint lifted 2 mm, keyed BUILDING_GROUND_HASH
GROUND_PATCH_SCOPE = "ground_patches"


def ground_patch_prims(parent: Usd.Prim) -> List[Usd.Prim]:
    """Return the building ground patch prims under ``<parent>/ground_patches``.

    They are read with the terrain, after the ground plane, so the ground
    plane keeps its mesh index. A map without the scope gives no prim.
    """
    scope = parent.GetChild(GROUND_PATCH_SCOPE)
    if not scope.IsValid():
        return []
    return list(scope.GetChildren())


def is_reserved_class_hash(values: Sequence[int]) -> NDArray[np.bool_]:
    """Return, element-wise, whether the key sits in the reserved class tile."""
    arr = np.asarray(values, dtype=np.uint64)
    tile_bits = arr & np.uint64(TILE_ID_MASK)
    mask: NDArray[np.bool_] = np.equal(tile_bits, np.uint64(RESERVED_CLASS_BASE))
    return mask


def _broadcast_constant_hash(
    global_hash_attr: Usd.Attribute, num_triangles: int
) -> NDArray[np.uint64]:
    """Return the per-triangle keys.

    One value with constant interpolation covers every triangle. Any other
    array is returned as stored, so the triangle-count check still applies.
    """
    keys: NDArray[np.uint64] = np.asarray(global_hash_attr.Get(), dtype=np.uint64)
    is_constant = (
        UsdGeom.Primvar(global_hash_attr).GetInterpolation() == UsdGeom.Tokens.constant
    )
    if keys.size == 1 and num_triangles != 1 and is_constant:
        keys = np.full(num_triangles, keys[0], dtype=np.uint64)
    return keys


INTERIOR_OBJECT_TYPE = "buildingInterior"
# Unknown MaterialTag values listed in the per-prim warning, at most
_MAX_LISTED_TAGS = 10


def interior_default_material_id(material_dict: MaterialMap) -> int:
    """Return the default material id of interior prims.

    Args:
        material_dict: Material name to (id, properties) pairs

    Returns:
        The id of ``INTERIOR_DEFAULT_MATERIAL`` if the set has that entry,
        else 0, the id every other prim defaults to.
    """
    for name, value in material_dict.items():
        if str(name) == INTERIOR_DEFAULT_MATERIAL:
            return int(value[0])
    return 0


def is_interior_prim(node: Usd.Prim) -> bool:
    """Whether a prim is a building interior.

    Interiors carry ObjectType ``buildingInterior`` or sit under an
    ``interior`` scope, e.g. ``/World/buildings/interior``.
    """
    if (
        node.HasAttribute("ObjectType")
        and node.GetAttribute("ObjectType").Get() == INTERIOR_OBJECT_TYPE
    ):
        return True
    return "interior" in node.GetPath().GetParentPath().pathString.split("/")


def _replace_unknown_tags(
    node: Usd.Prim,
    material_tags: NDArray[np.int32],
    material_id_map: Dict[int, EMMaterial] | Dict[int, EMVegetationMaterial_ITUR],
    default_material_id: int,
) -> Tuple[NDArray[np.int32], int]:
    """Give the default material id to triangles whose tag is not in the set.

    One WARNING per prim with at least one such triangle names the prim, the
    unknown tag values and the id they were given.

    Returns:
        The per-triangle material ids, and the number of triangles whose tag
        was unknown and so took ``default_material_id``.
    """
    known = np.array(list(material_id_map.keys()), dtype=np.int64)
    unknown = ~np.isin(material_tags, known)
    num_unknown = int(np.count_nonzero(unknown))
    if num_unknown == 0:
        return material_tags, 0
    tags = np.unique(material_tags[unknown])
    listed = ", ".join(str(t) for t in tags[:_MAX_LISTED_TAGS])
    more = (
        f" and {tags.size - _MAX_LISTED_TAGS} more"
        if tags.size > _MAX_LISTED_TAGS
        else ""
    )
    logging.warning(
        f"Unknown material tags on {node.GetPath()}: {listed}{more} have no "
        f"entry in the loaded material set; their {num_unknown} of "
        f"{material_tags.size} triangles use material id {default_material_id}."
    )
    ids = material_tags.copy()
    ids[unknown] = default_material_id
    return ids, num_unknown


@dataclass
class MeshArrays:
    """A mesh prim's stage data as read: points, face vertex indices, local-to-world.

    Kept beside the solver mesh so that a second reader of the same prims
    (the mobility model's trimesh set) builds from these arrays instead of
    reading the stage again; see ``scenario_reader.trimesh_from_arrays``.
    """

    points: NDArray[np.float32]
    face_indices: NDArray[np.int32]
    local_to_world: Gf.Matrix4d


@dataclass
class ReadMeshResults:
    """Results of reading a mesh from a prim."""

    mesh: Mesh
    spatial_indices: NDArray[np.uint64]
    arrays: MeshArrays
    # Triangles read through primvars:GlobalSurfaceHash, and those among them
    # whose hash had no assignment entry and took the default material id;
    # both 0 for a mesh without the hash
    num_hashed_triangles: int = 0
    num_fallback_triangles: int = 0
    # Triangles read through primvars:MaterialTag whose tag is not in the
    # loaded material set and took the default material id
    num_unknown_tag_triangles: int = 0


# pylint: disable-next=too-many-locals
def _read_mesh_from_prim(
    node: Usd.Prim,
    xform_cache: UsdGeom.XformCache,
    material_id_map: Dict[int, EMMaterial] | Dict[int, EMVegetationMaterial_ITUR],
    material_assignment: Dict[int, int],
    default_material_id: int = 0,
) -> Optional[ReadMeshResults]:
    """Read a mesh from a UsdGeom.Mesh prim.

    Args:
        node: The mesh prim
        xform_cache: Cache of local-to-world transforms
        material_id_map: Material id to material properties
        material_assignment: GlobalSurfaceHash to material id
        default_material_id: Id given to a hashed triangle without an
            assignment entry and to a tagged triangle whose MaterialTag is not
            in ``material_id_map``

    Returns:
        The mesh and its counts, or None when the prim cannot be read.
    """
    # Get transform
    local_to_world = xform_cache.GetLocalToWorldTransform(node)
    xform = local_to_world.GetTranspose()
    xform_matrix = np.array(xform).reshape(4, 4)

    # Get mesh attributes
    points_attr = node.GetAttribute("points")
    indices_attr = node.GetAttribute("faceVertexIndices")
    counts_attr = node.GetAttribute("faceVertexCounts")
    global_hash_attr = node.GetAttribute("primvars:GlobalSurfaceHash")

    if not all([points_attr, indices_attr, counts_attr]):
        logging.error(
            f"Invalid mesh {node.GetPath()}, "
            "which is a UsdGeom.Mesh prim and has attributes "
            "'AerialRFMesh' and 'primvars:MaterialTag', "
            "but misses 'points', 'faceVertexIndices', or 'faceVertexCounts'."
        )
        return None

    points = np.array(points_attr.Get())
    indices = np.array(indices_attr.Get())
    counts = counts_attr.Get()

    if (
        not all([points is not None, indices is not None, counts is not None])
        or len(indices) % 3 != 0
    ):
        logging.error(f"Invalid mesh data for {node.GetPath()}")
        return None

    num_triangles = len(indices) // 3
    num_hashed_triangles = 0
    num_fallback_triangles = 0
    num_unknown_tag_triangles = 0
    if (
        global_hash_attr.IsValid()
    ):  # From AODT 1.5, per assignment or default material id
        global_hash = _broadcast_constant_hash(global_hash_attr, num_triangles)
        per_triangle_materials, num_fallback_triangles = _assign_material_ids(
            global_hash, material_assignment, default_material_id
        )
        num_hashed_triangles = len(per_triangle_materials)
        if len(per_triangle_materials) != num_triangles:
            logging.error(
                f"{node.GetPath()}: has {num_triangles} triangles, "
                "but `primvars:GlobalSurfaceHash` has "
                f"{len(per_triangle_materials)} elements."
            )
            return None
        spatial_indices = np.array(global_hash, dtype=np.uint64)

    else:  # Backwards compatibility for AODT 1.4 and earlier
        per_triangle_materials_res = read_material_tags_per_triangle(
            node, num_triangles
        )
        if per_triangle_materials_res is None:
            return None
        per_triangle_materials, num_unknown_tag_triangles = _replace_unknown_tags(
            node, per_triangle_materials_res, material_id_map, default_material_id
        )
        spatial_indices = np.array([], dtype=np.uint64)  # empty will be detected later

    transformed_points = transform_vertices(points, xform_matrix)

    vertices = transformed_points[indices].reshape(-1, 3).astype(np.float32)

    if not all(tag in material_id_map for tag in per_triangle_materials):
        logging.error(
            f"Invalid material tags found: \n"
            f"mesh_node={node.GetPath()}\n"
            f"material_tags={per_triangle_materials.tolist()}\n"
            f"material_id_map={material_id_map}"
        )
        return None

    material_ids = per_triangle_materials

    mesh = Mesh()
    mesh.mesh_vertices = numpy_to_float3_vec(vertices)
    mesh.triangle_material_ids = I32Vec(material_ids)

    return ReadMeshResults(
        mesh=mesh,
        spatial_indices=spatial_indices,
        arrays=MeshArrays(
            points=points, face_indices=indices, local_to_world=local_to_world
        ),
        num_hashed_triangles=num_hashed_triangles,
        num_fallback_triangles=num_fallback_triangles,
        num_unknown_tag_triangles=num_unknown_tag_triangles,
    )


@dataclass
class BuildMeshVecResults:
    """Results of building meshes from a list of prims."""

    mesh_vec: MeshVec
    is_success: bool
    spatial_indices: List[NDArray[np.uint64]] = field(default_factory=list)
    # The arrays every mesh was built from, by prim path
    mesh_arrays: Dict[str, MeshArrays] = field(default_factory=dict)
    # By the prim's ObjectType value ("" when the prim has none): triangles
    # read through primvars:GlobalSurfaceHash, and those among them whose hash
    # had no assignment entry and took the default material id. Prims without
    # the hash are not counted.
    hashed_triangles: Dict[str, int] = field(default_factory=dict)
    fallback_triangles: Dict[str, int] = field(default_factory=dict)
    # By the same key: triangles whose MaterialTag is not in the loaded
    # material set and took the default material id
    unknown_tag_triangles: Dict[str, int] = field(default_factory=dict)


def _add_fallback_counts(
    res: BuildMeshVecResults, node: Usd.Prim, read_results: ReadMeshResults
) -> None:
    """Add a mesh's hashed, fallback and unknown-tag triangles by ObjectType.

    A prim under an interior scope without that ObjectType counts as
    ``buildingInterior``, the scope its default material came from.
    """
    object_type = (
        str(node.GetAttribute("ObjectType").Get())
        if node.HasAttribute("ObjectType")
        else ""
    )
    if is_interior_prim(node):
        object_type = INTERIOR_OBJECT_TYPE
    if read_results.num_unknown_tag_triangles > 0:
        res.unknown_tag_triangles[object_type] = (
            res.unknown_tag_triangles.get(object_type, 0)
            + read_results.num_unknown_tag_triangles
        )
    if read_results.num_hashed_triangles == 0:
        return
    res.hashed_triangles[object_type] = (
        res.hashed_triangles.get(object_type, 0) + read_results.num_hashed_triangles
    )
    res.fallback_triangles[object_type] = (
        res.fallback_triangles.get(object_type, 0) + read_results.num_fallback_triangles
    )


def build_meshes_from_prims(  # noqa: C901
    prims: List[Usd.Prim],
    material_id_map: Dict[int, EMMaterial],
    xform_cache: UsdGeom.XformCache,
    material_assignment: Dict[int, int] | None = None,
    require_si: bool = False,
    interior_default_id: int = 0,
) -> BuildMeshVecResults:
    """Build meshes per building/terrain prim.

    Args:
        prims: List of Usd.Prim objects to build meshes from
        material_id_map: Dictionary mapping material ids to EMMaterial objects
        xform_cache: UsdGeom.XformCache object to cache xform matrices
        material_assignment: Dictionary mapping material names to material ids
        require_si: Whether to require spatial indices (default: False)
        interior_default_id: Default material id of interior prims (see
            ``is_interior_prim``); every other prim defaults to 0

    """
    material_assignment = {} if material_assignment is None else material_assignment
    rf_count = 0
    diffusion_count = 0
    diffraction_count = 0
    transmission_count = 0

    res = BuildMeshVecResults(
        mesh_vec=MeshVec(),
        spatial_indices=[],
        is_success=False,
    )

    for node in prims:
        if node.HasAttribute("aerialVisibility"):
            visibility = node.GetAttribute("aerialVisibility").Get()
            if visibility is False:
                logging.debug(
                    f"Skipping {node.GetPath()} due to visibility attribute set to invisible"
                )
                continue

        if (
            not node.HasAttribute("AerialRFMesh")
            or not node.GetAttribute("AerialRFMesh").Get()
        ):
            continue

        read_results = _read_mesh_from_prim(
            node,
            xform_cache,
            material_id_map,
            material_assignment,
            default_material_id=(interior_default_id if is_interior_prim(node) else 0),
        )
        if read_results is None:
            return res
        mesh = read_results.mesh
        spatial_indices = read_results.spatial_indices
        res.mesh_arrays[node.GetPath().pathString] = read_results.arrays
        _add_fallback_counts(res, node, read_results)

        mesh.is_diffusion = (
            node.GetAttribute("AerialRFDiffuse").Get()
            if node.HasAttribute("AerialRFDiffuse")
            else False
        )

        # Set per-mesh diffuse surface element area (dS). Default: 1.0
        if node.HasAttribute("AerialRFdS") and node.GetAttribute("AerialRFdS").Get():
            mesh.diffuse_dS_sqm = node.GetAttribute("AerialRFdS").Get()
        else:
            mesh.diffuse_dS_sqm = 1.0

        mesh.is_diffraction = (
            node.GetAttribute("AerialRFDiffraction").Get()
            if node.HasAttribute("AerialRFDiffraction")
            else False
        )
        mesh.is_transmission = (
            node.GetAttribute("AerialRFTransmission").Get()
            if node.HasAttribute("AerialRFTransmission")
            else False
        )

        if (
            node.HasAttribute("ObjectType")
            and node.GetAttribute("ObjectType").Get() == "terrain"
        ) or node.GetParent().GetName() == GROUND_PATCH_SCOPE:
            # explicitly disable diffraction and transmission on terrain,
            # building ground patches included
            mesh.is_diffraction = False
            mesh.is_transmission = False

        rf_count += 1
        if mesh.is_diffusion:
            diffusion_count += 1
        if mesh.is_diffraction:
            diffraction_count += 1
        if mesh.is_transmission:
            transmission_count += 1

        res.mesh_vec.append(mesh)
        if require_si:
            res.spatial_indices.append(spatial_indices)

    triangle_count = sum(len(mesh.mesh_vertices) // 3 for mesh in res.mesh_vec)
    logging.debug(
        f"Loaded {len(res.mesh_vec)} meshes. Total triangles: {triangle_count}"
    )
    logging.debug(
        f"Mesh EM properties: rf_count={rf_count}, diffusion_count={diffusion_count}, "
        f"diffraction_count={diffraction_count}, transmission_count={transmission_count}"
    )

    res.is_success = True
    return res


@dataclass
class BldgTerrainMeshResult:
    """Results of building building and terrain meshes from a USD stage."""

    bldg_meshes: MeshVec
    terrain_meshes: MeshVec
    is_success: bool
    bldg_spatial_indices: List[NDArray[np.uint64]] = field(default_factory=list)
    terrain_spatial_indices: List[NDArray[np.uint64]] = field(default_factory=list)
    mesh_arrays: Dict[str, MeshArrays] = field(default_factory=dict)


# pylint: disable-next=too-many-branches
def read_building_and_terrain_meshes(  # noqa: C901
    stage: Usd.Stage, material_dict: MaterialMap
) -> BldgTerrainMeshResult:
    """
    Process a USD stage to extract building and terrain meshes with materials.

    Args:
        stage: USD stage containing the geometry
        material_dict: Dictionary mapping material names to (id, properties) pairs

    Returns:
        BldgTerrainMeshResult containing processed geometry
    """
    try:
        res = BldgTerrainMeshResult(
            bldg_meshes=MeshVec(),
            terrain_meshes=MeshVec(),
            is_success=False,
        )
        # Convert material_dict to id-based lookup
        material_id_map: Dict[int, EMMaterial] = {
            v[0]: v[1] for v in material_dict.values()
        }
        xform_cache = UsdGeom.XformCache()

        logging.debug("Building meshes for buildings")
        start_meshes = time.time()
        bldg_prims = get_all_building_prims(stage.GetPrimAtPath("/World/buildings"))
        building_meshes = build_meshes_from_prims(
            bldg_prims,
            material_id_map,
            xform_cache,
            material_assignment={},
            interior_default_id=interior_default_material_id(material_dict),
        )
        if not building_meshes.is_success:
            logging.error("Failed to build meshes for buildings")
            return res
        logging.debug(
            f"Built meshes for buildings in {(time.time() - start_meshes):.3f}s"
        )

        logging.debug("Building meshes for terrain")
        start_meshes = time.time()
        terrain_prim = stage.GetPrimAtPath("/World/ground_plane")
        if not terrain_prim.IsValid():
            logging.error("Terrain prim '/World/ground_plane' not found in USD stage")
            return res
        terrain_results = build_meshes_from_prims(
            [terrain_prim] + ground_patch_prims(stage.GetPrimAtPath("/World")),
            material_id_map,
            xform_cache,
            material_assignment={},
        )
        if not terrain_results.is_success:
            logging.error("Failed to build meshes for terrain")
            return res
        logging.debug(
            f"Built meshes for terrain in {(time.time() - start_meshes):.3f}s"
        )

        res.bldg_meshes = building_meshes.mesh_vec
        res.bldg_spatial_indices = building_meshes.spatial_indices
        res.terrain_meshes = terrain_results.mesh_vec
        res.terrain_spatial_indices = terrain_results.spatial_indices
        res.is_success = True
        return res
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Error building meshes for buildings and terrain: {e}")
        return res


# pylint: disable-next=too-many-branches
def read_scatterer_meshes(  # noqa: C901
    stage: Usd.Stage, material_dict: MaterialMap
) -> Tuple[MeshVec, int]:
    """
    Read the reference scatterer meshes and their materials.

    Args:
        stage: USD stage containing the geometry
        material_dict: Dictionary mapping material names to (id, properties) pairs

    Returns:
        Tuple of (ScattererMesh, int) containing scatterer mesh and error code
    """
    enable_dynamic_scattering = read_enable_dynamic_scattering(stage)
    if not enable_dynamic_scattering:
        logging.info("Dynamic scattering is disabled, skipping scatterer meshes")
        return MeshVec(), 0

    scatterer_meshes = MeshVec()

    rf_count = 0
    diffusion_count = 0
    diffraction_count = 0
    transmission_count = 0

    parrent_path_to_scatterer_meshes = "/World/scatterers"
    # collect all scatterer prims that
    # (1) have attributes 'AerialRFMesh' and 'primvars:MaterialTag'
    # (2) are UsdGeom.Mesh
    # (3) are not disabled for RF, i.e., prim.IsA(UsdGeom.Mesh)
    scatterer_prims = recursively_collect_prim_by_rule(
        stage.GetPrimAtPath(parrent_path_to_scatterer_meshes),
        lambda prim: prim.HasAttribute("AerialRFMesh")
        and prim.HasAttribute("primvars:MaterialTag")
        and prim.IsA(UsdGeom.Mesh),
    )
    if not scatterer_prims:
        logging.warning(
            f"No scatterer meshes found in {parrent_path_to_scatterer_meshes}"
        )
        return MeshVec(), 0

    xform_cache = UsdGeom.XformCache()
    material_id_map = {v[0]: v[1] for v in material_dict.values()}
    for mesh_node in scatterer_prims:
        read_results = _read_mesh_from_prim(
            mesh_node, xform_cache, material_id_map, material_assignment={}
        )
        if read_results is None:
            return MeshVec(), -1
        mesh = read_results.mesh

        # must have attr 'AerialRFMesh' due to the filter rule for `scatterer_prims`
        if not mesh_node.GetAttribute("AerialRFMesh").Get():
            logging.warning(
                f"Vehicular scatterer mesh for {mesh_node.GetPath()} is not enabled for RF."
            )
            continue

        # Set diffuse surface element area (dS). Default: 0.1
        if (
            mesh_node.HasAttribute("AerialRFdS")
            and mesh_node.GetAttribute("AerialRFdS").Get()
        ):
            mesh.diffuse_dS_sqm = mesh_node.GetAttribute("AerialRFdS").Get()
        else:
            mesh.diffuse_dS_sqm = 0.1

        mesh.is_diffusion = (
            mesh_node.GetAttribute("AerialRFDiffuse").Get()
            if mesh_node.HasAttribute("AerialRFDiffuse")
            else False
        )

        # disable diffraction and transmission on vehicles
        mesh.is_diffraction = False
        mesh.is_transmission = False

        rf_count += 1
        if mesh.is_diffusion:
            diffusion_count += 1
        if mesh.is_diffraction:
            diffraction_count += 1
        if mesh.is_transmission:
            transmission_count += 1

        scatterer_meshes.append(mesh)

    scatterer_triangle_count = sum(
        len(mesh.mesh_vertices) // 3 for mesh in scatterer_meshes
    )
    logging.debug(
        f"Loaded {len(scatterer_meshes)} scatterer mesh(es). "
        f"Total scatterer triangles: {scatterer_triangle_count}"
    )
    logging.info(
        f"Scatterer mesh EM properties: rf_count={rf_count}, diffraction_count={diffraction_count}"
        f", diffusion_count={diffusion_count}, transmission_count={transmission_count}"
    )

    return scatterer_meshes, 0


def read_vegetation_meshes(  # noqa: C901
    stage: Usd.Stage, material_dict: VegetationMaterialITURMap
) -> BuildMeshVecResults:
    """Read the reference vegetation meshes and their materials.

    Args:
        stage: USD stage containing the geometry
        material_dict: Dictionary mapping material names to (id, properties) pairs

    Returns:
        BuildMeshVecResults with mesh_vec, spatial_indices, and is_success
    """
    res = BuildMeshVecResults(
        mesh_vec=MeshVec(),
        spatial_indices=[],
        is_success=False,
    )

    rf_count = 0
    diffusion_count = 0
    diffraction_count = 0
    transmission_count = 0

    parrent_path_to_vegetation_meshes = "/World/vegetation"
    if not stage.GetPrimAtPath(parrent_path_to_vegetation_meshes).IsValid():
        logging.warning(
            f"No vegetation meshes found in {parrent_path_to_vegetation_meshes} - "
            "vegetation has no impact in RF propagation!"
        )
        res.is_success = True
        return res
    # collect all scatterer prims that
    # (1) have attributes 'AerialRFMesh' and 'primvars:MaterialTag'
    # (2) are UsdGeom.Mesh
    # (3) are not disabled for RF, i.e., prim.IsA(UsdGeom.Mesh)
    vegetation_prims = recursively_collect_prim_by_rule(
        stage.GetPrimAtPath(parrent_path_to_vegetation_meshes),
        lambda prim: prim.HasAttribute("AerialRFMesh")
        and prim.HasAttribute("primvars:MaterialTag")
        and prim.GetPath().pathString.endswith("canopyCylinder")
        and prim.IsA(UsdGeom.Mesh),
    )
    if not vegetation_prims:
        logging.warning(
            f"No vegetation meshes found in {parrent_path_to_vegetation_meshes} - "
            "vegetation has no impact in RF propagation!"
        )
        res.is_success = True
        return res

    xform_cache = UsdGeom.XformCache()
    material_id_map = {v[0]: v[1] for v in material_dict.values()}
    for mesh_node in vegetation_prims:
        read_results = _read_mesh_from_prim(
            mesh_node, xform_cache, material_id_map, material_assignment={}
        )
        if read_results is None:
            return res
        mesh = read_results.mesh

        # must have attr 'AerialRFMesh' due to the filter rule for `vegetation_prims`
        if not mesh_node.GetAttribute("AerialRFMesh").Get():
            logging.warning(
                f"Vegetation mesh for {mesh_node.GetPath()} is not enabled for RF."
            )
            continue

        # Set diffuse surface element area (dS). Default: 1.0
        if (
            mesh_node.HasAttribute("AerialRFdS")
            and mesh_node.GetAttribute("AerialRFdS").Get()
        ):
            mesh.diffuse_dS_sqm = mesh_node.GetAttribute("AerialRFdS").Get()
        else:
            mesh.diffuse_dS_sqm = 4.0

        mesh.is_diffusion = (
            mesh_node.GetAttribute("AerialRFDiffuse").Get()
            if mesh_node.HasAttribute("AerialRFDiffuse")
            else False
        )

        # disable diffraction on vegetation
        mesh.is_diffraction = False

        mesh.is_transmission = (
            mesh_node.GetAttribute("AerialRFTransmission").Get()
            if mesh_node.HasAttribute("AerialRFTransmission")
            else False
        )

        rf_count += 1
        if mesh.is_diffusion:
            diffusion_count += 1
        if mesh.is_diffraction:
            diffraction_count += 1
        if mesh.is_transmission:
            transmission_count += 1

        res.mesh_vec.append(mesh)

    vegetation_triangle_count = sum(
        len(mesh.mesh_vertices) // 3 for mesh in res.mesh_vec
    )
    logging.debug(
        f"Loaded {len(res.mesh_vec)} vegetation mesh(es). "
        f"Total vegetation triangles: {vegetation_triangle_count}"
    )
    logging.info(
        f"Vegetation mesh EM properties: rf_count={rf_count}, diffraction_count={diffraction_count}"
        f", diffusion_count={diffusion_count}, transmission_count={transmission_count}"
    )

    res.is_success = True
    return res


@dataclass
class VegMaterialParams:
    """Vegetation material assignment parameters."""

    assignment: Dict[int, int] = field(default_factory=dict)
    default_material_id: int = 0
    require_si: bool = False  # Whether to require spatial indices

    def get_material_id(self, global_surface_hash: int) -> int:
        """Get the material id for a given global surface hash."""
        return self.assignment.get(global_surface_hash, self.default_material_id)


@dataclass
class BuildVegInfoResults:
    """Results of building vegetation information."""

    vegetation_info_vec: VegetationInfoVec
    spatial_indices: List[int]
    is_success: bool
    # Instances whose vegetation:MaterialHash had no assignment entry and so
    # took the default material id
    num_fallback_instances: int = 0


def build_vegetation_info(  # noqa: C901
    stage: Usd.Stage, veg_material_params: VegMaterialParams | None = None
) -> BuildVegInfoResults:
    """
    Build vegetation information from USD stage.

    Args:
        stage: USD stage containing UE information
        veg_material_params: Vegetation material assignment parameters

    Returns:
        BuildVegInfoResults containing vegetation information and spatial indices
    """
    res = BuildVegInfoResults(
        vegetation_info_vec=VegetationInfoVec(),
        spatial_indices=[],
        is_success=True,
    )

    veg_material_params = (
        veg_material_params if veg_material_params else VegMaterialParams()
    )

    vegetation_prim_path = "/World/vegetation/TreeInstancer"

    vegetation_prim = stage.GetPrimAtPath(vegetation_prim_path)

    if not vegetation_prim or not vegetation_prim.IsValid():
        logging.warning(f"Vegetation prim not found at: {vegetation_prim_path}")
        return res

    pi = UsdGeom.PointInstancer(vegetation_prim)
    if not pi:
        logging.warning(f"Prim at: {vegetation_prim_path} is not a PointInstancer")
        return res

    # Core per-instance attrs (may be None if not authored → use defaults)
    time_code = Usd.TimeCode.Default()
    xforms = pi.ComputeInstanceTransformsAtTime(time_code, time_code)

    hash_attr_name = "vegetation:MaterialHash"
    veg_global_surface_hashes_attr = pi.GetPrim().GetAttribute(hash_attr_name)
    if not veg_global_surface_hashes_attr.IsValid():
        logging.error(f"Prim {vegetation_prim_path} has no attribute {hash_attr_name}")
        res.is_success = False
        return res
    veg_global_surface_hashes = veg_global_surface_hashes_attr.Get()

    num_vegetation_instances = len(xforms)
    if len(veg_global_surface_hashes) != num_vegetation_instances:
        logging.error(
            f"{vegetation_prim_path} has inconsistent instances and spatial hash:\n"
            f"Spatial hash: {len(veg_global_surface_hashes)} \n"
            f"Instances: {num_vegetation_instances}"
        )
        res.is_success = False
        return res

    for i in range(num_vegetation_instances):
        this_veg_info = VegetationInfo()
        this_veg_info.id = i
        this_veg_info.type = STREET_TREE
        this_veg_info.mesh_ind = 0  # currently only support one vegetation mesh
        this_veg_info.vegetation_material_id = veg_material_params.get_material_id(
            veg_global_surface_hashes[i]
        )
        if veg_global_surface_hashes[i] not in veg_material_params.assignment:
            res.num_fallback_instances += 1

        xform_i_transpose = xforms[i].GetTranspose()
        this_veg_info.transform = Matrix4x4()
        for j in range(4):
            for k in range(4):
                this_veg_info.transform.m[j][k] = xform_i_transpose[j][k]

        res.vegetation_info_vec.append(this_veg_info)

    if veg_material_params.require_si:
        res.spatial_indices = list(veg_global_surface_hashes)

    return res


def read_geometry_info(stage: Usd.Stage) -> Tuple[GeometryInfo, int]:
    """Read and process geometry information from a USD stage.

    Args:
        stage (Usd.Stage): The USD stage to process

    Returns:
        Tuple[GeometryInfo, int]: A tuple containing:
            - GeometryInfo: A structure containing the processed geometry information
            - int: Return code indicating success (0) or failure (non-zero)
    """
    logging.debug("reading material dictionary from stage")
    start_materials = time.time()
    gi = GeometryInfo()
    material_dict, ret = build_material_dictionary(stage)
    if ret != 0:
        return gi, ret
    vegetation_material_dict, ret = build_vegetation_material_dictionary(stage)
    if ret != 0:
        return gi, ret
    logging.debug(
        f"read material dictionaries from stage in {(time.time()-start_materials):.3f} seconds"
    )

    logging.debug("reading building and terrain from stage")
    start_buildings = time.time()
    bldg_terrain_result = read_building_and_terrain_meshes(stage, material_dict)
    if not bldg_terrain_result.is_success:
        return gi, -1
    logging.debug(
        f"read building and terrain from stage in "
        f"{(time.time()-start_buildings):.3f} seconds"
    )

    scatterer_mesh, ret_scatterer = read_scatterer_meshes(stage, material_dict)
    veg_results = read_vegetation_meshes(stage, vegetation_material_dict)
    if ret_scatterer != 0 or not veg_results.is_success:
        return gi, -1

    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    logging.info(f"Stage up-axis: {UsdGeom.GetStageUpAxis(stage)}")
    logging.info(f"Meters per unit: {meters_per_unit:.5f}")

    vegetation_info = VegetationInfoVec()
    if len(veg_results.mesh_vec) != 0:
        logging.debug("Building vegetation information from stage")
        start_vegetation = time.time()
        veg_info_res = build_vegetation_info(stage)
        if not veg_info_res.is_success:
            return gi, -1
        vegetation_info = veg_info_res.vegetation_info_vec
        logging.debug(
            f"Built {len(vegetation_info)} vegetation instances from "
            f"stage in {(time.time()-start_vegetation):.3f} seconds"
        )

    gi.building_mesh = bldg_terrain_result.bldg_meshes
    gi.terrain_mesh = bldg_terrain_result.terrain_meshes
    gi.scatterer_mesh = scatterer_mesh
    gi.vegetation_mesh = veg_results.mesh_vec
    gi.vegetation_info = vegetation_info
    gi.material_dict = material_dict
    gi.vegetation_material_ITUR_dict = vegetation_material_dict
    gi.meters_per_unit = meters_per_unit

    return gi, 0
