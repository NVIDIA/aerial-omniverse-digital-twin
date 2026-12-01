# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Writer for the calibrated materials and vegetation bundle.

Owns the presentation schema (display names, docs) and the file writes for
calibration's calibrated parameter values and association maps.
"""

import logging
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple, TypeAlias, Union

from aodt.calibration.cal_records import CalibrationParams
from aodt.calibration.export.output_records import (
    MaterialsOutput,
    VegetationOutput,
)
from aodt.calibration.export.output_paths import (
    CalibratedOutputTarget,
    derive_calibrated_file_path,
    resolve_staging_dir,
    write_json,
)

__all__ = ["build_materials_output_writer"]

#: Renders and persists calibration's calibrated material and vegetation
#: records, and returns the written artifact names for the run's file
#: registry. Returns ``None`` when there is nothing to write to (no staging
#: directory).
MaterialsOutputWriter: TypeAlias = Callable[
    [Optional[MaterialsOutput], Optional[VegetationOutput]],
    Optional[List[str]],
]

#: Display names the calibrated material schema carries, keyed by the
#: attribute name in the calibration result. They match the names the scene
#: consumer reads.
_MATERIAL_DISPLAY_NAMES: Dict[str, str] = {
    "a": "ITU-R P.2040 a",
    "b": "ITU-R P.2040 b",
    "c": "ITU-R P.2040 c",
    "d": "ITU-R P.2040 d",
    "thickness": "Thickness",
    "roughness_rms": "RMS Roughness",
    "scattering_coeff": "Scattering Coefficient",
    "k_xpol": "Scattering Cross-/Col-pol Power Ratio",
    "exponent_alpha_r": "Backward Scattering Lobe Exponent",
    "exponent_alpha_i": "Forward Scattering Lobe Exponent",
    "lambda_r": "Forward Scattering Lobe/Total Power Ratio",
}

_VEGETATION_DISPLAY_NAMES: Dict[str, str] = {
    "A": "ITU-R P.833-10 A",
    "B": "ITU-R P.833-10 B",
    "C": "ITU-R P.833-10 C",
    "E": "ITU-R P.833-10 E",
    "G": "ITU-R P.833-10 G",
    "scattering_power_factor": "Scattering power factor",
    "k_xpol": "Scattering Cross-/Col-pol Power Ratio",
}

_ID_KEY = "id"
_ID_DISPLAY_NAME = "ID"
_MATERIAL_ID_DOC = "Identification number for the calibrated material"
_VEGETATION_ID_DOC = "Identification number for the calibrated vegetation material"
_TREE_HASH_KEY = "tree_hash"
_TREE_HASH_DISPLAY_NAME = "Tree Hash"
_TREE_HASH_DOC = (
    "Coarsened primvars:TreeHash bucket key (shared by all instances in this bucket)"
)

#: Calibrated vegetation materials are named after their tree hash, so the
#: exact hash is recoverable from the name without a float round-trip.
_VEGETATION_NAME_PREFIX = "veg_hash_"


def _attribute(
    value: Union[float, str],
    display_name: str,
    doc: Optional[str] = None,
) -> Dict[str, Union[float, str]]:
    """Decorate one calibrated value with the schema's presentation fields.

    Args:
        value: Calibrated value as the schema carries it.
        display_name: Human-facing name for the attribute.
        doc: Prose description, omitted when the schema carries none.

    Returns:
        The attribute object the JSON document holds.
    """
    attribute: Dict[str, Union[float, str]] = {
        "value": value,
        "displayName": display_name,
    }
    if doc is not None:
        attribute["doc"] = doc
    return attribute


def _tree_hash_from_name(material_name: str) -> Optional[int]:
    """Recover the tree hash from a material name.

    Args:
        material_name: Calibrated vegetation material name.

    Returns:
        The tree hash, or ``None`` when the name does not carry one.
    """
    if not material_name.startswith(_VEGETATION_NAME_PREFIX):
        return None
    suffix = material_name[len(_VEGETATION_NAME_PREFIX) :]
    if not suffix.isdigit():
        return None
    return int(suffix)


def _document(
    definitions: Mapping[str, Mapping[str, Union[float, str]]],
    display_names: Dict[str, str],
    id_value: Callable[[str, Mapping[str, Union[float, str]]], int],
    id_doc: str,
    extra_fields: Optional[
        Callable[[str], Dict[str, Dict[str, Union[float, str]]]]
    ] = None,
) -> Dict[str, Dict[str, Dict[str, Union[float, str]]]]:
    """Render calibrated definitions in the schema the scene consumer reads.

    Args:
        definitions: Calibrated name -> parameter values, as the core emits.
        display_names: Presentation name per attribute key.
        id_value: Resolves the ``id`` attribute for one definition.
        id_doc: Prose description for the ``id`` attribute.
        extra_fields: Optional attributes to append per definition name.

    Returns:
        One decorated attribute set per calibrated name.
    """
    document: Dict[str, Dict[str, Dict[str, Union[float, str]]]] = {}
    for name, values in definitions.items():
        attributes: Dict[str, Dict[str, Union[float, str]]] = {
            key: _attribute(value, display_names.get(key, ""))
            for key, value in values.items()
            if key != _ID_KEY
        }
        attributes[_ID_KEY] = _attribute(
            int(id_value(name, values)), _ID_DISPLAY_NAME, id_doc
        )
        if extra_fields is not None:
            attributes.update(extra_fields(name))
        document[name] = attributes
    return document


def _material_document(
    materials: MaterialsOutput,
) -> Dict[str, Dict[str, Dict[str, Union[float, str]]]]:
    """Render the calibrated materials in the schema the scene consumer reads."""

    def _material_id(name: str, _values: Mapping[str, Union[float, str]]) -> int:
        if name not in materials.ids:
            raise KeyError(f"calibrated material {name!r} has no stable id")
        return materials.ids[name]

    return _document(
        materials.definitions,
        _MATERIAL_DISPLAY_NAMES,
        id_value=_material_id,
        id_doc=_MATERIAL_ID_DOC,
    )


def _vegetation_document(
    vegetation: VegetationOutput,
) -> Dict[str, Dict[str, Dict[str, Union[float, str]]]]:
    """Render the calibrated vegetation materials in the exported schema."""

    def _extra(material_name: str) -> Dict[str, Dict[str, Union[float, str]]]:
        tree_hash = _tree_hash_from_name(material_name)
        if tree_hash is None:
            return {}
        return {
            _TREE_HASH_KEY: _attribute(
                tree_hash, _TREE_HASH_DISPLAY_NAME, _TREE_HASH_DOC
            )
        }

    def _vegetation_id(name: str, values: Mapping[str, Union[float, str]]) -> int:
        if _ID_KEY not in values:
            raise KeyError(f"calibrated vegetation {name!r} has no stable id")
        return int(values[_ID_KEY])

    return _document(
        vegetation.definitions,
        _VEGETATION_DISPLAY_NAMES,
        id_value=_vegetation_id,
        id_doc=_VEGETATION_ID_DOC,
        extra_fields=_extra,
    )


def _display_path(
    calib_params: CalibrationParams,
    local_path: str,
) -> str:
    """Return the S3 location a staged artifact lands on, for logging.

    Args:
        calib_params: Params carrying the calibrated upload target.
        local_path: Path the artifact was staged at.

    Returns:
        The eventual ``s3://`` location, or *local_path* when the run keeps
        its calibrated bundle local.
    """
    s3_cfg = calib_params.export.calibration_s3_config
    folder_key = s3_cfg.folder_key if s3_cfg is not None else ""
    if not folder_key:
        return local_path

    parts = Path(local_path).parts
    if "Calibrated" not in parts:
        return local_path
    relative_key = "/".join(parts[parts.index("Calibrated") :])

    s3_conn = calib_params.export.s3_access
    bucket = s3_conn.bucket if s3_conn is not None else ""

    s3_root = f"s3://{folder_key.strip('/')}"
    if bucket:
        s3_root = f"s3://{bucket}/{folder_key.strip('/')}"
    return f"{s3_root}/{relative_key}"


def _persist(
    document: Mapping[str, object],
    associations: Mapping[str, str],
    targets: Tuple[CalibratedOutputTarget, CalibratedOutputTarget],
    label: str,
    mapped_what: str,
    staging_dir: str,
    calib_params: CalibrationParams,
) -> List[str]:
    """Write one calibrated definitions JSON and, when present, its associations.

    Args:
        document: Rendered definitions, keyed by calibrated material name.
        associations: Scene key -> calibrated material name; may be empty.
        targets: (definitions target, associations target) of the bundle.
        label: Human-readable kind, used in the log lines.
        mapped_what: What the association entries map, used in the log lines.
        staging_dir: Run staging root the core created for S3 upload.
        calib_params: Params the upload target is read from for logging.

    Returns:
        Absolute paths written, definitions first.
    """
    def_target, assign_target = targets
    def_path = Path(derive_calibrated_file_path(def_target, staging_dir))
    write_json(def_path, document)

    debug_payload = {
        "path": str(def_path),
        "entries": len(document),
        "sample_keys": sorted(document.keys())[:5],
    }
    logging.debug(f"[CALIBRATED {label.upper()} JSON] {debug_payload!r}")
    logging.info(
        f"Generated {len(document)} calibrated {label} JSON: "
        f"{_display_path(calib_params, str(def_path))}",
    )
    written = [str(def_path)]

    if not associations:
        return written

    assoc_path = Path(derive_calibrated_file_path(assign_target, staging_dir))
    write_json(assoc_path, associations)

    debug_payload = {
        "path": str(assoc_path),
        "entries": len(associations),
        "sample_keys": sorted(associations.keys())[:5],
    }
    logging.debug(f"[CALIBRATED {label.upper()} ASSOCIATION JSON] {debug_payload!r}")
    logging.info(f"Generated {label} association: {assoc_path}")
    logging.info(f"  Mapped {len(associations)} {mapped_what}")
    written.append(str(assoc_path))
    return written


def _persist_materials(
    materials: MaterialsOutput,
    staging_dir: str,
    calib_params: CalibrationParams,
) -> List[str]:
    """Write the calibrated materials and the polygons associated with them."""
    return _persist(
        _material_document(materials),
        materials.associations,
        (
            CalibratedOutputTarget.MATERIAL_DEF,
            CalibratedOutputTarget.MATERIAL_ASSIGN,
        ),
        "materials",
        "polygon entries to unique calibrated materials",
        staging_dir,
        calib_params,
    )


def _persist_vegetation(
    vegetation: VegetationOutput,
    staging_dir: str,
    calib_params: CalibrationParams,
) -> List[str]:
    """Write the calibrated vegetation materials and their tree associations."""
    return _persist(
        _vegetation_document(vegetation),
        vegetation.associations,
        (
            CalibratedOutputTarget.VEGETATION_MATERIAL_DEF,
            CalibratedOutputTarget.VEGETATION_MATERIAL_ASSIGN,
        ),
        "vegetation materials",
        "vegetation entries",
        staging_dir,
        calib_params,
    )


def build_materials_output_writer(
    calib_params: CalibrationParams,
) -> MaterialsOutputWriter:
    """Build the calibrated assets writer carried on ``CalibrationParams``.

    Args:
        calib_params: Params the run staging dir and the upload target are
            read from when the writer is invoked.

    Returns:
        Callable that renders the calibrated material and vegetation records
        into the calibrated JSON bundle, writes them under the run staging
        tree, and reports the artifact names for the run's file registry.
        Returns ``None`` when the params carry no staging directory.
    """

    def _write(
        materials: Optional[MaterialsOutput],
        vegetation: Optional[VegetationOutput],
    ) -> Optional[List[str]]:
        if materials is None and vegetation is None:
            return []

        staging_dir = resolve_staging_dir(calib_params, "Calibrated assets export")
        if staging_dir is None:
            return None

        written: List[str] = []
        try:
            if materials is not None:
                written.extend(_persist_materials(materials, staging_dir, calib_params))
            if vegetation is not None:
                written.extend(
                    _persist_vegetation(vegetation, staging_dir, calib_params)
                )
        except (OSError, TypeError, ValueError) as exc:
            logging.error(f"Error writing calibrated assets: {exc}")
            raise RuntimeError(f"Error writing calibrated assets: {exc}") from exc

        return written

    return _write
