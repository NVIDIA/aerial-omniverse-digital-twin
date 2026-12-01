# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python-visible contracts of the C++ calibration backend.

Each test pins a backend contract whose violation would be a silent defect:

- constants surface — Python receives only required scalars and operations,
  never mutable native config or internal declarations
"""

import ast
import inspect
import re
from pathlib import Path

from aodt.calibration import (  # type: ignore[attr-defined]
    SPEED_OF_LIGHT,
    CodebookState,
    beamforming_shared_codebook,
)
from aodt import calibration


_FORBIDDEN_NATIVE_TYPES = {
    "BatchedRayPaths",
    "GeometryTables",
    "Scene",
    "PreparedCalibrationScene",
    "RadioTables",
    "MaterialCatalog",
    "PanelCatalog",
    "LinkIndex",
    "BatchIndexRegistry",
    "Measurements",
    "EntityEnumeration",
    "EntityFacts",
    "MaterializedEntityAssignment",
    "MaterializedEntities",
    "FrequencySettings",
    "TimeAxis",
    "MemoryBudgetEstimate",
    "LossComputer",
    "MaterialCriterion",
    "lossterms",
    "itu_ground_truth_data",
    "RayBulk",
    "CalibrationConfig",
}


def test_constants_surface_is_narrow_and_sufficient() -> None:
    """Only production scalar values and native operations cross the seam."""
    assert SPEED_OF_LIGHT > 0.0
    assert isinstance(beamforming_shared_codebook(), bool)

    for removed_name in (
        "ADAM_CONFIG",
        "BEAMFORMING_CONFIG",
        "CALIBRATION_GROUPS",
        "CalibrationConfig",
        "GRID_SIZE",
        "RayBulk",
        "BatchedRayPaths",
        "GeometryTables",
        "Scene",
        "PreparedCalibrationScene",
        "RadioTables",
        "MaterialCatalog",
        "PanelCatalog",
        "LinkIndex",
        "BatchIndexRegistry",
        "Measurements",
        "EntityEnumeration",
        "EntityFacts",
        "MaterializedEntityAssignment",
        "MaterializedEntities",
        "FrequencySettings",
        "TimeAxis",
        "MemoryBudgetEstimate",
        "LossComputer",
        "MaterialCriterion",
        "BatchIndexState",
        "PaddingSizes",
        "MaterializedGeometry",
        "PreparedSceneResult",
        "ConfigMap",
        "CUSTOM_PATTERN_CONFIG",
        "GEOMETRY_CONFIG",
        "IMPLIES",
        "LATENT_COUPLING_MODES",
        "LATENT_PARAMS",
        "MULTIPOL_MODE_COHERENT_SUM",
        "NUM_POL_COMBOS",
        "PARAM_GROUPS",
        "REGULARIZATION_CONFIG",
        "REQUIRES",
        "SEALED_TRAINING_CONFIG",
        "TRAINING_CONFIG",
        "custom_pattern_config",
    ):
        assert not hasattr(calibration, removed_name)


def test_codebook_state_exports_no_pattern_fields() -> None:
    """Antenna patterns are not calibrated, so the codebook result carries none."""
    for name in ("pattern_e_fields", "pattern_active_mask"):
        assert not hasattr(CodebookState, name)


def test_native_surface_exposes_no_building_edges() -> None:
    """Building edges stay inside the native run: no bound name carries them."""
    for name in dir(calibration):
        if name.startswith("_"):
            continue
        value = getattr(calibration, name)
        if inspect.ismodule(value):
            continue
        members = dir(value) if inspect.isclass(value) else []
        for member in [name, *members, inspect.getdoc(value) or ""]:
            assert "edge" not in member.lower(), (name, member)


def test_public_boundary_has_no_internal_native_types() -> None:
    """Production Python neither names nor documents sealed native types."""
    source_root = Path(__file__).parents[2]
    for source_file in source_root.rglob("*.py"):
        if "tests" in source_file.parts:
            continue
        tree = ast.parse(source_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imported = {alias.name.rsplit(".", 1)[-1] for alias in node.names}
                assert not imported & _FORBIDDEN_NATIVE_TYPES, source_file
            if isinstance(node, ast.Attribute):
                assert node.attr not in _FORBIDDEN_NATIVE_TYPES, source_file


def test_native_boundary_has_no_internal_types() -> None:
    """Native callable declarations exclude private types."""
    forbidden_types = "|".join(sorted(_FORBIDDEN_NATIVE_TYPES))
    for name in dir(calibration):
        if name.startswith("_"):
            continue
        value = getattr(calibration, name)
        if not callable(value):
            continue
        declaration = f"{inspect.getdoc(value) or ''}\n"
        try:
            declaration += str(inspect.signature(value))
        except (TypeError, ValueError):
            pass
        assert not re.search(
            rf"(?:_calibration_emsolver|aodt\.calibration)\.(?:{forbidden_types})\b",
            declaration,
        ), (name, declaration)
