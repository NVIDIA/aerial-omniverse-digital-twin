# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""[MATERIAL_RANGE]: material parameters calibration can use."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from aodt.calibration.cal_manager import require_material_ranges
from aodt.connector.omni_messages import StartSimResult
from aodt.ctx_builder.material_builder import (
    build_material_map,
    build_vegetation_material_map,
)
from aodt.emsolver import EMMaterial  # type: ignore[attr-defined]
from aodt.fetcher.material_prim import (  # pylint: disable=protected-access
    BldgMaterial,
    VegetationMaterial,
    _load_materials_from_asset,
)
from aodt.utils.return_wrapper import Success

_ASSETS = Path(__file__).resolve().parents[5] / "tests" / "s3_test_data" / "assets"


def _ssr(materials: object, vegetation: object) -> StartSimResult:
    geometry = SimpleNamespace(
        material_dict=materials, vegetation_material_ITUR_dict=vegetation
    )
    return cast(StartSimResult, SimpleNamespace(geometry_info=geometry))


def test_out_of_range_materials_fail_together() -> None:
    """Every offending parameter is named in one [MATERIAL_RANGE] error."""
    bad = EMMaterial()
    bad.roughness_rms = -0.1
    bad.scattering_coeff = 3.0
    bad.c = float("nan")
    with pytest.raises(ValueError) as excinfo:
        require_material_ranges(_ssr({"brick": (1, bad)}, {}))
    message = str(excinfo.value)
    assert message.startswith("[MATERIAL_RANGE] ")
    for part in (
        "material 'brick': c=nan outside finite values",
        "material 'brick': roughness_rms=-0.1 outside [0, inf)",
        "material 'brick': scattering_coeff=3 outside [0, 1]",
    ):
        assert part in message


def test_sample_materials_pass() -> None:
    """The sample materials.json and vegetation_materials.json are in range."""
    if not (_ASSETS / "materials.json").is_file():
        pytest.skip(f"sample assets not in this tree: {_ASSETS}")
    loaded = _load_materials_from_asset(
        BldgMaterial, str(_ASSETS / "materials.json"), 0
    )
    veg_loaded = _load_materials_from_asset(
        VegetationMaterial, str(_ASSETS / "vegetation_materials.json"), 0
    )
    assert isinstance(loaded, Success) and isinstance(veg_loaded, Success)
    materials = build_material_map(loaded.value)
    vegetation = build_vegetation_material_map(veg_loaded.value)
    assert isinstance(materials, Success) and isinstance(vegetation, Success)
    require_material_ranges(_ssr(materials.value, vegetation.value))
