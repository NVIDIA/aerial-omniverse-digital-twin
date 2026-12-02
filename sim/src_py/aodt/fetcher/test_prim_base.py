# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for fetcher prim_base utilities."""

from pydantic import Field
from aodt.fetcher.prim_base import PrimBase, update_prim_from_dict
from aodt.fetcher.scenario_prim import ScenarioPrim
from aodt.utils.return_wrapper import Success, Failure


class PrimBaseTestCase(PrimBase):  # type: ignore[explicit-any]
    """Simple PrimBase subclass for unit testing."""

    name: str = "PrimBaseTestCase"
    int_attr: int = 1
    str_attr: str = "initial"
    validated_attr: int = Field(default=5, ge=1, le=10)


# =============================================================================
# Tests with ScenarioPrim (real prim)
# =============================================================================


def test_update_prim_from_dict_accepts_field_names() -> None:
    """Update with field names should succeed."""
    prim = ScenarioPrim()

    result = update_prim_from_dict(prim, {"sim_em_rays": 123})

    assert isinstance(result, Success)
    assert prim.sim_em_rays == 123


def test_update_prim_from_dict_rejects_alias_names() -> None:
    """Alias names (colon keys) are not accepted by update_prim_from_dict."""
    prim = ScenarioPrim()

    result = update_prim_from_dict(prim, {"sim:em:rays": 123})

    assert isinstance(result, Failure)
    assert prim.sim_em_rays == 500


def test_update_prim_from_dict_unknown_attr() -> None:
    """Unknown attributes should return error."""
    prim = ScenarioPrim()

    result = update_prim_from_dict(prim, {"unknown_field": 1})

    assert isinstance(result, Failure)
    assert prim.sim_em_rays == 500


def test_update_prim_from_dict_type_mismatch() -> None:
    """Type mismatches should return error."""
    prim = ScenarioPrim()

    result = update_prim_from_dict(prim, {"sim_em_rays": "bad-type"})

    assert isinstance(result, Failure)
    assert prim.sim_em_rays == 500


# =============================================================================
# Tests with custom test prim
# =============================================================================


def test_update_prim_from_dict_valid_update() -> None:
    """Valid updates should succeed and modify values."""
    prim = PrimBaseTestCase()

    result = update_prim_from_dict(prim, {"int_attr": 10, "str_attr": "updated"})

    assert isinstance(result, Success)
    assert prim.int_attr == 10
    assert prim.str_attr == "updated"


def test_update_prim_from_dict_validator_failure() -> None:
    """Field validator failures should return error."""
    prim = PrimBaseTestCase()
    original_value = prim.validated_attr

    result = update_prim_from_dict(prim, {"validated_attr": 100})

    assert isinstance(result, Failure)
    assert prim.validated_attr == original_value
