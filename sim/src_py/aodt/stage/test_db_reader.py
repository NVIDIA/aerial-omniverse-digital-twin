# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test db_reader functionality."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict
from unittest.mock import patch, MagicMock
import base64
import os
import pickle
import numpy as np
import pytest
from aodt.stage import db_reader
from aodt.database import (  # type: ignore[attr-defined]
    DBInfo,
    DBSettings,
)
from aodt.stage.db_reader import (
    read_db_info_table,
    _get_all_veg_prims,
    _restore_point_instancers_and_prototypes,
)
from aodt.utils import StringVec  # type: ignore[attr-defined]


@dataclass
class ReadDbInfoTableTestCase:
    """Test case for read_db_info_table function."""

    mock_return_value: Optional[List[DBInfo]]
    mock_side_effect: Optional[Exception]
    expected_db_info_attributes: Optional[Dict[str, str]]
    expected_return_code: int
    description: str


TEST_CASES_READ_DB_INFO_TABLE = [
    ReadDbInfoTableTestCase(
        mock_return_value=[
            DBInfo(
                scene_url="test_scene.usd",
                scene_timestamp="123456789",
                db_author="test_author",
                db_notes="test_notes",
                db_timestamp="987654321",
                db_schemas_version="1.3.0",
                db_content="test_content",
                du_asset_path="/path/to/du",
                ru_asset_path="/path/to/ru",
                ue_asset_path="/path/to/ue",
                opt_in_tables=StringVec(["table1", "table2"]),
            )
        ],
        mock_side_effect=None,
        expected_db_info_attributes={
            "scene_url": "test_scene.usd",
            "db_author": "test_author",
            "db_notes": "test_notes",
            "du_asset_path": "/path/to/du",
            "ru_asset_path": "/path/to/ru",
            "ue_asset_path": "/path/to/ue",
        },
        expected_return_code=0,
        description="Success case: read_db_info returns list with one DBInfo",
    ),
    ReadDbInfoTableTestCase(
        mock_return_value=[
            DBInfo(
                scene_url="first_scene.usd",
                scene_timestamp="111111111",
                db_author="first_author",
                db_notes="first_notes",
                db_timestamp="222222222",
                db_schemas_version="1.3.0",
                db_content="first_content",
                du_asset_path="/path/to/first/du",
                ru_asset_path="/path/to/first/ru",
                ue_asset_path="/path/to/first/ue",
                opt_in_tables=StringVec(["table1"]),
            ),
            DBInfo(
                scene_url="second_scene.usd",
                scene_timestamp="333333333",
                db_author="second_author",
                db_notes="second_notes",
                db_timestamp="444444444",
                db_schemas_version="1.3.0",
                db_content="second_content",
                du_asset_path="/path/to/second/du",
                ru_asset_path="/path/to/second/ru",
                ue_asset_path="/path/to/second/ue",
                opt_in_tables=StringVec(["table2"]),
            ),
        ],
        mock_side_effect=None,
        expected_db_info_attributes={
            "scene_url": "first_scene.usd",
            "db_author": "first_author",
            "db_notes": "first_notes",
            "du_asset_path": "/path/to/first/du",
            "ru_asset_path": "/path/to/first/ru",
            "ue_asset_path": "/path/to/first/ue",
        },
        expected_return_code=0,
        description="Success: read_db_info returns list of length 2 (should return first)",
    ),
    ReadDbInfoTableTestCase(
        mock_return_value=None,
        mock_side_effect=RuntimeError("Database connection failed"),
        expected_db_info_attributes=None,
        expected_return_code=-1,
        description="Error case: read_db_info raises exception",
    ),
    ReadDbInfoTableTestCase(
        mock_return_value=None,
        mock_side_effect=None,
        expected_db_info_attributes=None,
        expected_return_code=-2,
        description="Error case: read_db_info returns None",
    ),
    ReadDbInfoTableTestCase(
        mock_return_value=[],
        mock_side_effect=None,
        expected_db_info_attributes=None,
        expected_return_code=-2,
        description="Error case: read_db_info returns empty list",
    ),
]


@pytest.mark.parametrize("test_case", TEST_CASES_READ_DB_INFO_TABLE)
def test_read_db_info_table(test_case: ReadDbInfoTableTestCase) -> None:
    """Test read_db_info_table function with various scenarios."""
    # Create a DBSettings object
    db = DBSettings(address="localhost", name="test_db", port=8123)

    # Mock the read_db_info function
    with patch("aodt.stage.db_reader.read_db_info") as mock_read_db_info:
        # Configure the mock based on test case
        if test_case.mock_side_effect:
            mock_read_db_info.side_effect = test_case.mock_side_effect
            mock_read_db_info.return_value = None
        else:
            mock_read_db_info.return_value = test_case.mock_return_value

        # Call the function under test
        db_info, ret_code = read_db_info_table(db)

        # Verify the mock was called with correct arguments
        mock_read_db_info.assert_called_once_with(db)

        # Check return code
        assert ret_code == test_case.expected_return_code, (
            f"Expected return code {test_case.expected_return_code}, "
            f"but got {ret_code} for test: {test_case.description}"
        )

        # Check DBInfo attributes if expected
        if test_case.expected_return_code == 0:
            assert test_case.expected_db_info_attributes is not None
            for attr, expected_value in test_case.expected_db_info_attributes.items():
                actual_value = getattr(db_info, attr)
                assert actual_value == expected_value, (
                    f"Expected {attr}={expected_value}, but got {actual_value} "
                    f"for test: {test_case.description}"
                )
        else:
            # For error cases, verify db_info is an empty DBInfo object
            assert isinstance(db_info, DBInfo)
            # Check that it's a default/empty DBInfo
            # Since we don't know the exact default values, we just check it's created


def test_get_all_veg_prims_success() -> None:
    """Test _get_all_veg_prims with a typical vegetation structure."""
    mock_stage = MagicMock()
    mock_veg_prim = MagicMock()
    mock_instancer1 = MagicMock()
    mock_proto1 = MagicMock()

    mock_instancer1.GetPath.return_value.pathString = "/World/vegetation/Instancer1"
    mock_proto1.GetPath.return_value.pathString = (
        "/World/vegetation/Instancer1/Prototype1"
    )

    mock_stage.GetPrimAtPath.return_value = mock_veg_prim
    mock_veg_prim.IsValid.return_value = True
    mock_veg_prim.GetChildren.return_value = [mock_instancer1]
    mock_instancer1.IsValid.return_value = True
    mock_instancer1.GetChildren.return_value = [mock_proto1]

    result = _get_all_veg_prims(mock_stage)

    expected_paths = [
        "/World/vegetation/Instancer1",
        "/World/vegetation/Instancer1/Prototype1",
    ]
    assert result == expected_paths
    mock_stage.GetPrimAtPath.assert_called_once_with("/World/vegetation")


def test_get_all_veg_prims_no_veg_prim() -> None:
    """Test _get_all_veg_prims when the vegetation root prim is not valid."""
    mock_stage = MagicMock()
    mock_veg_prim = MagicMock()

    mock_stage.GetPrimAtPath.return_value = mock_veg_prim
    mock_veg_prim.IsValid.return_value = False

    result = _get_all_veg_prims(mock_stage)

    assert not result


@patch("aodt.stage.db_reader.UsdGeom")
def test_restore_point_instancers_and_prototypes_success(  # type: ignore[misc]
    mock_usd_geom: MagicMock,
) -> None:
    """Test successful restoration of point instancer prototypes."""
    mock_stage = MagicMock()
    mock_instancer_prim = MagicMock()
    mock_prototype_prim = MagicMock()
    mock_point_instancer_instance = MagicMock()

    mock_instancer_prim.IsA.return_value = True
    mock_stage.Traverse.return_value = [mock_instancer_prim]
    mock_usd_geom.PointInstancer = MagicMock(return_value=mock_point_instancer_instance)
    mock_instancer_prim.GetChildren.return_value = [mock_prototype_prim]
    mock_prototype_prim.IsValid.return_value = True
    mock_prototype_path = MagicMock()
    mock_prototype_prim.GetPath.return_value = mock_prototype_path

    prototypes_rel = mock_point_instancer_instance.GetPrototypesRel.return_value

    ret_val = _restore_point_instancers_and_prototypes(mock_stage)

    assert ret_val == 0
    mock_stage.Traverse.assert_called_once()
    mock_instancer_prim.IsA.assert_called_with(mock_usd_geom.PointInstancer)
    mock_usd_geom.PointInstancer.assert_called_once_with(mock_instancer_prim)
    prototypes_rel.SetTargets.assert_called_once_with([mock_prototype_path])


@patch("aodt.stage.db_reader.UsdGeom")
def test_restore_point_instancers_and_prototypes_no_instancers(  # type: ignore[misc]
    mock_usd_geom: MagicMock,
) -> None:
    """Test restoration with no point instancers on stage."""
    mock_stage = MagicMock()
    mock_non_instancer_prim = MagicMock()
    mock_non_instancer_prim.IsA.return_value = False
    mock_stage.Traverse.return_value = [mock_non_instancer_prim]

    ret_val = _restore_point_instancers_and_prototypes(mock_stage)

    assert ret_val == 0
    mock_usd_geom.PointInstancer.assert_not_called()


@patch("aodt.stage.db_reader.UsdGeom")
@patch("aodt.stage.db_reader.logging")
def test_restore_point_instancers_and_prototypes_no_prototypes(  # type: ignore[misc]
    mock_logging: MagicMock, mock_usd_geom: MagicMock
) -> None:
    """Test restoration with a point instancer that has no prototypes."""
    mock_stage = MagicMock()
    mock_instancer_prim = MagicMock()
    mock_point_instancer_instance = MagicMock()

    mock_instancer_prim.IsA.return_value = True
    mock_stage.Traverse.return_value = [mock_instancer_prim]
    mock_usd_geom.PointInstancer = MagicMock(return_value=mock_point_instancer_instance)
    mock_instancer_prim.GetChildren.return_value = []

    ret_val = _restore_point_instancers_and_prototypes(mock_stage)

    assert ret_val == 0
    mock_logging.warning.assert_called_once()
    mock_point_instancer_instance.GetPrototypesRel.assert_not_called()


@patch("aodt.stage.db_reader.UsdGeom")
@patch("aodt.stage.db_reader.logging")
def test_restore_point_instancers_and_prototypes_exception(  # type: ignore[misc]
    mock_logging: MagicMock, mock_usd_geom: MagicMock
) -> None:
    """Test that exceptions during restoration are handled correctly."""
    mock_stage = MagicMock()
    mock_instancer_prim = MagicMock()

    mock_instancer_prim.IsA.return_value = True
    mock_stage.Traverse.return_value = [mock_instancer_prim]
    mock_usd_geom.PointInstancer.side_effect = Exception("Test error")

    ret_val = _restore_point_instancers_and_prototypes(mock_stage)

    assert ret_val == -1
    mock_logging.error.assert_called_once()


def test_load_serialized_prims_rejects_code_execution_payload(tmp_path: Path) -> None:
    """A pickle that references arbitrary callables must not be executed."""
    marker = tmp_path / "aodt_pickle_poc"

    class Evil:  # pylint: disable=too-few-public-methods
        """Pickles to a call that runs a shell command."""

        def __reduce__(self):  # type: ignore[no-untyped-def]
            return (os.system, (f'touch "{marker}"',))

    payload = base64.b64encode(pickle.dumps([Evil()])).decode("utf-8")
    with pytest.raises(pickle.UnpicklingError, match="Disallowed global"):
        db_reader.load_serialized_prims(payload)
    assert not marker.exists()


def _prim_record(value: object) -> dict[str, object]:
    return {
        "path": "/World/a",
        "type_name": "Xform",
        "asset_paths": [],
        "attributes": [
            {
                "name": "p",
                "type_name": "float3[]",
                "custom": False,
                "timed": False,
                "value": value,
            }
        ],
    }


@pytest.mark.parametrize(
    "array",
    [
        np.arange(6, dtype=np.float32).reshape(2, 3),
        np.arange(6.0).reshape(2, 3).T,
        np.array(["a", "bc"]),
        np.zeros((0, 3)),
    ],
)
def test_load_serialized_prims_roundtrips_highest_protocol_arrays(
    array: object,
) -> None:
    """Arrays pickled the way save_stage_to_db writes them load back equal."""
    payload = base64.b64encode(
        pickle.dumps([_prim_record(array)], protocol=pickle.HIGHEST_PROTOCOL)
    ).decode("utf-8")
    loaded = db_reader.load_serialized_prims(payload)
    assert loaded[0]["path"] == "/World/a"
    assert np.array_equal(loaded[0]["attributes"][0]["value"], np.asarray(array))


@pytest.mark.parametrize(
    "record",
    [
        {"path": "/World/x"},
        {"path": "/World/x", "type_name": "Xform", "asset_paths": []},
        {"path": 3, "type_name": "Xform", "asset_paths": [], "attributes": []},
        {
            "path": "/World/x",
            "type_name": "Xform",
            "asset_paths": [],
            "attributes": [{"name": "p"}],
        },
        "not a dict",
    ],
)
def test_load_serialized_prims_rejects_malformed_records(record: object) -> None:
    """Records missing required fields are rejected before any stage edit."""
    payload = base64.b64encode(pickle.dumps([record])).decode("utf-8")
    with pytest.raises(pickle.UnpicklingError, match="malformed"):
        db_reader.load_serialized_prims(payload)
