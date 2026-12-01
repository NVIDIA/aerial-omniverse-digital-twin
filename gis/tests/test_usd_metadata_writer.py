# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import pathlib
import tempfile
import pytest
from pxr import Usd, Sdf, Vt

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)
from aodt_py.usd_metadata_writer import UsdMetadataWriter


@pytest.fixture
def metadata_writer():
    """Fixture to provide a UsdMetadataWriter instance."""
    return UsdMetadataWriter()


@pytest.fixture
def temp_stage():
    """Fixture to provide a temporary USD stage for testing."""
    temp_file = tempfile.NamedTemporaryFile(suffix='.usda', delete=False)
    temp_file.close()
    stage = Usd.Stage.CreateNew(temp_file.name)
    yield stage
    # Cleanup
    del stage
    if os.path.exists(temp_file.name):
        os.unlink(temp_file.name)


class TestUsdMetadataWriter:
    
    def test_empty_and_none_values(self, metadata_writer, temp_stage):
        """Test handling of empty strings, None values, and edge cases."""
        
        # Test with empty strings
        metadata_empty_strings = {
            "gis:dateOfCreation": "",  # Empty string
            "gis:mapCRS": "EPSG:4326",  # Valid value
            "gis:pipelineParams": "",  # Empty string
            "gis:version": "1.0"  # Valid value
        }
        
        # Empty strings are valid
        result = metadata_writer.write_to_stage_root_layer(temp_stage, metadata_empty_strings)
        assert result == True
        
        # Verify empty strings were written correctly
        custom_data = temp_stage.GetRootLayer().customLayerData
        assert custom_data["gis:dateOfCreation"] == ""
        assert custom_data["gis:pipelineParams"] == ""
        assert custom_data["gis:mapCRS"] == "EPSG:4326"
        assert custom_data["gis:version"] == "1.0"
        
        # Test with very long strings
        very_long_string = "A" * 10000  # 10k character string
        metadata_long_strings = {
            "gis:dateOfCreation": "2024-01-01T12:00:00Z",
            "gis:mapCRS": very_long_string,
            "gis:pipelineParams": very_long_string,
            "gis:version": "1.0"
        }
        
        # Should handle long strings without issues
        result = metadata_writer.write_to_stage_root_layer(temp_stage, metadata_long_strings)
        assert result == True
        
        # Verify long strings were written correctly
        custom_data = temp_stage.GetRootLayer().customLayerData
        assert custom_data["gis:mapCRS"] == very_long_string
        assert custom_data["gis:pipelineParams"] == very_long_string
        
        # Test with zero and boundary values
        metadata_boundary_values = {
            "gis:dateOfCreation": "2024-01-01T12:00:00Z",
            "gis:mapCRS": "EPSG:4326",
            "gis:version": "0",  # Zero as string
        }
        
        result = metadata_writer.write_to_stage_root_layer(temp_stage, metadata_boundary_values)
        assert result == True
        
        custom_data = temp_stage.GetRootLayer().customLayerData
        assert custom_data["gis:version"] == "0"
    
    def test_existing_metadata_preservation(self, metadata_writer, temp_stage):
        """Test that non-GIS metadata is preserved when writing GIS metadata."""
        
        # First, manually add some existing non-GIS metadata to the stage
        root_layer = temp_stage.GetRootLayer()
        existing_custom_data = {
            "cameraSettings": {
                "position": [500, 500, 500],
                "target": [0, 0, 0]
            },
            "audioSettings": {
                "dopplerScale": 1.0,
                "speedOfSound": 340
            },
            "renderSettings": {
                "samples": 256,
                "maxBounces": 8
            },
            "userCustomField": "important_user_data",
            "projectVersion": "2.1.0"
        }
        
        # Set the existing metadata
        root_layer.customLayerData = existing_custom_data
        
        # Verify existing metadata is there
        custom_data_before = root_layer.customLayerData
        assert "cameraSettings" in custom_data_before
        assert "audioSettings" in custom_data_before
        assert "renderSettings" in custom_data_before
        assert "userCustomField" in custom_data_before
        assert "projectVersion" in custom_data_before
        assert custom_data_before["userCustomField"] == "important_user_data"
        
        # Now write GIS metadata
        gis_metadata = {
            "gis:dateOfCreation": "2024-01-01T12:00:00Z",
            "gis:mapCRS": "EPSG:4326",
            "gis:pipelineParams": "citygml2aodt input.gml --epsg_in 4326 --epsg_out 32654",
            "gis:version": "3.0"
        }
        
        result = metadata_writer.write_to_stage_root_layer(temp_stage, gis_metadata)
        assert result == True
        
        # Verify that both GIS and existing metadata are present
        custom_data_after = root_layer.customLayerData
        
        # Check that GIS metadata was written
        assert "gis:dateOfCreation" in custom_data_after
        assert "gis:mapCRS" in custom_data_after
        assert "gis:pipelineParams" in custom_data_after
        assert "gis:version" in custom_data_after
        assert custom_data_after["gis:dateOfCreation"] == "2024-01-01T12:00:00Z"
        assert custom_data_after["gis:mapCRS"] == "EPSG:4326"
        assert custom_data_after["gis:pipelineParams"] == "citygml2aodt input.gml --epsg_in 4326 --epsg_out 32654"
        assert custom_data_after["gis:version"] == "3.0"
        
        # Check that existing non-GIS metadata was preserved
        assert "cameraSettings" in custom_data_after
        assert "audioSettings" in custom_data_after
        assert "renderSettings" in custom_data_after
        assert "userCustomField" in custom_data_after
        assert "projectVersion" in custom_data_after
        
        # Verify the values are unchanged
        assert custom_data_after["userCustomField"] == "important_user_data"
        assert custom_data_after["projectVersion"] == "2.1.0"
        assert custom_data_after["cameraSettings"]["position"] == [500, 500, 500]
        assert custom_data_after["audioSettings"]["dopplerScale"] == 1.0
        assert custom_data_after["renderSettings"]["samples"] == 256
        
        # Test overwriting GIS metadata while preserving non-GIS metadata
        updated_gis_metadata = {
            "gis:dateOfCreation": "2024-02-01T12:00:00Z",
            "gis:mapCRS": "EPSG:3857",  # Changed CRS
            "gis:version": "4.0"  # Updated version
            # Note: not including gis:pipelineParams to test partial updates
        }
        
        result = metadata_writer.write_to_stage_root_layer(temp_stage, updated_gis_metadata)
        assert result == True
        
        custom_data_final = root_layer.customLayerData
        
        # Check updated GIS metadata
        assert custom_data_final["gis:dateOfCreation"] == "2024-02-01T12:00:00Z"
        assert custom_data_final["gis:mapCRS"] == "EPSG:3857"
        assert custom_data_final["gis:version"] == "4.0"
        
        # Check that non-GIS metadata is still preserved
        assert custom_data_final["userCustomField"] == "important_user_data"
        assert custom_data_final["cameraSettings"]["position"] == [500, 500, 500]
