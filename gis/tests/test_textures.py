# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import pathlib
import tempfile
import pytest
import shutil

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)
from aodt_py.jobs.gml import run as run_gml_job
from pxr import Usd


@pytest.fixture
def temp_output_path():
    """Fixture to provide a temporary output path for testing."""
    temp_dir = tempfile.mkdtemp()
    output_path = os.path.join(temp_dir, "test_textures_map.usd")
    
    yield output_path
    
    # Cleanup: remove texture-related files and assets folder
    stage_name = os.path.splitext(os.path.basename(output_path))[0]
    assets_folder = os.path.join(os.path.dirname(output_path), f"{stage_name}_assets")
    
    cleanup_files = [
        output_path,
        os.path.join(assets_folder, f"{stage_name}.textures.usdz")
    ]
    
    for file_path in cleanup_files:
        if os.path.exists(file_path):
            os.remove(file_path)
    
    # Remove assets folder
    if os.path.exists(assets_folder):
        shutil.rmtree(assets_folder, ignore_errors=True)
    
    # Remove temp directory
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_gml_job_creates_textured_usdz(temp_output_path):
    """Test that GML job creates both USD stage and textured USDZ file."""
    
    config = {
        "job": "gml",
        "input_files": [str(SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml")],
        "output": temp_output_path,
        "epsg_in": "6697",
        "epsg_out": "32654",
    }
    
    expected_usd_file = temp_output_path
    stage_name = os.path.splitext(os.path.basename(temp_output_path))[0]
    assets_folder = os.path.join(os.path.dirname(temp_output_path), f"{stage_name}_assets")
    expected_textures_usdz = os.path.join(assets_folder, f"{stage_name}.textures.usdz")
    
    run_gml_job(config)
    
    # Verify USD stage was created and is valid
    assert os.path.exists(expected_usd_file), f"USD stage not created at {expected_usd_file}"
    
    stage = Usd.Stage.Open(expected_usd_file)
    assert stage, "USD stage should be valid and openable"
    
    # Verify textured USDZ was created
    assert os.path.exists(expected_textures_usdz), f"Textured USDZ not created at {expected_textures_usdz}"
