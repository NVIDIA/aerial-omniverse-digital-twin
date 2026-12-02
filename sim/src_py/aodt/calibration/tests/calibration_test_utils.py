# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared calibration test fixtures."""

from types import SimpleNamespace
from typing import cast

from aodt.fetcher.node_prim import UEPrim

from aodt.calibration import CalOutputTarget  # type: ignore[attr-defined]
from aodt.database.parquet_config import ParquetExportConfig, S3Config
from aodt.calibration.models import SimConfigCalibration
from aodt.connector.omni_messages import StartSimResult
from aodt.fetcher.sim_config_parser import (
    AddNode,
    AddPanel,
    GPXConfig,
    Position,
    SimConfigContainer,
    SimConfigS3,
    UpdateAttrGroup,
)

# The run-relative path the export builder places on UEPrim, and the published
# src after adapters.prims prepends the run's folder key.
CALIBRATED_UE_GPX_RELATIVE = "Calibrated/UE_gpx/ue_1_trajectory.gpx"
CALIBRATED_UE_GPX_SRC = f"runs/calibration_e2e/{CALIBRATED_UE_GPX_RELATIVE}"


def make_submitted_config(
    *,
    include_asset_defaults: bool = False,
    include_runtime_updates: bool = False,
) -> SimConfigContainer:
    """Create a SimConfig fixture with concrete RU, UE, and Panel IDs."""
    cfg = SimConfigContainer()
    cfg.db.sim_id = "e2e_test"
    cfg.db.s3_config = SimConfigS3(
        bucket="aerial-data",
        endpoint_url="http://local-s3:9000",
        provider="s3compatible",
    )
    cfg.cal = SimConfigCalibration(
        output=CalOutputTarget(folder_key="runs/calibration_e2e")
    )
    if include_asset_defaults:
        cfg.sim.RUs.default = "test_data/assets/gnb.json"
        cfg.sim.UEs.default = "test_data/assets/ue.json"
        cfg.sim.Panels.default = "test_data/assets/panel.json"
        cfg.sim.Materials.default = "test_data/assets/materials.json"
        cfg.sim.VegetationMaterials.default = (
            "test_data/assets/vegetation_materials.json"
        )
    cfg.sim.RUs.add = [
        AddNode(id=1, position=Position(pos={"lat": 35.0, "lon": 139.0}))
    ]
    cfg.sim.UEs.add = [
        AddNode(
            id=1,
            gpx=GPXConfig(
                src="tests/s3_test_data/gpx/New_file_1.gpx",
                use_pathfinding=False,
            ),
        )
    ]
    cfg.sim.Panels.add = [
        AddPanel(id=1),
        AddPanel(id=3, panel_file="test_data/panels/test_siso_panel.csv"),
        AddPanel(id=4),
    ]
    if include_runtime_updates:
        cfg.sim.RUs.update = [
            UpdateAttrGroup(ids=[1], attributes={"aerial_gnb_mech_azimuth": 60.0})
        ]
        cfg.sim.UEs.update = [UpdateAttrGroup(ids=["*"], attributes={"height_m": 2.0})]
    cfg.sim.Panels.update = [
        UpdateAttrGroup(
            ids=[1],
            attributes={"antenna_names": ["infinitesimal_dipole"]},
        ),
        UpdateAttrGroup(
            ids=[4],
            attributes={"antenna_names": ["test_data/panels/test_ele.csv"]},
        ),
    ]
    return cfg


def make_calibrated_ue_prim() -> UEPrim:
    """Create a calibrated UE record with the expected S3 GPX output path."""
    return UEPrim(
        id=1,
        aerial_ue_panel_type=1,
        gpx_config=GPXConfig(src=CALIBRATED_UE_GPX_RELATIVE, use_pathfinding=False),
        aerial_ue_mech_tilt=10.0,
    )


def make_start_sim_result() -> StartSimResult:
    """Runtime panel names after parser/antenna loading."""
    return cast(
        StartSimResult,
        SimpleNamespace(
            panels=[
                SimpleNamespace(
                    name="panel_1",
                    antenna_names=["infinitesimal_dipole"],
                ),
                SimpleNamespace(
                    name="panel_3",
                    antenna_names=["test_siso_panel_1"],
                ),
                SimpleNamespace(name="panel_4", antenna_names=["test_ele"]),
            ],
            parquet_export_config=ParquetExportConfig(
                node_id="node1",
                s3_config=S3Config(
                    endpoint_url="http://local-s3:9000",
                    bucket="aerial-data",
                ),
            ),
        ),
    )
