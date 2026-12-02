# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for map_generator -- adapter between request model and job runners."""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from aodt_py.sim_ctrl_interface.map_generator import generate_usd_map
from aodt_py.sim_ctrl_interface.models import (
    GisPrepareMapRequest,
    GMLTask,
    OSMTask,
    S3UploadConfig,
    TaskType,
    TerraformConfig,
)


def _make_osm_request(**osm_overrides) -> GisPrepareMapRequest:
    osm_kwargs = dict(
        coords=(139.740, 35.660, 139.750, 35.670),
        include_elevation=True,
    )
    osm_kwargs.update(osm_overrides)
    return GisPrepareMapRequest(
        task_type=TaskType.OSM,
        s3_config=S3UploadConfig(bucket="b", folder_key="k"),
        request_id="test-001",
        osm_task=OSMTask(**osm_kwargs),
    )


class TestGenerateUsdMap:
    @patch("aodt_py.sim_ctrl_interface.map_generator.run_osm_job")
    def test_temporal_defaults_to_glb_draco_and_gzip(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        generate_usd_map(_make_osm_request(), tmp_path / "out.usd")

        cfg = mock_run.call_args.args[0]
        assert cfg["cesium3dtiles_b3dm"] is False
        assert cfg["cesium3dtiles_draco"] is True
        assert cfg["cesium3dtiles_gzip"] is True
        assert cfg["vegetation_source"] == "procedural"
        # None (auto) is dropped so the job runner applies its own default.
        assert "ground_source" not in cfg

    @patch("aodt_py.sim_ctrl_interface.map_generator.run_osm_job")
    def test_disable_mobility_defaults_true(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        generate_usd_map(_make_osm_request(), tmp_path / "out")

        cfg = mock_run.call_args.args[0]
        assert cfg["disable_mobility"] is True

    @patch("aodt_py.sim_ctrl_interface.map_generator.run_osm_job")
    def test_disable_mobility_false_is_forwarded(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        generate_usd_map(
            _make_osm_request(disable_mobility=False), tmp_path / "out"
        )

        cfg = mock_run.call_args.args[0]
        assert cfg["disable_mobility"] is False

    @patch("aodt_py.sim_ctrl_interface.map_generator.run_osm_job")
    def test_temporal_dir_layout_defaults_tiledusd_mode(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        """--dir Temporal path enables tiled-usd and must supply tiling params."""
        generate_usd_map(_make_osm_request(), tmp_path / "out")

        cfg = mock_run.call_args.args[0]
        assert "tiled-usd" in cfg["export_formats"]
        assert cfg["tiledusd_mode"] == "num_tiles"
        assert cfg["tiledusd_num_tiles"] == 1
        assert cfg["tiledusd_output"].endswith(os.path.join("sim", "master.usd"))

    @patch("aodt_py.sim_ctrl_interface.map_generator.run_osm_job")
    def test_value_error_from_job_propagates_as_value_error(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        """ValueError from job runner should NOT be wrapped as RuntimeError."""
        mock_run.side_effect = ValueError("Invalid EPSG code")

        with pytest.raises(ValueError, match="Invalid EPSG code"):
            generate_usd_map(_make_osm_request(), tmp_path / "out.usd")

    @patch("aodt_py.sim_ctrl_interface.map_generator.run_osm_job")
    def test_other_exception_wrapped_as_runtime_error(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        """Non-ValueError exceptions should be wrapped as RuntimeError."""
        mock_run.side_effect = OSError("disk full")

        with pytest.raises(RuntimeError, match="USD generation failed"):
            generate_usd_map(_make_osm_request(), tmp_path / "out.usd")

    @patch("aodt_py.sim_ctrl_interface.map_generator.run_osm_job")
    def test_no_terraform_config_means_no_terraform_keys_in_job_config(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        generate_usd_map(_make_osm_request(), tmp_path / "out.usd")

        cfg = mock_run.call_args.args[0]
        assert "terraform_config" not in cfg
        for key in (
            "terraform", "pad_radius", "pre_smooth_iters",
            "terraform_smooth_iters", "building_base_method",
            "adaptive_bands",
        ):
            assert key not in cfg

    @patch("aodt_py.sim_ctrl_interface.map_generator.run_osm_job")
    def test_terraform_config_is_flattened_into_job_config(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        tf = TerraformConfig(
            terraform=True,
            pad_radius=12.0,
            terraform_smooth_iters=16,
            building_base_method="average",
            adaptive_bands=True,
            near_radius=2.5,
        )
        generate_usd_map(_make_osm_request(terraform_config=tf), tmp_path / "out.usd")

        cfg = mock_run.call_args.args[0]
        assert "terraform_config" not in cfg
        assert cfg["terraform"] is True
        assert cfg["pad_radius"] == 12.0
        assert cfg["terraform_smooth_iters"] == 16
        assert cfg["building_base_method"] == "average"
        assert cfg["adaptive_bands"] is True
        assert cfg["near_radius"] == 2.5
        assert cfg["pre_smooth_iters"] == 2
        assert cfg["terraform_smooth"] is True
        assert cfg["far_tessellation_threshold"] == 100.0

    def test_terraform_config_rejects_invalid_building_base_method(self) -> None:
        with pytest.raises(ValueError, match="Invalid building_base_method"):
            TerraformConfig(building_base_method="median")

    @patch("aodt_py.sim_ctrl_interface.map_generator.run_osm_job")
    def test_terrain_clip_margin_omitted_when_unset(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        generate_usd_map(_make_osm_request(), tmp_path / "out.usd")

        cfg = mock_run.call_args.args[0]
        assert "terrain_clip_margin" not in cfg

    @patch("aodt_py.sim_ctrl_interface.map_generator.run_osm_job")
    def test_terrain_clip_margin_passed_to_osm_job(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        generate_usd_map(
            _make_osm_request(terrain_clip_margin=150.0), tmp_path / "out.usd"
        )

        cfg = mock_run.call_args.args[0]
        assert cfg["terrain_clip_margin"] == 150.0

    @patch("aodt_py.sim_ctrl_interface.map_generator.run_gml_job")
    def test_terrain_clip_margin_passed_to_gml_job(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        request = GisPrepareMapRequest(
            task_type=TaskType.GML,
            s3_config=S3UploadConfig(bucket="b", folder_key="k"),
            request_id="test-gml-001",
            gml_task=GMLTask(
                input_files=["/data/a.gml"],
                epsg_in="4326",
                include_elevation=True,
                terrain_clip_margin=175.0,
            ),
        )
        generate_usd_map(request, tmp_path / "out.usd")

        cfg = mock_run.call_args.args[0]
        assert cfg["terrain_clip_margin"] == 175.0

    def test_rejects_invalid_coords_before_job(self, tmp_path: Path) -> None:
        with patch(
            "aodt_py.sim_ctrl_interface.map_generator.run_osm_job"
        ) as mock_run:
            with pytest.raises(ValueError, match="Job config validation failed"):
                generate_usd_map(
                    _make_osm_request(coords=(200.0, 95.0, 190.0, 96.0)),
                    tmp_path / "out",
                )
            mock_run.assert_not_called()

    def test_rejects_negative_vegetation_density_before_job(
        self, tmp_path: Path
    ) -> None:
        with patch(
            "aodt_py.sim_ctrl_interface.map_generator.run_osm_job"
        ) as mock_run:
            with pytest.raises(ValueError, match="vegetation_density"):
                generate_usd_map(
                    _make_osm_request(vegetation_density=-1.0),
                    tmp_path / "out",
                )
            mock_run.assert_not_called()
