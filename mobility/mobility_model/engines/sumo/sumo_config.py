# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SUMO mobility configuration."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import os
from typing import Optional


@dataclass
class SumoTools:
    """Configuration for SUMO mobility."""

    # SUMO paths
    sumo_home: Path
    sumo_tools_path: Path
    osm_get: Path
    osm_build: Path
    random_trips: Path

    @classmethod
    def set(cls) -> SumoTools:
        """Create paths from environment variables."""
        sumo_home = os.environ.get("SUMO_HOME")
        if not sumo_home:
            raise ValueError("SUMO_HOME environment variable not set")

        sumo_home_path = Path(sumo_home)
        sumo_tools_path = sumo_home_path / "tools"

        return cls(
            sumo_home=sumo_home_path,
            sumo_tools_path=sumo_tools_path,
            osm_get=sumo_tools_path / "osmGet.py",
            osm_build=sumo_tools_path / "osmBuild.py",
            random_trips=sumo_tools_path / "randomTrips.py",
        )


@dataclass
class SumoMobilityJobPaths:  # pylint: disable=too-many-instance-attributes
    """Configuration for all file paths used in SUMO mobility modeling."""

    # SUMO config paths
    mobility_job_dir_path: Path
    sumo_net_file_path: Path
    osm_bbox_path: Path
    sumocfg_file_path: Path

    @classmethod
    def set(
        cls,
        mobility_job_dir_path: Optional[Path],
    ) -> SumoMobilityJobPaths:
        """Create paths from environment variables."""
        # Use provided mobility_result_dir or default to current working directory
        if mobility_job_dir_path is None:
            # Default to /tmp for transient job data that persists across runs
            mobility_job_dir_path = Path("/tmp/mobility_results")
        else:
            mobility_job_dir_path = Path(mobility_job_dir_path)
        mobility_job_dir_path.mkdir(parents=True, exist_ok=True)

        return cls(
            # SUMO config paths
            mobility_job_dir_path=mobility_job_dir_path,
            sumo_net_file_path=mobility_job_dir_path / "osm.net.xml",
            osm_bbox_path=mobility_job_dir_path / "osm_bbox.osm.xml",
            sumocfg_file_path=mobility_job_dir_path / "config.sumocfg",
        )
