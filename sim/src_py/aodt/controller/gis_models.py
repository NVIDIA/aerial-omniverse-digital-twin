# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dataclasses for GIS workflow inputs/outputs.

All classes must be JSON-serializable (Temporal requirement).
In the future, we will move these models to a standalone repo.
"""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple
from omegaconf import MISSING


class TaskType(str, Enum):
    """Supported map generation task types."""

    OSM = "osm"
    GML = "gml"


@dataclass(kw_only=True)
class TerraformConfig:  # pylint: disable=too-many-instance-attributes
    """Mirrors HARMONIZE_PARAMS in the GIS pipeline. Defaults are owned by the client."""

    terraform: bool = MISSING
    pad_radius: float = MISSING
    pre_tessellation_length: float = MISSING
    pre_smooth_terrain: bool = MISSING
    pre_smooth_iters: int = MISSING
    pre_smooth_lambda: float = MISSING
    terraform_smooth: bool = MISSING
    terraform_smooth_iters: int = MISSING
    terraform_smooth_lambda: float = MISSING
    terraform_smooth_radius: float = MISSING
    building_base_method: str = MISSING
    base_merge_distance: float = MISSING
    base_influence_radius: float = MISSING
    base_influence_sigma: float = MISSING
    base_smooth_iters: int = MISSING
    adaptive_bands: bool = MISSING
    near_radius: float = MISSING
    near_tessellation_threshold: float = MISSING
    far_tessellation_threshold: float = MISSING

    def __post_init__(self) -> None:
        """Validate the building base method."""
        valid = ("min", "max", "average", "top10", "bottom10")
        if (
            self.building_base_method is not MISSING
            and self.building_base_method not in valid
        ):
            raise ValueError(
                f"Invalid building_base_method: {self.building_base_method!r}. "
                f"Valid options: {valid}"
            )


@dataclass(kw_only=True)
class BaseTask:  # pylint: disable=too-many-instance-attributes
    """Supported export types."""

    ground_source: Optional[str] = MISSING
    vegetation_source: str = MISSING
    vegetation_density: float = MISSING
    vegetation_scale_min: float = MISSING
    vegetation_scale_max: float = MISSING
    cesium3dtiles_b3dm: bool = MISSING
    cesium3dtiles_draco: bool = MISSING
    cesium3dtiles_gzip: bool = MISSING
    cesium3dtiles_chunk_size: Optional[int] = MISSING
    cesium3dtiles_veg_instanced: bool = MISSING
    rough: bool = MISSING
    include_elevation: bool = MISSING
    disable_interiors: bool = MISSING
    # optional so proto3 unset ≠ False (False would opt in to mobility).
    disable_mobility: bool = MISSING
    terrain_clip_margin: Optional[float] = None
    terraform_config: Optional[TerraformConfig] = None

    def __post_init__(self) -> None:
        """Validate the base task."""
        valid_ground_srcs = ["gml", "geotiff", "terrarium", "srtm"]
        if (
            self.ground_source is not MISSING
            and self.ground_source is not None
            and self.ground_source not in valid_ground_srcs
        ):
            raise ValueError(
                f"Invalid ground_source: {self.ground_source}. "
                f"Valid sources: {valid_ground_srcs} or None"
            )
        if self.terrain_clip_margin is not None and self.terrain_clip_margin < 0:
            raise ValueError(
                f"terrain_clip_margin must be non-negative, "
                f"got {self.terrain_clip_margin}"
            )


@dataclass(kw_only=True)
class OSMTask(BaseTask):
    """Task to generate a USD map from OSM data."""

    coords: Tuple[float, float, float, float] = (
        MISSING  # (min_lon, min_lat, max_lon, max_lat)
    )


@dataclass(kw_only=True)
class GMLTask(BaseTask):
    """Task to generate a USD map from GML data."""

    input_files: List[str] = MISSING
    epsg_in: str = MISSING
    epsg_out: Optional[str] = MISSING


@dataclass(kw_only=True)
class GisRequestS3Config:
    """S3 target configuration for file uploads."""

    bucket: str = MISSING
    folder_key: str = MISSING  # s3://bucket/folder_key, /sim and /viz as subfolders
    endpoint_url: str = MISSING
    region: str = MISSING
    access_key: Optional[str] = MISSING
    secret_key: Optional[str] = MISSING
    provider: str = (
        MISSING  # not used by the GIS workflow; kept for client-side compatibility
    )

    def __post_init__(self) -> None:
        """Validate the S3 configuration."""
        if self.endpoint_url is MISSING:
            return

        if self.endpoint_url and not self.endpoint_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError(
                f"endpoint_url must be an HTTP(S) URL, got: {self.endpoint_url}"
            )

    @property
    def s3_url(self) -> str:
        """Return the S3 URL for the bucket and folder key."""
        return f"s3://{self.bucket}/{self.folder_key}"


@dataclass(kw_only=True)
class GisPrepareMapRequest:
    """Task to prepare a map from OSM or GML data."""

    task_type: TaskType = MISSING
    s3_config: GisRequestS3Config = MISSING
    request_id: str = "unknown"
    osm_task: Optional[OSMTask] = None
    gml_task: Optional[GMLTask] = None


@dataclass(kw_only=True)
class GISResult:
    """Output from the GIS workflow. Returned as Temporal workflow result."""

    s3_url: str
    request_id: str
    success: bool
    message: str
