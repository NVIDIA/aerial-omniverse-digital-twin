# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dataclasses for GIS workflow inputs/outputs.

All classes must be JSON-serializable (Temporal requirement).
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
    """Mirrors HARMONIZE_PARAMS in aodt_py.jobs.common."""

    terraform: bool = False
    pad_radius: float = 8.0
    pre_tessellation_length: float = 4.0
    pre_smooth_terrain: bool = True
    pre_smooth_iters: int = 2
    pre_smooth_lambda: float = 0.5
    terraform_smooth: bool = True
    terraform_smooth_iters: int = 8
    terraform_smooth_lambda: float = 0.6
    terraform_smooth_radius: float = 0.0
    building_base_method: str = "max"
    base_merge_distance: float = 175.0
    base_influence_radius: float = 140.0
    base_influence_sigma: float = 80.0
    base_smooth_iters: int = 1
    adaptive_bands: bool = False
    near_radius: float = 1.5
    near_tessellation_threshold: float = 5.0
    far_tessellation_threshold: float = 100.0
    ground_buildings: Optional[str] = None

    def __post_init__(self) -> None:
        valid = ("min", "max", "average", "top10", "bottom10")
        if self.building_base_method not in valid:
            raise ValueError(
                f"Invalid building_base_method: {self.building_base_method!r}. "
                f"Valid options: {valid}"
            )
        valid_ground = ("auto", "always", "never")
        if self.ground_buildings is not None and self.ground_buildings not in valid_ground:
            raise ValueError(
                f"Invalid ground_buildings: {self.ground_buildings!r}. "
                f"Valid options: {valid_ground}"
            )


@dataclass(kw_only=True)
class BaseTask:
    """Shared parameters for all worker tasks.

    ``ground_source`` is a DEM provider override; ``None`` (default) lets the
    job choose (OSM: terrarium; GML: TINRelief, terrarium fallback). It is
    only consulted when ``include_elevation`` is true. Mirrored by
    ``BaseTaskConfig`` in client/src/client.h.
    """
    ground_source: str | None = None
    vegetation_source: str = "procedural"
    vegetation_density: float = 50.0
    vegetation_scale_min: float = 0.8
    vegetation_scale_max: float = 1.2
    cesium3dtiles_b3dm: bool = False
    cesium3dtiles_draco: bool = True
    cesium3dtiles_gzip: bool = True
    cesium3dtiles_chunk_size: int | None = None
    cesium3dtiles_veg_instanced: bool = True
    rough: bool = True
    include_elevation: bool = MISSING
    disable_interiors: bool = False
    disable_mobility: bool = True
    terrain_clip_margin: float | None = None
    terraform_config: Optional[TerraformConfig] = None

    def __post_init__(self) -> None:
        valid_ground_srcs = ["gml", "geotiff", "terrarium", "srtm"]
        if self.ground_source and self.ground_source not in valid_ground_srcs:
            raise ValueError(
                f"Invalid ground_source: {self.ground_source}. "
                f"Valid sources: {valid_ground_srcs} or None")
        if self.terrain_clip_margin is not None and self.terrain_clip_margin < 0:
            raise ValueError(
                f"terrain_clip_margin must be non-negative, "
                f"got {self.terrain_clip_margin}"
            )


@dataclass(kw_only=True)
class OSMTask(BaseTask):
    """Task to generate a USD map from OSM data."""
    coords: Tuple[float, float, float, float] = MISSING  # (min_lon, min_lat, max_lon, max_lat)


@dataclass(kw_only=True)
class GMLTask(BaseTask):
    """Task to generate a USD map from GML data."""
    input_files: List[str] = MISSING
    epsg_in: str | None = None
    epsg_out: str | None = None


@dataclass(kw_only=True)
class S3UploadConfig:
    """S3 target configuration for file uploads."""
    bucket: str = MISSING
    folder_key: str = MISSING # results in s3://bucket/folder_key, under which we have folders /sim and /viz
    endpoint_url: str = ""
    region: str = "us-east-1"
    access_key: str | None = None
    secret_key: str | None = None
    provider: str = ""  # not used by the GIS workflow; kept for client-side compatibility

    def __post_init__(self) -> None:
        if self.endpoint_url and not self.endpoint_url.startswith(("http://", "https://")):
            raise ValueError(f"endpoint_url must be an HTTP(S) URL, got: {self.endpoint_url}")

    @property
    def s3_url(self) -> str:
        """Return the ``s3://bucket/folder_key`` URL for this upload target."""
        return f"s3://{self.bucket}/{self.folder_key}"


@dataclass(kw_only=True)
class GisPrepareMapRequest:
    """Task to prepare a map from OSM or GML data."""
    task_type: TaskType = MISSING
    s3_config: S3UploadConfig = MISSING
    request_id: str = "unknown"
    osm_task: OSMTask | None = None
    gml_task: GMLTask | None = None


@dataclass(kw_only=True)
class GISResult:
    """Output from the GIS workflow. Returned as Temporal workflow result."""

    s3_url: str
    request_id: str
    success: bool
    message: str
