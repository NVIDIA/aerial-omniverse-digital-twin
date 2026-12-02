# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Converts calibration records into asim_em types.

The calibration core never names an asim_em type; this package does
that translation (fetcher prims, sim-config groups).
"""

from aodt.calibration.adapters.config import (
    to_cal_output_target,
    to_cal_targets,
    resolve_campaign_extent,
    to_cal_timeline,
)
from aodt.calibration.adapters.export import (
    to_s3_access,
)
from aodt.calibration.adapters.prims import (
    FetcherPrimContainer,
    prepare_prims_for_publish,
)
from aodt.calibration.adapters.output_upload import (
    upload_calibration_output_to_s3,
)
from aodt.calibration.adapters.scene import (
    SceneInputArgs,
    to_antenna_and_geometry_inputs,
    to_num_emitted_rays_in_thousands,
)

__all__ = [
    "FetcherPrimContainer",
    "SceneInputArgs",
    "upload_calibration_output_to_s3",
    "to_antenna_and_geometry_inputs",
    "to_cal_output_target",
    "to_cal_targets",
    "resolve_campaign_extent",
    "to_cal_timeline",
    "to_s3_access",
    "prepare_prims_for_publish",
    "to_num_emitted_rays_in_thousands",
]
