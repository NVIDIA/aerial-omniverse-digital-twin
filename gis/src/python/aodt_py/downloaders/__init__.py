# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Downloaders for external data (OSM, Terrarium, etc.)."""

from .base import Downloader
from .overpass import OverpassDownloader

__all__ = ["Downloader", "OverpassDownloader"]
