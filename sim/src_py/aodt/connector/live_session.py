# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local filesystem replacements for Omniverse live session functions."""

import logging
import os
from typing import Optional, Tuple

from pxr import Usd


def check_file_exists(path: str) -> bool:
    """Check if a file exists at the given local path."""
    return os.path.isfile(path)


def open_scene_and_live_session(
    scene_url: str,
    live_session_name: str,  # pylint: disable=unused-argument
) -> Tuple[Optional[Usd.Stage], int]:
    """Open a USD stage from a local file path.

    The live_session_name parameter is ignored; live sessions are no longer
    supported without an Omniverse server.
    """
    try:
        stage = Usd.Stage.Open(scene_url)
        if stage is None:
            logging.error(f"Failed to open USD stage: {scene_url}")
            return None, -1
        return stage, 0
    except Exception as e:  # pylint: disable=broad-except
        logging.error(f"Exception opening USD stage '{scene_url}': {e}")
        return None, -1
