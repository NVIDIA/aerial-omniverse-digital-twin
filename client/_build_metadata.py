# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select dependencies for the Python ABI used to build the client wheel."""

import sysconfig
from collections.abc import Mapping
from typing import Any


def dynamic_metadata(
    settings: Mapping[str, Any], project: Mapping[str, Any]
) -> dict[str, list[str]]:
    """Return runtime requirements for the build interpreter's ABI.

    Args:
        settings: Provider settings containing the core requirement strings.
        project: Project metadata containing the optional analysis requirements.

    Returns:
        A dependency metadata fragment with analysis enabled by default on
        interpreters built with the GIL.
    """
    dependencies = list(settings["core"])
    if not sysconfig.get_config_var("Py_GIL_DISABLED"):
        dependencies.extend(project["optional-dependencies"]["analysis"])
    return {"dependencies": dependencies}


def dynamic_wheel(settings: Mapping[str, Any]) -> dict[str, bool]:
    """Allow dependency metadata to change when a source archive builds a wheel.

    Args:
        settings: Provider settings supplied by the build backend.

    Returns:
        The dependency field marked as dependent on the wheel build environment.
    """
    return {"dependencies": True}
