# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AODT mobility module including python bindings."""

try:
    # First try absolute import (for when using PYTHONPATH)
    from _mobility import *  # noqa: F403, F401
except ImportError:
    # Fall back to relative import (for installed version)
    from ._mobility import *  # noqa: F403, F401
