# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AODT emsolver module including python bindings."""

try:
    # First try absolute import (for when using PYTHONPATH)
    from _emsolver import *  # noqa: F403, F401
except ImportError:
    # Fall back to relative import (for installed version)
    from ._emsolver import *  # noqa: F403, F401
