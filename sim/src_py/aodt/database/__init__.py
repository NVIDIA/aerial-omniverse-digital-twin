# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AODT emsolver module including python bindings."""

try:
    # First try absolute import (for when using PYTHONPATH)
    from _database import *  # noqa: F403, F401
except ImportError:
    try:
        # Fall back to relative import (for installed version)
        from ._database import *  # noqa: F403, F401
    except ImportError:
        # CUDA or compiled extension not available (e.g. CPU-only test environment).
        # Pure-Python submodules (parquet_config, etc.) remain importable.
        pass
