# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Calibration package entry points."""

import sys
from types import ModuleType as _ModuleType

# The extension links LibTorch and every export it registers is a torch object.
# The tensor conversion is only registered once python's ``torch`` has
# initialized, so it must import BEFORE the .so below.
import torch  # noqa: F401

try:
    import _calibration_emsolver
    from _calibration_emsolver import *  # noqa: F403, F401
except ImportError:
    from . import _calibration_emsolver  # pylint: disable=import-self
    from ._calibration_emsolver import *  # noqa: F403, F401

_calibration_emsolver: _ModuleType = _calibration_emsolver
# The .so is built as a top-level module; register it under its package-qualified
# name too so ``aodt.calibration._calibration_emsolver`` resolves at runtime. The
# public names are re-exported above, so ``from aodt.calibration import X`` is
# the import every seam module uses (same pattern as ``aodt.emsolver``).
sys.modules.setdefault(f"{__name__}._calibration_emsolver", _calibration_emsolver)

__all__ = ["_calibration_emsolver"]
