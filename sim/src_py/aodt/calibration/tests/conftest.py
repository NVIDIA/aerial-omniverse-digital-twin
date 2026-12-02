# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Skip the calibration suite when the calibration core is the interface-only stub.

When only the interface is present, ``calibration_core`` is built as a stub:
every entry point raises
``RuntimeError("calibration core not built ...")``. The CMake
``test_calibration_pytest`` target already no-ops in that case, but the
generic ``aodt_wheel_test`` (``pytest --pyargs aodt``) collects this package
too, so the same decision has to live next to the tests themselves.
"""

from pathlib import Path

import pytest

from aodt.calibration import calibration_total_epochs  # type: ignore[attr-defined]

_HERE = Path(__file__).resolve().parent


def _core_is_stub() -> bool:
    try:
        calibration_total_epochs()
    except RuntimeError as exc:
        return "calibration core not built" in str(exc)
    return False


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark every test under this directory skipped when the core is the stub."""
    if not _core_is_stub():
        return
    skip = pytest.mark.skip(reason="calibration core not built")
    for item in items:
        if _HERE in item.path.resolve().parents:
            item.add_marker(skip)
