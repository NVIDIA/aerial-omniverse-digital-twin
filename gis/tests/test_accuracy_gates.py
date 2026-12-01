# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pytest gate over ``scripts/accuracy_checks.py``.

Runs the real-GML accuracy checks (which internally reuse USDs already
produced in the shared output dir) and asserts every recorded result passed.
The ``elev``-marked tests need a Terrarium download plus the EGM96 geoid
grid, so they only run in the container's full suite (``-m elev``).
"""

import os
import sys
import pathlib

import pytest

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)
_scripts = str(SCRIPT_DIR.parent / "scripts")
if _scripts not in sys.path:
    sys.path.insert(1, _scripts)

pytest.importorskip("pycitygml")
pytest.importorskip("pxr")
pytest.importorskip("pyproj")

import accuracy_checks as acc  # noqa: E402


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("accuracy")


@pytest.fixture(scope="module")
def tokyo_flat(out_dir):
    """The flat Tokyo USD shared by the non-elev checks (run_gml reuses it)."""
    return acc.run_gml(out_dir, "tokyo_flat", acc.TOKYO)


def _run_check(fn, out) -> None:
    n = len(acc.RESULTS)
    fn(out)
    new = acc.RESULTS[n:]
    assert new, "check recorded nothing"
    failures = [r for r in new if not r[1]]
    assert not failures, "\n".join(f"{n}: {d}" for n, _, d in failures)


def test_datum(out_dir, tokyo_flat):
    _run_check(acc.check_datum, out_dir)


# check_errors runs a GML job with Terrarium terrain (a download), so it
# belongs with the network-dependent checks, not the quick tier.
@pytest.mark.elev
def test_errors(out_dir):
    _run_check(acc.check_errors, out_dir)


class _ChildLaunched(Exception):
    pass


def test_errors_child_imports_this_aodt_py(out_dir, monkeypatch):
    """The check_errors child imports the aodt_py this process runs.

    Not whatever the inherited PYTHONPATH or the installed packages
    provide. No job runs: the child launch is intercepted.
    """
    import subprocess

    import aodt_py

    real_run = subprocess.run
    seen = {}

    def _intercept(cmd, env=None, **kwargs):
        seen["env"] = env
        raise _ChildLaunched

    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(acc.subprocess, "run", _intercept)
    with pytest.raises(_ChildLaunched):
        acc.check_errors(out_dir)
    monkeypatch.undo()

    r = real_run(
        [sys.executable, "-c", "import aodt_py; print(aodt_py.__file__)"],
        env=seen["env"], capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    got = pathlib.Path(r.stdout.strip()).resolve()
    assert got == pathlib.Path(aodt_py.__file__).resolve()


def test_grounding_flat(out_dir, tokyo_flat):
    _run_check(acc.check_grounding_flat, out_dir)


@pytest.mark.elev
def test_grounding_elev(out_dir):
    _run_check(acc.check_grounding_elev, out_dir)


@pytest.mark.elev
def test_vertical(out_dir):
    _run_check(acc.check_vertical, out_dir)
