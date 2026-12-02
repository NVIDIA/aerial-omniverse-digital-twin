# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check dependency metadata and source archives without compiling the client."""

import email
import sysconfig
import tarfile
from pathlib import Path

import pytest

build = pytest.importorskip("scikit_build_core.build")
CLIENT = Path(__file__).resolve().parents[1]


def test_wheel_dependencies_follow_interpreter(tmp_path, monkeypatch):
    """Regular defaults include analysis; free-threaded defaults remain core-only."""
    monkeypatch.chdir(CLIENT)
    name = build.prepare_metadata_for_build_wheel(str(tmp_path))
    metadata = email.message_from_bytes((tmp_path / name / "METADATA").read_bytes())
    requirements = metadata.get_all("Requires-Dist", [])
    core = {"numpy", "pyyaml", "omegaconf"}
    analysis = {"pandas", "duckdb", "pyiceberg[pyarrow,s3fs]"}
    expected = core if sysconfig.get_config_var("Py_GIL_DISABLED") else core | analysis
    assert {item for item in requirements if ";" not in item} == expected
    assert {item for item in requirements if ";" in item} == {
        f'{item}; extra == "analysis"' for item in analysis
    }


def test_sdist_preserves_dynamic_dependencies(tmp_path, monkeypatch):
    """Source archives ship the provider and allow target-specific dependencies."""
    monkeypatch.chdir(CLIENT)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    name = build.build_sdist(str(tmp_path))
    with tarfile.open(tmp_path / name) as archive:
        names = archive.getnames()
        assert any(name.endswith("/_build_metadata.py") for name in names)
        info = next(name for name in names if name.endswith("/PKG-INFO"))
        metadata = email.message_from_bytes(archive.extractfile(info).read())
    assert "Requires-Dist" in metadata.get_all("Dynamic", [])
