# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the headless simulation entrypoint."""

from dataclasses import dataclass
import logging
from types import SimpleNamespace
from typing import Callable

import pytest

from aodt.sim import sim_headless
from aodt.sim.sim_context_builder import ConfigContainerNonSim
from aodt.utils.return_wrapper import Failure, Success


UploadResult = Success[object | None] | Failure


@dataclass
class FetchSimContextUploadTestCase:
    """Test case for sim config YAML upload wiring."""

    name: str
    upload_result: UploadResult
    expected_calls: tuple[str, ...]
    expected_ret: int
    expect_container: bool
    expected_error_log: str | None


TEST_CASES_FETCH_SIM_CONTEXT_UPLOAD = [
    FetchSimContextUploadTestCase(
        name="upload_runs_after_parse_before_cache",
        upload_result=Success(object()),
        expected_calls=("parse", "upload", "cache", "build_prim", "build_sim_objects"),
        expected_ret=0,
        expect_container=True,
        expected_error_log=None,
    ),
    FetchSimContextUploadTestCase(
        name="upload_failure_is_fatal",
        upload_result=Failure(-1),
        expected_calls=("parse", "upload"),
        expected_ret=-1,
        expect_container=False,
        expected_error_log="Failed to upload sim config YAML sidecars to S3",
    ),
    FetchSimContextUploadTestCase(
        name="upload_success_none_continues",
        upload_result=Success(None),
        expected_calls=("parse", "upload", "cache", "build_prim", "build_sim_objects"),
        expected_ret=0,
        expect_container=True,
        expected_error_log=None,
    ),
]


def _patch_upload(
    monkeypatch: pytest.MonkeyPatch,
    upload_func: Callable[[str, object], UploadResult],
) -> None:
    """Patch the upload helper once sim_headless exposes it."""
    assert hasattr(sim_headless, "upload_sim_config_yaml_to_s3")
    monkeypatch.setattr(sim_headless, "upload_sim_config_yaml_to_s3", upload_func)


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_FETCH_SIM_CONTEXT_UPLOAD,
    ids=[tc.name for tc in TEST_CASES_FETCH_SIM_CONTEXT_UPLOAD],
)
def test_fetch_sim_context_upload_wiring(
    test_case: FetchSimContextUploadTestCase,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Upload the original YAML after parsing and before S3 cache rewrites."""
    yaml_str = "sim:\n  Scenario: {}\n"
    db_cfg = object()
    sim_config = SimpleNamespace(db=db_cfg, cal=None)
    prim_container = SimpleNamespace(
        world_prim=SimpleNamespace(coordinate_transformer=object())
    )
    sim_obj_container = object()
    calls: list[str] = []
    upload_args: list[tuple[str, object]] = []

    def fake_parse(received_yaml_str: str) -> Success[object]:
        calls.append("parse")
        assert received_yaml_str == yaml_str
        return Success(sim_config)

    def fake_upload(
        received_yaml_str: str, received_sim_config: object
    ) -> UploadResult:
        calls.append("upload")
        upload_args.append((received_yaml_str, received_sim_config))
        return test_case.upload_result

    def fake_cache(received_sim_config: object) -> Success[None]:
        calls.append("cache")
        assert received_sim_config is sim_config
        return Success(None)

    def fake_build_prim(received_sim_config: object) -> Success[object]:
        calls.append("build_prim")
        assert received_sim_config is sim_config
        return Success(prim_container)

    def fake_build_sim_objects(
        received_prim_container: object,
        received_cfg_non_sim: ConfigContainerNonSim,
    ) -> Success[object]:
        calls.append("build_sim_objects")
        assert received_prim_container is prim_container
        assert received_cfg_non_sim.db_cfg is db_cfg
        assert received_cfg_non_sim.cal_cfg is None
        return Success(sim_obj_container)

    monkeypatch.setattr(sim_headless, "parse_yaml_to_sim_config_container", fake_parse)
    _patch_upload(monkeypatch, fake_upload)
    monkeypatch.setattr(sim_headless, "cache_from_s3", fake_cache)
    monkeypatch.setattr(sim_headless, "build_prim_container", fake_build_prim)
    monkeypatch.setattr(
        sim_headless, "build_sim_objects_container", fake_build_sim_objects
    )

    with caplog.at_level(logging.ERROR):
        result_container, ret = sim_headless.fetch_sim_context_from_configs(yaml_str)

    assert calls == list(test_case.expected_calls)
    assert upload_args == [(yaml_str, sim_config)]
    assert ret == test_case.expected_ret
    if test_case.expect_container:
        assert result_container is sim_obj_container
    else:
        assert result_container is None
    if test_case.expected_error_log:
        assert test_case.expected_error_log in caplog.text
    else:
        assert "Failed to upload sim config YAML sidecars to S3" not in caplog.text
