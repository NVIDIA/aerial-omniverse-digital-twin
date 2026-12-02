# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for calibration panel helper functions."""

import copy
import logging
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable, Optional, cast

import pytest

from aodt.calibration.adapters.helper_panel import (
    PPSrc,
    PanelInverseMaps,
    PanelMergeHints,
    PanelPatternInSimCfg,
    build_panel_inverse_maps,
    build_panel_merge_hints,
    restore_panel_prim_antenna_names,
)
from aodt.connector.omni_messages import StartSimResult
from aodt.fetcher.antenna_prim import PanelPrim
from aodt.fetcher.sim_config_parser import AddPanel, SimConfigContainer, UpdateAttrGroup
from aodt.utils.return_wrapper import Failure, Success


def _make_maps(
    pattern_ssr_to_src: Optional[dict[str, str]] = None,
    pattern_src_to_type: Optional[dict[str, PPSrc]] = None,
    pattern_by_panel_id: Optional[dict[int, PanelPatternInSimCfg]] = None,
) -> PanelInverseMaps:
    return PanelInverseMaps(
        pattern_ssr_to_src=pattern_ssr_to_src or {},
        pattern_src_to_type=pattern_src_to_type or {},
        pattern_by_panel_id=pattern_by_panel_id
        or {
            1: PanelPatternInSimCfg(pattern_type=PPSrc.DEFAULT_ASSET),
        },
    )


@dataclass(frozen=True)
class RestorePanelNamesSuccessTestCase:
    """One successful in-place panel antenna name restoration case."""

    name: str
    panel_prims: dict[int, PanelPrim]
    maps: PanelInverseMaps
    expected_names_by_id: dict[int, list[str]]


TEST_CASES_RESTORE_PANEL_NAMES_SUCCESS = [
    RestorePanelNamesSuccessTestCase(
        name="builtin_only_new_panel_passthrough",
        panel_prims={9: PanelPrim(id=9, antenna_names=["isotropic"])},
        maps=_make_maps(),
        expected_names_by_id={9: ["isotropic"]},
    ),
    RestorePanelNamesSuccessTestCase(
        name="element_file_rewrites_runtime_name",
        panel_prims={10: PanelPrim(id=10, antenna_names=["test_ele"])},
        maps=_make_maps(
            pattern_ssr_to_src={"test_ele": "test_data/panels/test_ele.csv"},
            pattern_src_to_type={
                "test_data/panels/test_ele.csv": PPSrc.ELEMENT_FILE_OR_BUILTIN
            },
        ),
        expected_names_by_id={10: ["test_data/panels/test_ele.csv"]},
    ),
    RestorePanelNamesSuccessTestCase(
        name="panel_file_rewrites_runtime_name",
        panel_prims={11: PanelPrim(id=11, antenna_names=["test_siso_panel_1"])},
        maps=_make_maps(
            pattern_ssr_to_src={
                "test_siso_panel_1": "test_data/panels/test_siso_panel.csv"
            },
            pattern_src_to_type={
                "test_data/panels/test_siso_panel.csv": PPSrc.PANEL_FILE
            },
        ),
        expected_names_by_id={11: ["test_data/panels/test_siso_panel.csv"]},
    ),
    RestorePanelNamesSuccessTestCase(
        name="mixed_builtin_and_element_preserves_order",
        panel_prims={
            12: PanelPrim(id=12, antenna_names=["test_ele", "isotropic", "test_ele"]),
        },
        maps=_make_maps(
            pattern_ssr_to_src={"test_ele": "test_data/panels/test_ele.csv"},
            pattern_src_to_type={
                "test_data/panels/test_ele.csv": PPSrc.ELEMENT_FILE_OR_BUILTIN
            },
        ),
        expected_names_by_id={
            12: [
                "test_data/panels/test_ele.csv",
                "isotropic",
                "test_data/panels/test_ele.csv",
            ],
        },
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_RESTORE_PANEL_NAMES_SUCCESS,
    ids=[tc.name for tc in TEST_CASES_RESTORE_PANEL_NAMES_SUCCESS],
)
def test_restore_panel_prim_antenna_names_success(
    test_case: RestorePanelNamesSuccessTestCase,
) -> None:
    """Panel antenna names are restored by mutating input prims in place."""
    result = restore_panel_prim_antenna_names(test_case.panel_prims, test_case.maps)

    assert isinstance(result, Success)
    assert result.value is None
    assert {
        panel_id: prim.antenna_names for panel_id, prim in test_case.panel_prims.items()
    } == test_case.expected_names_by_id


@dataclass(frozen=True)
class RestorePanelNamesFailureTestCase:
    """One failing panel antenna name restoration case."""

    name: str
    panel_prims: dict[int, PanelPrim]
    maps: PanelInverseMaps
    assert_log: Callable[[str], None]


def _assert_unknown_pattern_log(log_text: str) -> None:
    assert "bogus_pattern" in log_text
    assert "mystery_pattern" in log_text
    assert "(9, 'bogus_pattern')" in log_text
    assert "(10, 'mystery_pattern')" in log_text


def _assert_existing_panel_id_log(log_text: str) -> None:
    assert "[1]" in log_text
    assert "submitted SimConfig" in log_text


TEST_CASES_RESTORE_PANEL_NAMES_FAILURE = [
    RestorePanelNamesFailureTestCase(
        name="unknown_non_builtin_names_fail_together",
        panel_prims={
            9: PanelPrim(id=9, antenna_names=["known_runtime", "bogus_pattern"]),
            10: PanelPrim(id=10, antenna_names=["mystery_pattern"]),
        },
        maps=_make_maps(
            pattern_ssr_to_src={"known_runtime": "test_data/panels/test_ele.csv"},
            pattern_src_to_type={
                "test_data/panels/test_ele.csv": PPSrc.ELEMENT_FILE_OR_BUILTIN
            },
        ),
        assert_log=_assert_unknown_pattern_log,
    ),
    RestorePanelNamesFailureTestCase(
        name="existing_submitted_panel_id_fails",
        panel_prims={1: PanelPrim(id=1, antenna_names=["isotropic"])},
        maps=_make_maps(),
        assert_log=_assert_existing_panel_id_log,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_RESTORE_PANEL_NAMES_FAILURE,
    ids=[tc.name for tc in TEST_CASES_RESTORE_PANEL_NAMES_FAILURE],
)
def test_restore_panel_prim_antenna_names_failures(
    test_case: RestorePanelNamesFailureTestCase,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Invalid panel restoration inputs fail and leave input prims untouched."""
    input_snapshot = copy.deepcopy(test_case.panel_prims)

    with caplog.at_level(logging.ERROR):
        result = restore_panel_prim_antenna_names(test_case.panel_prims, test_case.maps)

    assert isinstance(result, Failure)
    assert test_case.panel_prims == input_snapshot
    test_case.assert_log(" ".join(rec.getMessage() for rec in caplog.records))


@dataclass(frozen=True)
class PanelMergeHintsSuccessTestCase:
    """One successful new-panel merge-hint case."""

    name: str
    panel_prims: dict[int, PanelPrim]
    maps: PanelInverseMaps
    expected_hints: PanelMergeHints


TEST_CASES_PANEL_MERGE_HINTS_SUCCESS = [
    PanelMergeHintsSuccessTestCase(
        name="builtin_only_has_no_hints",
        panel_prims={9: PanelPrim(id=9, antenna_names=["isotropic"])},
        maps=_make_maps(),
        expected_hints=PanelMergeHints(
            panel_excluded_fields_by_id={},
            panel_file_by_panel_id={},
        ),
    ),
    PanelMergeHintsSuccessTestCase(
        name="element_file_has_no_panel_file_hint",
        panel_prims={
            10: PanelPrim(id=10, antenna_names=["test_data/panels/test_ele.csv"])
        },
        maps=_make_maps(
            pattern_src_to_type={
                "test_data/panels/test_ele.csv": PPSrc.ELEMENT_FILE_OR_BUILTIN
            },
        ),
        expected_hints=PanelMergeHints(
            panel_excluded_fields_by_id={},
            panel_file_by_panel_id={},
        ),
    ),
    PanelMergeHintsSuccessTestCase(
        name="panel_file_excludes_antenna_names_and_sets_panel_file",
        panel_prims={
            11: PanelPrim(id=11, antenna_names=["test_data/panels/test_siso_panel.csv"])
        },
        maps=_make_maps(
            pattern_src_to_type={
                "test_data/panels/test_siso_panel.csv": PPSrc.PANEL_FILE
            },
        ),
        expected_hints=PanelMergeHints(
            panel_excluded_fields_by_id={11: frozenset({"antenna_names"})},
            panel_file_by_panel_id={11: "test_data/panels/test_siso_panel.csv"},
        ),
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_PANEL_MERGE_HINTS_SUCCESS,
    ids=[tc.name for tc in TEST_CASES_PANEL_MERGE_HINTS_SUCCESS],
)
def test_build_panel_merge_hints_success(
    test_case: PanelMergeHintsSuccessTestCase,
) -> None:
    """Merge hints describe only output-specific new-panel information."""
    result = build_panel_merge_hints(test_case.panel_prims, test_case.maps)

    match result:
        case Success(value=hints):
            pass
        case other:
            pytest.fail(f"expected Success, got {other}")
    assert hints == test_case.expected_hints


@dataclass(frozen=True)
class PanelMergeHintsFailureTestCase:
    """One invalid new-panel merge-hint case."""

    name: str
    panel_prims: dict[int, PanelPrim]
    maps: PanelInverseMaps
    expected_log_fragments: tuple[str, ...]


TEST_CASES_PANEL_MERGE_HINTS_FAILURE = [
    PanelMergeHintsFailureTestCase(
        name="panel_file_mixed_with_builtin_fails",
        panel_prims={
            12: PanelPrim(
                id=12,
                antenna_names=["test_data/panels/test_siso_panel.csv", "isotropic"],
            )
        },
        maps=_make_maps(
            pattern_src_to_type={
                "test_data/panels/test_siso_panel.csv": PPSrc.PANEL_FILE
            },
        ),
        expected_log_fragments=("mixed", "12", "panel_file"),
    ),
    PanelMergeHintsFailureTestCase(
        name="unknown_restored_non_builtin_source_fails",
        panel_prims={
            13: PanelPrim(id=13, antenna_names=["test_data/panels/missing.csv"])
        },
        maps=_make_maps(),
        expected_log_fragments=("unknown", "missing.csv"),
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_PANEL_MERGE_HINTS_FAILURE,
    ids=[tc.name for tc in TEST_CASES_PANEL_MERGE_HINTS_FAILURE],
)
def test_build_panel_merge_hints_failures(
    test_case: PanelMergeHintsFailureTestCase,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Invalid panel-file combinations fail before merge."""
    with caplog.at_level(logging.ERROR):
        result = build_panel_merge_hints(test_case.panel_prims, test_case.maps)

    assert isinstance(result, Failure)
    log_text = " ".join(rec.getMessage() for rec in caplog.records)
    for fragment in test_case.expected_log_fragments:
        assert fragment in log_text


def test_build_panel_inverse_maps_default_asset_builtin_succeeds() -> None:
    """DEFAULT_ASSET panels with built-in SSR names do not need submitted patterns."""
    sim_cfg = SimConfigContainer()
    sim_cfg.sim.Panels.add = [AddPanel(id=2, panel_file="")]
    ssr = cast(
        StartSimResult,
        SimpleNamespace(
            panels=[
                SimpleNamespace(name="panel_2", antenna_names=["isotropic"]),
            ],
        ),
    )

    result = build_panel_inverse_maps(ssr, sim_cfg)

    match result:
        case Success(value=maps):
            pass
        case other:
            pytest.fail(f"expected Success, got {other}")
    assert maps.pattern_by_panel_id[2].pattern_type is PPSrc.DEFAULT_ASSET
    assert maps.pattern_ssr_to_src == {}
    assert maps.pattern_src_to_type == {}


def test_build_panel_inverse_maps_tracks_panel_file_and_element_sources() -> None:
    """Inverse maps preserve source type for panel-file and element-file patterns."""
    sim_cfg = SimConfigContainer()
    sim_cfg.sim.Panels.add = [
        AddPanel(id=3, panel_file="test_data/panels/test_siso_panel.csv"),
        AddPanel(id=4, panel_file=""),
    ]
    sim_cfg.sim.Panels.update = [
        UpdateAttrGroup(
            ids=[4],
            attributes={"antenna_names": ["test_data/panels/test_ele.csv"]},
        )
    ]
    ssr = cast(
        StartSimResult,
        SimpleNamespace(
            panels=[
                SimpleNamespace(name="panel_3", antenna_names=["test_siso_panel_1"]),
                SimpleNamespace(name="panel_4", antenna_names=["test_ele"]),
            ],
        ),
    )

    result = build_panel_inverse_maps(ssr, sim_cfg)

    match result:
        case Success(value=maps):
            pass
        case other:
            pytest.fail(f"expected Success, got {other}")
    assert maps.pattern_ssr_to_src == {
        "test_siso_panel_1": "test_data/panels/test_siso_panel.csv",
        "test_ele": "test_data/panels/test_ele.csv",
    }
    assert maps.pattern_src_to_type == {
        "test_data/panels/test_siso_panel.csv": PPSrc.PANEL_FILE,
        "test_data/panels/test_ele.csv": PPSrc.ELEMENT_FILE_OR_BUILTIN,
    }


@dataclass(frozen=True)
class SingletonSubmittedPatternExpansionTestCase:
    """One singleton submitted pattern expansion case."""

    name: str
    panel_id: int
    submitted_pattern: str
    ssr_antenna_names: list[str]
    expected_pattern_ssr_to_src: dict[str, str]
    expected_pattern_src_to_type: dict[str, PPSrc]


TEST_CASES_SINGLETON_SUBMITTED_PATTERN_EXPANSION = [
    SingletonSubmittedPatternExpansionTestCase(
        name="builtin_singleton_expands_without_inverse_mapping",
        panel_id=5,
        submitted_pattern="threeGPP_38901",
        ssr_antenna_names=["threeGPP_38901"] * 4,
        expected_pattern_ssr_to_src={},
        expected_pattern_src_to_type={},
    ),
    SingletonSubmittedPatternExpansionTestCase(
        name="element_file_singleton_expands_to_runtime_pattern",
        panel_id=6,
        submitted_pattern="test_data/panels/test_ele.csv",
        ssr_antenna_names=["test_ele"] * 4,
        expected_pattern_ssr_to_src={
            "test_ele": "test_data/panels/test_ele.csv",
        },
        expected_pattern_src_to_type={
            "test_data/panels/test_ele.csv": PPSrc.ELEMENT_FILE_OR_BUILTIN,
        },
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_SINGLETON_SUBMITTED_PATTERN_EXPANSION,
    ids=[tc.name for tc in TEST_CASES_SINGLETON_SUBMITTED_PATTERN_EXPANSION],
)
def test_build_panel_inverse_maps_expands_singleton_submitted_pattern(
    test_case: SingletonSubmittedPatternExpansionTestCase,
) -> None:
    """Singleton submitted antenna names expand to SSR panel size for inverse maps."""
    sim_cfg = SimConfigContainer()
    sim_cfg.sim.Panels.add = [AddPanel(id=test_case.panel_id, panel_file="")]
    sim_cfg.sim.Panels.update = [
        UpdateAttrGroup(
            ids=[test_case.panel_id],
            attributes={"antenna_names": [test_case.submitted_pattern]},
        )
    ]
    ssr = cast(
        StartSimResult,
        SimpleNamespace(
            panels=[
                SimpleNamespace(
                    name=f"panel_{test_case.panel_id}",
                    antenna_names=test_case.ssr_antenna_names,
                ),
            ],
        ),
    )

    result = build_panel_inverse_maps(ssr, sim_cfg)

    match result:
        case Success(value=maps):
            pass
        case other:
            pytest.fail(f"expected Success, got {other}")
    assert maps.pattern_ssr_to_src == test_case.expected_pattern_ssr_to_src
    assert maps.pattern_src_to_type == test_case.expected_pattern_src_to_type


@dataclass(frozen=True)
class SubmittedPatternMismatchTestCase:
    """One invalid submitted pattern count mismatch case."""

    name: str
    panel_id: int
    submitted_patterns: list[str]
    ssr_antenna_names: list[str]
    expected_log_fragments: tuple[str, ...]


TEST_CASES_SUBMITTED_PATTERN_MISMATCH = [
    SubmittedPatternMismatchTestCase(
        name="two_submitted_patterns_do_not_expand_to_four_ssr_names",
        panel_id=7,
        submitted_patterns=["pattern_a", "pattern_b"],
        ssr_antenna_names=["runtime_a", "runtime_b", "runtime_c", "runtime_d"],
        expected_log_fragments=("panel_7", "4 antenna names", "2 pattern names"),
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_SUBMITTED_PATTERN_MISMATCH,
    ids=[tc.name for tc in TEST_CASES_SUBMITTED_PATTERN_MISMATCH],
)
def test_build_panel_inverse_maps_rejects_non_singleton_pattern_mismatch(
    test_case: SubmittedPatternMismatchTestCase,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Only singleton submitted pattern lists may expand to SSR panel size."""
    sim_cfg = SimConfigContainer()
    sim_cfg.sim.Panels.add = [AddPanel(id=test_case.panel_id, panel_file="")]
    sim_cfg.sim.Panels.update = [
        UpdateAttrGroup(
            ids=[test_case.panel_id],
            attributes={"antenna_names": test_case.submitted_patterns},
        )
    ]
    ssr = cast(
        StartSimResult,
        SimpleNamespace(
            panels=[
                SimpleNamespace(
                    name=f"panel_{test_case.panel_id}",
                    antenna_names=test_case.ssr_antenna_names,
                ),
            ],
        ),
    )

    with caplog.at_level(logging.ERROR):
        result = build_panel_inverse_maps(ssr, sim_cfg)

    assert isinstance(result, Failure)
    log_text = " ".join(rec.getMessage() for rec in caplog.records)
    for fragment in test_case.expected_log_fragments:
        assert fragment in log_text
