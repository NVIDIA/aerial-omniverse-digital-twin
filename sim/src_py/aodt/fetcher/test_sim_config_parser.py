# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for aodt.fetcher.sim_config_parser.parse_yaml_to_sim_config_container."""

from dataclasses import dataclass, field
import logging
from pathlib import Path
import textwrap
from typing import Dict, List, Optional
import pytest
import yaml
from aodt.calibration import CalibrationParamFacts  # type: ignore[attr-defined]
from aodt.fetcher.sim_config_parser import (
    SimConfigContainer,
    parse_yaml_to_sim_config_container,
)
from aodt.utils.return_wrapper import Success, Failure


@dataclass
class ImportSimConfigYamlValidTestCase:
    """Test case definition for valid SimConfig YAML strings."""

    name: str
    yaml_str: str
    expected_scene_url: str
    expected_gis_vegetation_active: bool
    expected_ru_add_len: int
    expected_opt_in_tables: List[str] = field(default_factory=list)


VALID_TEST_CASES_IMPORT_SIM_CONFIG_YAML: List[ImportSimConfigYamlValidTestCase] = [
    ImportSimConfigYamlValidTestCase(
        name="db_only_minimal",
        yaml_str=textwrap.dedent(
            """
            db:
              db_author: "author"
              db_notes: "notes"
            gis:
              scene:
                scene_url: "omniverse://example/scene.usd"
            """
        ),
        expected_scene_url="omniverse://example/scene.usd",
        expected_gis_vegetation_active=False,
        expected_ru_add_len=0,
    ),
    ImportSimConfigYamlValidTestCase(
        name="db_sim_gis_filled",
        yaml_str=textwrap.dedent(
            """
            db:
              db_author: "author2"
              db_notes: "notes2"
              opt_in_tables:
                - "cfrs"
                - "raypaths"
            gis:
              scene:
                scene_url: "omniverse://example2/scene.usd"
              vegetation:
                active: true
                geojson:
                  - "omniverse://example2/veg.geojson"
            sim:
              RUs:
                default: "omniverse://example2/gnb.usda"
                add:
                  - id: 1
                    position:
                      pos:
                        x: 0.0
                        y: 1.0
                        z: 2.0
                    waypoints:
                      - pos:
                          x: 3.0
                          y: 4.0
                          z: 5.0
            """
        ),
        expected_scene_url="omniverse://example2/scene.usd",
        expected_gis_vegetation_active=True,
        expected_ru_add_len=1,
        expected_opt_in_tables=["cfrs", "raypaths"],
    ),
    ImportSimConfigYamlValidTestCase(
        name="opt_in_tables_empty_list",
        yaml_str=textwrap.dedent(
            """
            db:
              db_author: "author"
              opt_in_tables: []
            gis:
              scene:
                scene_url: "omniverse://example/scene.usd"
            """
        ),
        expected_scene_url="omniverse://example/scene.usd",
        expected_gis_vegetation_active=False,
        expected_ru_add_len=0,
        expected_opt_in_tables=[],
    ),
]


def test_parser_calibration_facts_are_native_defaults() -> None:
    """The native facts record is not a YAML field and carries no wrapper keys."""
    values = yaml.safe_load(VALID_TEST_CASES_IMPORT_SIM_CONFIG_YAML[0].yaml_str)
    values["cal"] = {"output": {"folder_key": "runs/test"}}
    result = parse_yaml_to_sim_config_container(yaml.safe_dump(values))
    assert isinstance(result, Success)
    assert isinstance(result.value, SimConfigContainer)
    cfg = result.value.cal
    assert cfg is not None
    assert isinstance(cfg.native, CalibrationParamFacts)
    assert not hasattr(cfg, "epochs")


@pytest.mark.parametrize("key", ["epochs", "execution_mode", "not_a_calibration_key"])
def test_parser_rejects_an_unknown_calibration_key(
    key: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A ``cal`` key that is not a calibration input is an unknown key."""
    values = yaml.safe_load(VALID_TEST_CASES_IMPORT_SIM_CONFIG_YAML[0].yaml_str)
    values["cal"] = {"output": {"folder_key": "runs/test"}, key: True}
    with caplog.at_level(logging.ERROR):
        result = parse_yaml_to_sim_config_container(yaml.safe_dump(values))
    assert isinstance(result, Failure)
    assert f"Unknown key cal.{key}" in caplog.text


@pytest.mark.parametrize(
    "codebook", [{}, {"path": ""}, {"path": "   "}], ids=["missing", "empty", "blank"]
)
def test_parser_rejects_a_codebook_without_a_path(codebook: Dict[str, str]) -> None:
    """A declared ``cal.beams.codebook`` needs a non-blank path."""
    values = yaml.safe_load(VALID_TEST_CASES_IMPORT_SIM_CONFIG_YAML[0].yaml_str)
    values["cal"] = {
        "output": {"folder_key": "runs/test"},
        "beams": {"codebook": codebook},
    }
    result = parse_yaml_to_sim_config_container(yaml.safe_dump(values))
    assert isinstance(result, Failure)


@pytest.mark.parametrize(
    "test_case",
    VALID_TEST_CASES_IMPORT_SIM_CONFIG_YAML,
    ids=[tc.name for tc in VALID_TEST_CASES_IMPORT_SIM_CONFIG_YAML],
)
def test_import_sim_config_yaml_valid(
    test_case: ImportSimConfigYamlValidTestCase,
) -> None:
    """Verify that valid YAML strings are parsed into SimConfigContainer instances."""
    result = parse_yaml_to_sim_config_container(test_case.yaml_str)

    assert isinstance(result, Success)
    container = result.value
    assert isinstance(container, SimConfigContainer)
    assert container.gis.scene.scene_url == test_case.expected_scene_url
    assert container.gis.vegetation.active is test_case.expected_gis_vegetation_active
    assert not hasattr(container.sim, "DUs")
    assert len(container.sim.RUs.add) == test_case.expected_ru_add_len
    assert container.db.opt_in_tables == test_case.expected_opt_in_tables

    if test_case.expected_ru_add_len > 0:
        ru_add = container.sim.RUs.add[0]
        assert ru_add.id == 1
        assert ru_add.position.pos == {"x": 0.0, "y": 1.0, "z": 2.0}
        assert len(ru_add.waypoints) == 1
        assert ru_add.waypoints[0].pos == {"x": 3.0, "y": 4.0, "z": 5.0}


@dataclass
class ImportSimConfigYamlInvalidTestCase:
    """Test case definition for invalid SimConfig YAML strings."""

    name: str
    yaml_str: str


INVALID_TEST_CASES_IMPORT_SIM_CONFIG_YAML: List[ImportSimConfigYamlInvalidTestCase] = [
    ImportSimConfigYamlInvalidTestCase(
        name="malformed_yaml",
        yaml_str="db: [unclosed",
    ),
    ImportSimConfigYamlInvalidTestCase(
        name="invalid_opt_in_tables_options_type",
        yaml_str=textwrap.dedent(
            """
            db:
              opt_in_tables_options:
                - "not-a-dict"
            """
        ),
    ),
]


@pytest.mark.parametrize(
    "test_case",
    INVALID_TEST_CASES_IMPORT_SIM_CONFIG_YAML,
    ids=[tc.name for tc in INVALID_TEST_CASES_IMPORT_SIM_CONFIG_YAML],
)
def test_import_sim_config_yaml_invalid_returns_default(
    test_case: ImportSimConfigYamlInvalidTestCase,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify that invalid YAML strings return Failure."""
    with caplog.at_level(logging.ERROR):
        result = parse_yaml_to_sim_config_container(test_case.yaml_str)

    assert isinstance(result, Failure)
    assert (
        "Failed to parse SimConfig YAML text" in caplog.text
        or "Unexpected error while parsing SimConfig YAML" in caplog.text
    )


@dataclass
class UnknownSimConfigKeyTestCase:
    """Test case for structured YAML keys rejected by OmegaConf.merge."""

    name: str
    yaml_str: str
    expected_key: str


UNKNOWN_SIM_CONFIG_KEY_TEST_CASES: List[UnknownSimConfigKeyTestCase] = [
    UnknownSimConfigKeyTestCase(
        name="deprecated_sim_dus",
        yaml_str=textwrap.dedent(
            """
            db:
              sim_id: leftover_dus
            gis:
              scene:
                scene_url: "omniverse://example/scene.usd"
            sim:
              DUs:
                default: "omniverse://example/du.json"
            """
        ),
        expected_key="sim.DUs",
    ),
    UnknownSimConfigKeyTestCase(
        name="unknown_sim_section",
        yaml_str=textwrap.dedent(
            """
            db:
              sim_id: typo_section
            gis:
              scene:
                scene_url: "omniverse://example/scene.usd"
            sim:
              NotASection:
                default: "unused"
            """
        ),
        expected_key="sim.NotASection",
    ),
]


@pytest.mark.parametrize(
    "test_case",
    UNKNOWN_SIM_CONFIG_KEY_TEST_CASES,
    ids=[tc.name for tc in UNKNOWN_SIM_CONFIG_KEY_TEST_CASES],
)
def test_parser_rejects_unknown_structured_keys(
    test_case: UnknownSimConfigKeyTestCase,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Unknown structured keys fail with the dotted path, not Unexpected error."""
    with caplog.at_level(logging.ERROR):
        result = parse_yaml_to_sim_config_container(test_case.yaml_str)

    assert isinstance(result, Failure)
    assert "Unknown key" in caplog.text
    assert test_case.expected_key in caplog.text
    assert "Unexpected error while parsing SimConfig YAML" not in caplog.text


# ---------------------------------------------------------------------------
# Round-trip test: YAML string → parse_yaml_to_sim_config_container
# ---------------------------------------------------------------------------


def _create_tmp_assets_yml(directory: Path) -> Path:
    """Create a temporary assets.yml with standard asset paths.

    Args:
        directory: Directory in which to create the file.

    Returns:
        Path to the created assets.yml.
    """
    assets_file = directory / "assets.yml"
    assets_file.write_text(
        "home: omniverse://test-server/Users/aerial/\n"
        "ru: assets/gnb.json\n"
        "ue: assets/ue.json\n"
        "materials: assets/materials.json\n"
        "scatterers: assets/car_small.json\n"
        "vegetation_materials: assets/vegetation_materials.json\n"
        "scenario: assets/scenario.json\n"
        "panels: assets/panel.json\n"
    )
    return assets_file


@pytest.fixture(scope="session", name="assets_yml_file")
def fixture_assets_yml_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-scoped temporary assets.yml."""
    return _create_tmp_assets_yml(tmp_path_factory.mktemp("config_assets"))


def test_parser_accepts_wildcard_group_updates() -> None:
    """Parser should preserve wildcard ids update groups."""
    yaml_str = textwrap.dedent(
        """
        db:
          sim_id: wildcard_test
        gis:
          scene:
            scene_url: "omniverse://example/wildcard_scene.usd"
        sim:
          RUs:
            update:
              - ids: ["*"]
                attributes:
                  aerial_gnb_radiated_power: 40.0
          UEs:
            update:
              - ids: ["*"]
                attributes:
                  height_m: 1.8
                  aerial_ue_radiated_power: 24.0
        """
    )
    result = parse_yaml_to_sim_config_container(yaml_str)
    assert isinstance(result, Success), f"Expected Success, got {result}"

    container = result.value
    assert len(container.sim.RUs.update) == 1
    assert container.sim.RUs.update[0].ids == ["*"]
    assert container.sim.RUs.update[0].attributes[
        "aerial_gnb_radiated_power"
    ] == pytest.approx(40.0)

    assert len(container.sim.UEs.update) == 1
    assert container.sim.UEs.update[0].ids == ["*"]
    assert container.sim.UEs.update[0].attributes["height_m"] == pytest.approx(1.8)
    assert container.sim.UEs.update[0].attributes[
        "aerial_ue_radiated_power"
    ] == pytest.approx(24.0)


@pytest.mark.parametrize(
    "worker_mode_line,expected",
    [("  worker_mode: process\n", "process"), ("", "")],
    ids=["worker_mode_process", "worker_mode_absent"],
)
def test_parser_reads_db_worker_mode(worker_mode_line: str, expected: str) -> None:
    """db.worker_mode is read as written; without the key it stays empty."""
    yaml_str = (
        "db:\n"
        "  sim_id: worker_mode_test\n"
        f"{worker_mode_line}"
        "gis:\n"
        "  scene:\n"
        '    scene_url: "omniverse://example/scene.usd"\n'
    )
    result = parse_yaml_to_sim_config_container(yaml_str)
    assert isinstance(result, Success), f"Expected Success, got {result}"
    assert result.value.db.worker_mode == expected


@dataclass
class ValidateDbProviderTestCase:
    """Test case for rejecting S3 provider values from the MinIO-based stack."""

    name: str
    s3_config: Optional[Dict[str, str]]
    parquet_s3_configs: Optional[List[Dict[str, str]]]
    expected_path: Optional[str]  # None when the YAML must be accepted


_S3_OK: Dict[str, str] = {
    "bucket": "aerial-data",
    "endpoint_url": "http://local-s3:9000",
    "provider": "s3compatible",
}


def _s3(**overrides: str) -> Dict[str, str]:
    return {**_S3_OK, **overrides}


VALIDATE_DB_PROVIDER_TEST_CASES: List[ValidateDbProviderTestCase] = [
    ValidateDbProviderTestCase(
        name="s3_config_minio_rejected",
        s3_config=_s3(provider="minio"),
        parquet_s3_configs=None,
        expected_path="db.s3_config",
    ),
    ValidateDbProviderTestCase(
        name="s3_config_minio_uppercase_rejected",
        s3_config=_s3(provider="MinIO"),
        parquet_s3_configs=None,
        expected_path="db.s3_config",
    ),
    ValidateDbProviderTestCase(
        name="s3_config_empty_rejected",
        s3_config=_s3(provider=""),
        parquet_s3_configs=None,
        expected_path="db.s3_config",
    ),
    ValidateDbProviderTestCase(
        name="parquet_export_second_config_minio_rejected",
        s3_config=_S3_OK,
        parquet_s3_configs=[_S3_OK, _s3(provider="minio")],
        expected_path="db.parquet_export.s3_configs[1]",
    ),
    ValidateDbProviderTestCase(
        name="parquet_export_empty_rejected",
        s3_config=_S3_OK,
        parquet_s3_configs=[_s3(provider="")],
        expected_path="db.parquet_export.s3_configs[0]",
    ),
    ValidateDbProviderTestCase(
        name="s3compatible_and_aws_accepted",
        s3_config=_S3_OK,
        parquet_s3_configs=[_S3_OK, _s3(provider="aws", endpoint_url="")],
        expected_path=None,
    ),
    ValidateDbProviderTestCase(
        name="missing_provider_defaults_and_is_accepted",
        s3_config={"bucket": "aerial-data", "endpoint_url": "http://local-s3:9000"},
        parquet_s3_configs=None,
        expected_path=None,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    VALIDATE_DB_PROVIDER_TEST_CASES,
    ids=[tc.name for tc in VALIDATE_DB_PROVIDER_TEST_CASES],
)
def test_validate_db_rejects_minio_era_providers(
    test_case: ValidateDbProviderTestCase,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Explicit `minio` or empty providers fail parsing with a migration hint."""
    db: Dict[str, object] = {"sim_id": "validate_db_test"}
    if test_case.s3_config is not None:
        db["s3_config"] = test_case.s3_config
    if test_case.parquet_s3_configs is not None:
        db["parquet_export"] = {"s3_configs": test_case.parquet_s3_configs}

    with caplog.at_level(logging.ERROR):
        result = parse_yaml_to_sim_config_container(yaml.safe_dump({"db": db}))

    if test_case.expected_path is None:
        assert isinstance(result, Success), caplog.text
        return
    assert isinstance(result, Failure)
    assert f"{test_case.expected_path}.provider" in caplog.text
    assert "MinIO is no longer supported by AODT" in caplog.text
    assert "provider: s3compatible" in caplog.text
