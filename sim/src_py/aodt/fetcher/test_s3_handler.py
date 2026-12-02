# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for aodt.fetcher.s3_handler.

Verifies S3 download, path rewriting, and local-vs-S3 detection logic
used by the ``cache_from_s3`` orchestration function.
"""

# pylint: disable=too-many-lines

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple, Union, cast
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

from botocore.client import BaseClient
from botocore.exceptions import ClientError
import pytest
import yaml

from aodt.fetcher import s3_handler
from aodt.database.parquet_config import S3Config, S3Provider
from aodt.calibration import CalOutputTarget  # type: ignore[attr-defined]
from aodt.calibration.models import CalBeams, CalBeamsCodebook, SimConfigCalibration
from aodt.fetcher.prim_base import resolve_geometry_path
from aodt.fetcher.s3_handler import (
    is_excluded_map_key,
    SimConfigYamlSidecarUrls,
    _extract_file_prefix,
    _get_cache_dir,
    _LOCAL_S3_INTERNAL_HOSTNAMES,
    _NESSIE_INTERNAL_HOSTNAMES,
    _is_internal_http_url,
    _is_local_file,
    _map_handler,
    _pick_export_s3_config,
    cache_from_s3,
    derive_s3_dir_token,
    download_s3_folder,
    externalize_internal_service_urls_in_yaml,
    handle_post_cal_sim_config_upload,
    redact_inline_credentials_in_yaml,
    redact_submitted_sim_config_yaml,
    sim_s3_to_s3config,
    upload_file_to_s3,
    upload_folder_to_s3,
    upload_sim_config_yaml_to_s3,
)
from aodt.fetcher.sim_config_parser import (
    AddNode,
    AddPanel,
    GPXConfig,
    MaterialCalibrationConfig,
    SimConfigBase,
    SimConfigContainer,
    SimConfigDb,
    SimConfigGis,
    SimConfigMaterial,
    SimConfigNode,
    SimConfigPanel,
    SimConfigParquetExport,
    SimConfigS3,
    SimConfigSim,
)
from aodt.stage.gis_reader import ConfigVegContainer, SceneContainer
from aodt.fetcher.utils import SIM_CONFIG_YAML_KEY_NAMES
from aodt.utils.return_wrapper import Failure, Success, is_success


# =============================================================================
# Helpers
# =============================================================================


def _mock_is_local_file(file_path: str) -> bool:
    """Mock _is_local_file: empty strings are 'local', everything else is not."""
    return not file_path


def _make_s3_sim_cfg() -> SimConfigS3:
    """Return a minimal SimConfigS3 for testing."""
    return SimConfigS3(
        endpoint_url="http://local-s3:9000",
        bucket="warehouse",
        access_key="aodtadmin",
        secret_key="aodtadmin",
    )


def _make_s3_config() -> S3Config:
    """Return a minimal S3Config for testing."""
    return S3Config(
        endpoint_url="http://local-s3:9000",
        bucket="warehouse",
        access_key="aodtadmin",
        secret_key="aodtadmin",
        provider=S3Provider.S3COMPATIBLE,
    )


def _make_container(
    asset_prefix: str,
    scene_url: str,
    s3_cfg: Optional[SimConfigS3] = None,
    geojson: Optional[List[str]] = None,
) -> SimConfigContainer:
    """Build a minimal SimConfigContainer for testing."""
    return SimConfigContainer(
        db=SimConfigDb(sim_id="test", s3_config=s3_cfg or SimConfigS3()),
        sim=SimConfigSim(
            Scenario=SimConfigBase(default=f"{asset_prefix}/scenario.json"),
            RUs=SimConfigNode(default=f"{asset_prefix}/gnb.json"),
            UEs=SimConfigNode(default=f"{asset_prefix}/ue.json"),
            Panels=SimConfigPanel(default=f"{asset_prefix}/panel.json"),
            Materials=SimConfigMaterial(default=f"{asset_prefix}/materials.json"),
            VegetationMaterials=SimConfigMaterial(
                default=f"{asset_prefix}/vegetation_materials.json"
            ),
            Scatterers=SimConfigBase(default=f"{asset_prefix}/car_small.json"),
        ),
        gis=SimConfigGis(
            scene=SceneContainer(scene_url=scene_url),
            vegetation=ConfigVegContainer(geojson=geojson or []),
        ),
    )


def _make_mock_s3_client(
    pages: List[object],
) -> MagicMock:
    """Return a MagicMock S3 client whose paginator yields *pages*."""
    client = MagicMock()
    paginator = MagicMock()
    client.get_paginator.return_value = paginator
    paginator.paginate.return_value = pages
    return client


# =============================================================================
# _is_local_file
# =============================================================================


def test_is_local_file_empty_returns_true() -> None:
    """Empty path means 'not specified' and is treated as local."""
    assert _is_local_file("") is True


def test_is_local_file_nonexistent() -> None:
    """A path that does not exist on disk is not a local file."""
    assert _is_local_file("/nonexistent/path/file.json") is False


def test_is_local_file_existing(tmp_path: Path) -> None:
    """A path that exists on disk is a local file."""
    f = tmp_path / "test.json"
    f.write_text("{}")
    assert _is_local_file(str(f)) is True


# =============================================================================
# sim_s3_to_s3config
# =============================================================================


def test_sim_s3_to_s3config_maps_fields() -> None:
    """All fields are mapped from SimConfigS3 to S3Config."""
    sim_cfg = SimConfigS3(
        endpoint_url="http://local-s3:9000",
        bucket="test-bucket",
        access_key="aodtadmin",
        secret_key="aodtadmin",
        provider="s3compatible",
    )
    s3cfg = sim_s3_to_s3config(sim_cfg)
    assert isinstance(s3cfg, S3Config)
    assert s3cfg.bucket == "test-bucket"
    assert s3cfg.endpoint_url == "http://local-s3:9000"
    assert s3cfg.provider == S3Provider.S3COMPATIBLE


def test_sim_s3_to_s3config_client_creation() -> None:
    """Converted S3Config can produce a boto3 client."""
    sim_cfg = SimConfigS3(
        endpoint_url="http://local-s3:9000",
        bucket="test-bucket",
        access_key="aodtadmin",
        secret_key="aodtadmin",
        provider="s3compatible",
    )
    s3cfg = sim_s3_to_s3config(sim_cfg)
    client = s3cfg.get_boto3_client()
    assert client is not None
    assert client.meta.config.s3["addressing_style"] == "path"


# =============================================================================
# upload_file_to_s3
# =============================================================================


@dataclass
class UploadFileToS3TestCase:
    """Test case for upload_file_to_s3 retry behavior."""

    name: str
    upload_side_effect: Optional[list[object]]
    max_attempts: int
    expect_success: bool
    expected_calls: int
    expected_error_log: Optional[str]


TEST_CASES_UPLOAD_FILE_TO_S3 = [
    UploadFileToS3TestCase(
        name="success_first_attempt",
        upload_side_effect=None,
        max_attempts=3,
        expect_success=True,
        expected_calls=1,
        expected_error_log=None,
    ),
    UploadFileToS3TestCase(
        name="retries_then_succeeds",
        upload_side_effect=[Exception("transient"), None],
        max_attempts=3,
        expect_success=True,
        expected_calls=2,
        expected_error_log=None,
    ),
    UploadFileToS3TestCase(
        name="fails_after_max_attempts",
        upload_side_effect=[Exception("permanent"), Exception("permanent")],
        max_attempts=2,
        expect_success=False,
        expected_calls=2,
        expected_error_log="Failed to upload",
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_UPLOAD_FILE_TO_S3,
    ids=[tc.name for tc in TEST_CASES_UPLOAD_FILE_TO_S3],
)
def test_upload_file_to_s3(
    test_case: UploadFileToS3TestCase,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Upload a file to S3 with retry and failure handling."""
    src = tmp_path / "obj.bin"
    src.write_bytes(b"hello")
    client = MagicMock()
    if test_case.upload_side_effect is not None:
        client.upload_file.side_effect = test_case.upload_side_effect

    with caplog.at_level(logging.ERROR), patch("aodt.fetcher.s3_handler.time.sleep"):
        result = upload_file_to_s3(
            client,
            "bucket-x",
            str(src),
            "uploads/obj.bin",
            max_attempts=test_case.max_attempts,
        )

    if test_case.expect_success:
        match result:
            case Success(value=None):
                pass
            case _:
                pytest.fail(f"expected Success(None), got {result}")
    else:
        match result:
            case Failure(code=-1):
                pass
            case _:
                pytest.fail(f"expected Failure(-1), got {result}")

    assert client.upload_file.call_count == test_case.expected_calls
    if test_case.expected_calls:
        client.upload_file.assert_any_call(str(src), "bucket-x", "uploads/obj.bin")
    if test_case.expected_error_log:
        assert test_case.expected_error_log in caplog.text


# =============================================================================
# download_s3_folder
# =============================================================================


def test_download_s3_folder_all_objects(tmp_path: Path) -> None:
    """All objects under a prefix are downloaded to the dest directory."""
    client = _make_mock_s3_client(
        [{"Contents": [{"Key": "assets/gnb.json"}, {"Key": "assets/car.glb"}]}]
    )
    dest = str(tmp_path / "cache")
    result = download_s3_folder(client, "my-bucket", "assets", dest)

    assert is_success(result)
    assert isinstance(result, Success)
    assert result.value == 2

    paginator = client.get_paginator.return_value
    paginator.paginate.assert_called_once_with(Bucket="my-bucket", Prefix="assets/")
    calls = client.download_file.call_args_list
    assert calls[0].args == (
        "my-bucket",
        "assets/gnb.json",
        os.path.join(dest, "gnb.json"),
    )
    assert calls[1].args == (
        "my-bucket",
        "assets/car.glb",
        os.path.join(dest, "car.glb"),
    )


@pytest.mark.parametrize(
    "key",
    [
        "assets/../../escape.txt",
        "assets/sub/../../../escape.txt",
        "assets//etc/x/../../../../../escape",
    ],
)
def test_download_s3_folder_rejects_traversal_keys(tmp_path: Path, key: str) -> None:
    """Keys that resolve outside the destination directory are not downloaded."""
    client = _make_mock_s3_client([{"Contents": [{"Key": key}]}])
    dest = tmp_path / "cache"
    result = download_s3_folder(client, "my-bucket", "assets", str(dest))

    assert not is_success(result)
    client.download_file.assert_not_called()
    assert not (tmp_path / "escape.txt").exists()


def test_download_s3_folder_empty(tmp_path: Path) -> None:
    """An empty listing returns Success(0) without error."""
    client = _make_mock_s3_client([{"Contents": []}])
    dest = str(tmp_path / "cache")
    result = download_s3_folder(client, "my-bucket", "nonexistent", dest)

    assert is_success(result)
    assert isinstance(result, Success)
    assert result.value == 0

    paginator = client.get_paginator.return_value
    paginator.paginate.assert_called_once_with(
        Bucket="my-bucket", Prefix="nonexistent/"
    )


def test_download_s3_folder_subdirectories(tmp_path: Path) -> None:
    """Nested S3 keys produce matching local subdirectories."""
    client = _make_mock_s3_client(
        [
            {
                "Contents": [
                    {"Key": "maps/tokyo/sim/"},
                    {"Key": "maps/tokyo/sim/master.usd"},
                    {"Key": "maps/tokyo/sim/meshes/building.usd"},
                ]
            }
        ]
    )
    dest = str(tmp_path / "map_cache")
    result = download_s3_folder(client, "my-bucket", "maps/tokyo/sim", dest)

    assert is_success(result)
    assert isinstance(result, Success)
    assert result.value == 2

    paginator = client.get_paginator.return_value
    paginator.paginate.assert_called_once_with(
        Bucket="my-bucket", Prefix="maps/tokyo/sim/"
    )
    calls = client.download_file.call_args_list
    assert calls[0].args == (
        "my-bucket",
        "maps/tokyo/sim/master.usd",
        os.path.join(dest, "master.usd"),
    )
    assert calls[1].args == (
        "my-bucket",
        "maps/tokyo/sim/meshes/building.usd",
        os.path.join(dest, "meshes", "building.usd"),
    )


# =============================================================================
# derive_s3_dir_token
# =============================================================================


@pytest.mark.parametrize(
    "rel_key, expected",
    [
        ("master.usd", False),
        ("master_tiles/tile_0_0.usd", False),
        ("buildings/textures/atlas_0.png", True),
        ("terrain/Textures/ground.jpg", True),
        ("master_tiles/tile_0_0_assets/tile_0_0.textures.usdz", True),
        ("master_tiles/tile_0_0_assets/road_data.json", False),
        ("textures", False),  # a file named "textures" is not a folder
        ("buildings/my_textures/a.png", False),  # exact component match only
        ("", False),
    ],
)
def test_is_excluded_map_key(rel_key: str, expected: bool) -> None:
    """Texture folders at any depth and texture USDZ sidecars are excluded."""
    assert is_excluded_map_key(rel_key) is expected


def test_download_s3_folder_skips_excluded_keys(tmp_path: Path) -> None:
    """Keys matched by *exclude* are neither downloaded nor counted."""
    client = _make_mock_s3_client(
        [
            {
                "Contents": [
                    {"Key": "maps/tokyo/sim/master.usd"},
                    {"Key": "maps/tokyo/sim/buildings/textures/atlas_0.png"},
                    {"Key": "maps/tokyo/sim/terrain/textures/ground.png"},
                    {"Key": "maps/tokyo/sim/tiles/t0_assets/t0.textures.usdz"},
                    {"Key": "maps/tokyo/sim/tiles/t0.usd"},
                ]
            }
        ]
    )
    dest = str(tmp_path / "map_cache")
    result = download_s3_folder(
        client, "my-bucket", "maps/tokyo/sim", dest, exclude=is_excluded_map_key
    )

    assert isinstance(result, Success)
    assert result.value == 2
    downloaded = [c.args[1] for c in client.download_file.call_args_list]
    assert downloaded == ["maps/tokyo/sim/master.usd", "maps/tokyo/sim/tiles/t0.usd"]


def test_derive_s3_dir_token_ignores_excluded_keys() -> None:
    """Texture-only changes do not change the map cache token."""
    s3cfg = _make_s3_config()
    base = [
        {
            "Key": "maps/tokyo/sim/master.usd",
            "ETag": '"a"',
            "Size": 1,
            "LastModified": datetime(2026, 1, 1, tzinfo=timezone.utc),
        },
        {
            "Key": "maps/tokyo/sim/buildings/textures/atlas_0.png",
            "ETag": '"b"',
            "Size": 2,
            "LastModified": datetime(2026, 1, 1, tzinfo=timezone.utc),
        },
    ]
    changed = [dict(base[0]), dict(base[1], ETag='"c"', Size=99)]

    first = derive_s3_dir_token(
        _make_mock_s3_client([{"Contents": base}]),
        s3cfg,
        "maps/tokyo/sim",
        exclude=is_excluded_map_key,
    )
    second = derive_s3_dir_token(
        _make_mock_s3_client([{"Contents": changed}]),
        s3cfg,
        "maps/tokyo/sim",
        exclude=is_excluded_map_key,
    )
    unfiltered = derive_s3_dir_token(
        _make_mock_s3_client([{"Contents": changed}]), s3cfg, "maps/tokyo/sim"
    )

    assert isinstance(first, Success) and isinstance(second, Success)
    assert first.value == second.value
    assert isinstance(unfiltered, Success)
    assert unfiltered.value != first.value


def test_derive_s3_dir_token_stable_for_same_contents() -> None:
    """Token is stable for the same files regardless of listing order."""
    modified_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    client = MagicMock()
    paginator = MagicMock()
    client.get_paginator.return_value = paginator
    paginator.paginate.side_effect = [
        [
            {
                "Contents": [
                    {"Key": "maps/tokyo/sim/"},
                    {
                        "Key": "maps/tokyo/sim/master.usd",
                        "ETag": '"master"',
                        "Size": 123,
                        "LastModified": modified_at,
                    },
                    {
                        "Key": "maps/tokyo/sim/meshes/building.usd",
                        "ETag": '"building"',
                        "Size": 456,
                        "LastModified": modified_at,
                    },
                ]
            }
        ],
        [
            {
                "Contents": [
                    {
                        "Key": "maps/tokyo/sim/meshes/building.usd",
                        "ETag": '"building"',
                        "Size": 456,
                        "LastModified": modified_at,
                    },
                    {
                        "Key": "maps/tokyo/sim/master.usd",
                        "ETag": '"master"',
                        "Size": 123,
                        "LastModified": modified_at,
                    },
                ]
            }
        ],
    ]

    s3config = _make_s3_config()
    first = derive_s3_dir_token(client, s3config, "maps/tokyo/sim")
    second = derive_s3_dir_token(client, s3config, "maps/tokyo/sim")

    assert is_success(first)
    assert is_success(second)
    assert isinstance(first, Success)
    assert isinstance(second, Success)
    assert first.value == second.value
    assert paginator.paginate.call_args_list[0].kwargs == {
        "Bucket": "warehouse",
        "Prefix": "maps/tokyo/sim/",
    }


def test_derive_s3_dir_token_changes_on_metadata_change() -> None:
    """Changing a child object metadata changes the token."""
    modified_at = datetime(2026, 1, 1, tzinfo=timezone.utc)

    base_client = _make_mock_s3_client(
        [
            {
                "Contents": [
                    {
                        "Key": "maps/tokyo/sim/master.usd",
                        "ETag": '"master"',
                        "Size": 123,
                        "LastModified": modified_at,
                    }
                ]
            }
        ]
    )
    changed_client = _make_mock_s3_client(
        [
            {
                "Contents": [
                    {
                        "Key": "maps/tokyo/sim/master.usd",
                        "ETag": '"master-v2"',
                        "Size": 123,
                        "LastModified": modified_at,
                    }
                ]
            }
        ]
    )

    s3config = _make_s3_config()
    first = derive_s3_dir_token(base_client, s3config, "maps/tokyo/sim")
    second = derive_s3_dir_token(changed_client, s3config, "maps/tokyo/sim")

    assert is_success(first)
    assert is_success(second)
    assert isinstance(first, Success)
    assert isinstance(second, Success)
    assert first.value != second.value


def test_derive_s3_dir_token_empty_returns_failure() -> None:
    """An empty folder listing cannot produce a valid token."""
    client = _make_mock_s3_client([{"Contents": []}])
    result = derive_s3_dir_token(client, _make_s3_config(), "maps/tokyo/sim")
    assert not is_success(result)


# =============================================================================
# _get_cache_dir
# =============================================================================


def test_get_cache_dir_deterministic() -> None:
    """Same target always produces the same cache directory."""
    url = "s3://bucket/maps/tokyo/sim"
    assert _get_cache_dir(Path("/tmp/maps"), url) == _get_cache_dir(
        Path("/tmp/maps"), url
    )


def test_get_cache_dir_different_urls() -> None:
    """Different targets produce different cache directories."""
    assert _get_cache_dir(
        Path("/tmp/maps"), "s3://bucket/maps/tokyo/sim"
    ) != _get_cache_dir(Path("/tmp/maps"), "s3://bucket/maps/osaka/sim")


def test_get_cache_dir_uses_prefix() -> None:
    """Cache directory is rooted under the given base path."""
    result = _get_cache_dir(Path("/tmp/maps"), "s3://bucket/maps/tokyo/sim")
    assert result.startswith("/tmp/maps/")


# =============================================================================
# _extract_file_prefix (parametrized)
# =============================================================================


@dataclass
class ExtractFilePrefixTestCase:
    """Test case for _extract_file_prefix."""

    name: str
    file_path: str
    expected_success: bool
    expected_prefix: str


TEST_CASES_EXTRACT_FILE_PREFIX: List[ExtractFilePrefixTestCase] = [
    ExtractFilePrefixTestCase(
        name="single_level_folder",
        file_path="assets/gnb.json",
        expected_success=True,
        expected_prefix="assets",
    ),
    ExtractFilePrefixTestCase(
        name="file_at_root",
        file_path="gnb.json",
        expected_success=True,
        expected_prefix="",
    ),
    ExtractFilePrefixTestCase(
        name="nested_prefix",
        file_path="path/to/assets/gnb.json",
        expected_success=True,
        expected_prefix="path/to/assets",
    ),
    ExtractFilePrefixTestCase(
        name="folder_url_fails",
        file_path="maps/tokyo/sim",
        expected_success=False,
        expected_prefix="",
    ),
    ExtractFilePrefixTestCase(
        name="usd_extension",
        file_path="maps/tokyo/sim/master.usd",
        expected_success=True,
        expected_prefix="maps/tokyo/sim",
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_EXTRACT_FILE_PREFIX,
    ids=[tc.name for tc in TEST_CASES_EXTRACT_FILE_PREFIX],
)
def test_extract_file_prefix(test_case: ExtractFilePrefixTestCase) -> None:
    """Verify _extract_file_prefix extracts the folder prefix correctly."""
    result = _extract_file_prefix(test_case.file_path)

    if test_case.expected_success:
        assert isinstance(result, Success)
        assert result.value == test_case.expected_prefix
    else:
        assert isinstance(result, Failure)


# =============================================================================
# _map_handler
# =============================================================================


def test_map_handler_uses_dir_token_in_cache_key() -> None:
    """Map cache directory target includes the derived directory token."""
    mock_client = MagicMock()
    s3cfg = _make_s3_config()

    with (
        patch(
            "aodt.fetcher.s3_handler.derive_s3_dir_token",
            return_value=Success("token-123"),
        ),
        patch("aodt.fetcher.s3_handler.os.path.isdir", return_value=False),
        patch(
            "aodt.fetcher.s3_handler._get_cache_dir",
            return_value="/tmp/maps/cache",
        ) as mock_get_cache_dir,
        patch(
            "aodt.fetcher.s3_handler.download_s3_folder",
            return_value=Success(1),
        ) as mock_download,
    ):
        result = _map_handler(mock_client, s3cfg, "maps/tokyo")

    assert is_success(result)
    assert isinstance(result, Success)
    assert result.value == "/tmp/maps/cache"
    assert mock_get_cache_dir.call_args.args[1] == (
        "s3://warehouse/maps/tokyo/sim#token-123"
    )
    mock_download.assert_called_once_with(
        mock_client,
        "warehouse",
        "maps/tokyo/sim",
        "/tmp/maps/cache",
        exclude=is_excluded_map_key,
    )


# =============================================================================
# cache_from_s3
# =============================================================================

_S3_PATCHES = (
    patch(
        "aodt.fetcher.s3_handler.derive_s3_dir_token",
        return_value=Success("map-token"),
    ),
    patch(
        "aodt.fetcher.s3_handler._is_local_file",
        side_effect=_mock_is_local_file,
    ),
    patch(
        "aodt.fetcher.s3_handler.download_s3_file",
        return_value=Success(None),
    ),
    patch(
        "aodt.fetcher.s3_handler.download_s3_folder",
        return_value=Success(5),
    ),
)


def test_cache_from_s3_rewrites_s3_to_local() -> None:
    """S3 asset default fields are rewritten to local cache paths."""
    with _S3_PATCHES[0], _S3_PATCHES[1], _S3_PATCHES[2], _S3_PATCHES[3]:
        container = _make_container(
            "assets", "maps/tokyo/sim", s3_cfg=_make_s3_sim_cfg()
        )
        cache_from_s3(container)
        assert container.sim.RUs.default == "/tmp/aodt_cache/assets/gnb.json"
        assert (
            container.sim.Scatterers.default == "/tmp/aodt_cache/assets/car_small.json"
        )


def test_cache_from_s3_local_paths_unchanged() -> None:
    """Local paths pass through without triggering any S3 download."""
    with (
        patch("aodt.fetcher.s3_handler._is_local_file", return_value=True),
        patch("aodt.fetcher.s3_handler.download_s3_folder") as mock_download,
    ):
        container = _make_container("/tmp/aodt_assets", "/local/maps/tokyo/master.usd")
        cache_from_s3(container)
        assert container.sim.RUs.default == "/tmp/aodt_assets/gnb.json"
        mock_download.assert_not_called()


def test_cache_from_s3_geojson_rewritten() -> None:
    """Vegetation GeoJSON S3 paths are downloaded and rewritten."""
    with _S3_PATCHES[0], _S3_PATCHES[1], _S3_PATCHES[2], _S3_PATCHES[3]:
        container = _make_container(
            "assets",
            "maps/tokyo/sim",
            s3_cfg=_make_s3_sim_cfg(),
            geojson=["geojson_folder/veg.geojson"],
        )
        cache_from_s3(container)
        assert "veg.geojson" in container.gis.vegetation.geojson[0]


def test_cache_from_s3_gpx_rewritten() -> None:
    """UE GPX trajectory S3 paths are downloaded and rewritten."""
    with _S3_PATCHES[0], _S3_PATCHES[1], _S3_PATCHES[2], _S3_PATCHES[3]:
        container = SimConfigContainer(
            db=SimConfigDb(sim_id="test", s3_config=_make_s3_sim_cfg()),
            sim=SimConfigSim(
                Scenario=SimConfigBase(default="assets/scenario.json"),
                RUs=SimConfigNode(default="assets/gnb.json"),
                UEs=SimConfigNode(
                    default="assets/ue.json",
                    add=[
                        AddNode(id=1, gpx=GPXConfig(src="assets/traj.gpx")),
                        AddNode(id=2, gpx=GPXConfig(src="")),
                    ],
                ),
                Panels=SimConfigPanel(default="assets/panel.json"),
                Materials=SimConfigMaterial(default="assets/materials.json"),
                VegetationMaterials=SimConfigMaterial(
                    default="assets/vegetation_materials.json"
                ),
                Scatterers=SimConfigBase(default="assets/car_small.json"),
            ),
            gis=SimConfigGis(
                scene=SceneContainer(scene_url="maps/tokyo/sim"),
                vegetation=ConfigVegContainer(),
            ),
        )
        cache_from_s3(container)
        assert "traj.gpx" in container.sim.UEs.add[0].gpx.src
        assert container.sim.UEs.add[1].gpx.src == ""


def test_cache_from_s3_panel_file_rewritten() -> None:
    """Panel/antenna CSV S3 paths are downloaded and rewritten."""
    with _S3_PATCHES[0], _S3_PATCHES[1], _S3_PATCHES[2], _S3_PATCHES[3]:
        container = SimConfigContainer(
            db=SimConfigDb(sim_id="test", s3_config=_make_s3_sim_cfg()),
            sim=SimConfigSim(
                Scenario=SimConfigBase(default="assets/scenario.json"),
                RUs=SimConfigNode(default="assets/gnb.json"),
                UEs=SimConfigNode(default="assets/ue.json"),
                Panels=SimConfigPanel(
                    default="assets/panel.json",
                    add=[
                        AddPanel(id=1, panel_file="assets/custom.csv"),
                        AddPanel(id=2, panel_file=""),
                    ],
                ),
                Materials=SimConfigMaterial(default="assets/materials.json"),
                VegetationMaterials=SimConfigMaterial(
                    default="assets/vegetation_materials.json"
                ),
                Scatterers=SimConfigBase(default="assets/car_small.json"),
            ),
            gis=SimConfigGis(
                scene=SceneContainer(scene_url="maps/tokyo/sim"),
                vegetation=ConfigVegContainer(),
            ),
        )
        cache_from_s3(container)
        assert "custom.csv" in container.sim.Panels.add[0].panel_file
        assert container.sim.Panels.add[1].panel_file == ""


def test_cache_from_s3_material_calibration_rewritten() -> None:
    """Material calibration assignment S3 paths are downloaded and rewritten."""
    with _S3_PATCHES[0], _S3_PATCHES[1], _S3_PATCHES[2], _S3_PATCHES[3]:
        container = SimConfigContainer(
            db=SimConfigDb(sim_id="test", s3_config=_make_s3_sim_cfg()),
            sim=SimConfigSim(
                Scenario=SimConfigBase(default="assets/scenario.json"),
                RUs=SimConfigNode(default="assets/gnb.json"),
                UEs=SimConfigNode(default="assets/ue.json"),
                Panels=SimConfigPanel(default="assets/panel.json"),
                Materials=SimConfigMaterial(
                    default="assets/materials.json",
                    calibration=MaterialCalibrationConfig(
                        assignment=["calibration/mat_assign.json"],
                    ),
                ),
                VegetationMaterials=SimConfigMaterial(
                    default="assets/vegetation_materials.json"
                ),
                Scatterers=SimConfigBase(default="assets/car_small.json"),
            ),
            gis=SimConfigGis(
                scene=SceneContainer(scene_url="maps/tokyo/sim"),
                vegetation=ConfigVegContainer(),
            ),
        )
        cache_from_s3(container)
        assert "mat_assign.json" in container.sim.Materials.calibration.assignment[0]


def test_cache_from_s3_same_basename_assignments_do_not_collide() -> None:
    """Materials and vegetation assignments must not overwrite each other.

    Calibration exports Assets/Materials/association.json AND
    Assets/Vegetation/association.json. The cache keeps only the S3 key's
    basename, so without separation the second download lands on the first
    and BOTH configs end up pointing at one file. The surviving assignment is
    then validated against the other kind's keys and scenario load aborts,
    because calibrated_material_N and veg_hash_<id> share no values.
    """
    with _S3_PATCHES[0], _S3_PATCHES[1], _S3_PATCHES[2], _S3_PATCHES[3]:
        container = SimConfigContainer(
            db=SimConfigDb(sim_id="test", s3_config=_make_s3_sim_cfg()),
            sim=SimConfigSim(
                Scenario=SimConfigBase(default="assets/scenario.json"),
                RUs=SimConfigNode(default="assets/gnb.json"),
                UEs=SimConfigNode(default="assets/ue.json"),
                Panels=SimConfigPanel(default="assets/panel.json"),
                Materials=SimConfigMaterial(
                    default="assets/materials.json",
                    calibration=MaterialCalibrationConfig(
                        assignment=["Calibrated/Assets/Materials/association.json"],
                    ),
                ),
                VegetationMaterials=SimConfigMaterial(
                    default="assets/vegetation_materials.json",
                    calibration=MaterialCalibrationConfig(
                        assignment=["Calibrated/Assets/Vegetation/association.json"],
                    ),
                ),
                Scatterers=SimConfigBase(default="assets/car_small.json"),
            ),
            gis=SimConfigGis(
                scene=SceneContainer(scene_url="maps/tokyo/sim"),
                vegetation=ConfigVegContainer(),
            ),
        )
        cache_from_s3(container)

        mat = container.sim.Materials.calibration.assignment[0]
        veg = container.sim.VegetationMaterials.calibration.assignment[0]

        assert mat != veg, (
            "both assignments resolved to one path; the vegetation download "
            f"overwrote the materials one at {mat}"
        )
        assert mat.endswith("association.json")
        assert veg.endswith("association.json")


def test_cache_from_s3_codebook_under_output_prefix_fails() -> None:
    """A codebook key under cal.output.folder_key refuses the run at start.

    The final publish prunes every key under folder_key it did not upload,
    and an ingested codebook is cached locally and never re-exported, so it
    would be deleted silently and the next run would fail to download it.
    """
    with _S3_PATCHES[0], _S3_PATCHES[1], _S3_PATCHES[2], _S3_PATCHES[3]:
        container = _make_container(
            "assets", "maps/tokyo/sim", s3_cfg=_make_s3_sim_cfg()
        )
        container.cal = SimConfigCalibration(
            output=CalOutputTarget(folder_key="runs/calibration_e2e/"),
        )
        container.cal.beams = CalBeams(
            codebook=CalBeamsCodebook(
                path="runs/calibration_e2e/Calibrated/Codebooks/RU_1_codebook.csv"
            )
        )
        assert isinstance(cache_from_s3(container), Failure)


def _codebook_container(export_bucket: Optional[str]) -> SimConfigContainer:
    """Container whose codebook key sits under cal.output.folder_key."""
    container = _make_container("assets", "maps/tokyo/sim", s3_cfg=_make_s3_sim_cfg())
    if export_bucket is not None:
        container.db.parquet_export = SimConfigParquetExport(
            s3_configs=[
                SimConfigS3(
                    endpoint_url="http://local-s3:9000",
                    bucket=export_bucket,
                    access_key="aodtadmin",
                    secret_key="aodtadmin",
                )
            ]
        )
    container.cal = SimConfigCalibration(
        output=CalOutputTarget(folder_key="runs/calibration_e2e/"),
    )
    container.cal.beams = CalBeams(
        codebook=CalBeamsCodebook(
            path="runs/calibration_e2e/Calibrated/Codebooks/RU_1_codebook.csv"
        )
    )
    return container


@pytest.mark.parametrize(
    "export_bucket,refused",
    [("warehouse", True), ("exports", False)],
    ids=["same_bucket_refused", "other_bucket_accepted"],
)
def test_codebook_prefix_guard_only_applies_within_the_export_bucket(
    export_bucket: str, refused: bool
) -> None:
    """The publish prunes the export bucket only: the guard must see which one."""
    with _S3_PATCHES[0], _S3_PATCHES[1], _S3_PATCHES[2], _S3_PATCHES[3]:
        result = cache_from_s3(_codebook_container(export_bucket))
    assert isinstance(result, Failure) is refused


def test_cache_from_s3_blank_codebook_path_fails() -> None:
    """A declared codebook whose path is blank is refused, not skipped."""
    with _S3_PATCHES[0], _S3_PATCHES[1], _S3_PATCHES[2], _S3_PATCHES[3]:
        container = _make_container(
            "assets", "maps/tokyo/sim", s3_cfg=_make_s3_sim_cfg()
        )
        container.cal = SimConfigCalibration(
            output=CalOutputTarget(folder_key="runs/calibration_e2e/"),
        )
        codebook = CalBeamsCodebook(path="inputs/codebooks/RU_1_codebook.csv")
        container.cal.beams = CalBeams(codebook=codebook)
        codebook.path = "  "
        with pytest.raises(ValueError, match=r"\[CODEBOOK_PATH_EMPTY\]"):
            cache_from_s3(container)


def test_cache_from_s3_codebook_outside_output_prefix_cached() -> None:
    """A codebook key outside cal.output.folder_key downloads and rewrites."""
    with _S3_PATCHES[0], _S3_PATCHES[1], _S3_PATCHES[2], _S3_PATCHES[3]:
        container = _make_container(
            "assets", "maps/tokyo/sim", s3_cfg=_make_s3_sim_cfg()
        )
        container.cal = SimConfigCalibration(
            output=CalOutputTarget(folder_key="runs/calibration_e2e/"),
        )
        container.cal.beams = CalBeams(
            codebook=CalBeamsCodebook(path="inputs/codebooks/RU_1_codebook.csv")
        )
        assert isinstance(cache_from_s3(container), Success)
        assert container.cal.beams.codebook is not None
        assert container.cal.beams.codebook.path.endswith("RU_1_codebook.csv")
        assert container.cal.beams.codebook.path != "inputs/codebooks/RU_1_codebook.csv"


def test_cache_from_s3_no_s3_config_skips() -> None:
    """No S3 config (local-only mode) returns Success without downloads."""
    container = _make_container("/local/assets", "/local/maps/master.usd")
    result = cache_from_s3(container)
    assert is_success(result)


# =============================================================================
# resolve_geometry_path (parametrized)
# =============================================================================


@dataclass
class ResolveGeometryPathTestCase:
    """Test case for resolve_geometry_path."""

    name: str
    asset_json_path: str
    geometry_filename: str
    expected: str


TEST_CASES_RESOLVE_GEOMETRY_PATH: List[ResolveGeometryPathTestCase] = [
    ResolveGeometryPathTestCase(
        name="relative_glb",
        asset_json_path="/tmp/aodt_assets/car_small.json",
        geometry_filename="car.glb",
        expected="/tmp/aodt_assets/car.glb",
    ),
    ResolveGeometryPathTestCase(
        name="usda_file",
        asset_json_path="/tmp/aodt_assets/street_tree.json",
        geometry_filename="street_tree.usda",
        expected="/tmp/aodt_assets/street_tree.usda",
    ),
    ResolveGeometryPathTestCase(
        name="empty_returns_empty",
        asset_json_path="/tmp/aodt_assets/car_small.json",
        geometry_filename="",
        expected="",
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_RESOLVE_GEOMETRY_PATH,
    ids=[tc.name for tc in TEST_CASES_RESOLVE_GEOMETRY_PATH],
)
def test_resolve_geometry_path(
    test_case: ResolveGeometryPathTestCase,
) -> None:
    """Verify resolve_geometry_path resolves relative to the JSON file dir."""
    assert (
        resolve_geometry_path(test_case.asset_json_path, test_case.geometry_filename)
        == test_case.expected
    )


# =============================================================================
# _is_internal_http_url / externalize_internal_service_urls_in_yaml
# =============================================================================


@dataclass
class InternalHttpUrlTestCase:
    """Test case for exact internal-service URL matching."""

    name: str
    value: object
    hostnames: Tuple[str, ...]
    expected: bool


TEST_CASES_INTERNAL_HTTP_URL: List[InternalHttpUrlTestCase] = [
    InternalHttpUrlTestCase(
        name="plain_http_local_s3_matches",
        value="http://local-s3:9000",
        hostnames=_LOCAL_S3_INTERNAL_HOSTNAMES,
        expected=True,
    ),
    InternalHttpUrlTestCase(
        name="path_query_and_fragment_still_match_host",
        value="http://nessie:19120/old/?ref=dev#section",
        hostnames=_NESSIE_INTERNAL_HOSTNAMES,
        expected=True,
    ),
    InternalHttpUrlTestCase(
        name="localhost_is_an_alias",
        value="http://localhost:9000",
        hostnames=_LOCAL_S3_INTERNAL_HOSTNAMES,
        expected=True,
    ),
    InternalHttpUrlTestCase(
        name="loopback_ipv4_is_an_alias",
        value="http://127.0.0.1:9000",
        hostnames=_LOCAL_S3_INTERNAL_HOSTNAMES,
        expected=True,
    ),
    InternalHttpUrlTestCase(
        name="loopback_ipv6_is_an_alias",
        value="http://[::1]:19120/iceberg",
        hostnames=_NESSIE_INTERNAL_HOSTNAMES,
        expected=True,
    ),
    InternalHttpUrlTestCase(
        name="https_is_not_eligible",
        value="https://local-s3:9000",
        hostnames=_LOCAL_S3_INTERNAL_HOSTNAMES,
        expected=False,
    ),
    InternalHttpUrlTestCase(
        name="hostname_suffix_is_not_exact",
        value="http://local-s3.example.com:9000",
        hostnames=_LOCAL_S3_INTERNAL_HOSTNAMES,
        expected=False,
    ),
    InternalHttpUrlTestCase(
        name="hostname_prefix_is_not_exact",
        value="http://local-s3-attacker:9000",
        hostnames=_LOCAL_S3_INTERNAL_HOSTNAMES,
        expected=False,
    ),
    InternalHttpUrlTestCase(
        name="userinfo_does_not_change_actual_hostname",
        value="http://local-s3@other-host:9000",
        hostnames=_LOCAL_S3_INTERNAL_HOSTNAMES,
        expected=False,
    ),
    InternalHttpUrlTestCase(
        name="routable_ip_is_not_an_alias",
        value="http://192.0.2.40:9000",
        hostnames=_LOCAL_S3_INTERNAL_HOSTNAMES,
        expected=False,
    ),
    InternalHttpUrlTestCase(
        name="non_string_is_not_eligible",
        value=None,
        hostnames=_LOCAL_S3_INTERNAL_HOSTNAMES,
        expected=False,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_INTERNAL_HTTP_URL,
    ids=[tc.name for tc in TEST_CASES_INTERNAL_HTTP_URL],
)
def test_is_internal_http_url(test_case: InternalHttpUrlTestCase) -> None:
    """Match plain-HTTP URLs whose parsed hostname is an exact internal alias."""
    assert (
        _is_internal_http_url(test_case.value, test_case.hostnames)
        is test_case.expected
    )


_INTERNAL_ENDPOINT_SOURCE = {
    "db": {
        "s3_config": {
            "endpoint_url": "http://local-s3:9000/assets?old=1#fragment",
            "bucket": "assets",
            "access_key": "asset-key",
            "secret_key": "asset-secret",
        },
        "parquet_export": {
            "s3_configs": [
                {"endpoint_url": "http://local-s3:9000/results-a/", "bucket": "a"},
                {
                    "endpoint_url": "http://local-s3:19000/results-b?old=2",
                    "bucket": "b",
                },
                {"endpoint_url": "https://s3.us-west-2.amazonaws.com", "bucket": "x"},
            ],
            "iceberg": {
                "catalog_type": "rest",
                "catalog_uri": "http://nessie:19120/old/path/?ref=dev#fragment",
            },
        },
    }
}

_EXTERNALIZED_ENDPOINT_EXPECTED = {
    "db": {
        "s3_config": {
            "endpoint_url": "http://192.0.2.10:19000",
            "bucket": "assets",
            "access_key": "asset-key",
            "secret_key": "asset-secret",
        },
        "parquet_export": {
            "s3_configs": [
                {"endpoint_url": "http://192.0.2.10:19000", "bucket": "a"},
                {"endpoint_url": "http://192.0.2.10:19000", "bucket": "b"},
                {"endpoint_url": "https://s3.us-west-2.amazonaws.com", "bucket": "x"},
            ],
            "iceberg": {
                "catalog_type": "rest",
                "catalog_uri": "http://192.0.2.10:29120/iceberg",
            },
        },
    }
}

_LOCAL_S3_AND_REST_NESSIE_SOURCE = {
    "db": {
        "s3_config": {"endpoint_url": "http://local-s3:9000", "bucket": "assets"},
        "parquet_export": {
            "s3_configs": [],
            "iceberg": {
                "catalog_type": "rest",
                "catalog_uri": "http://nessie:19120/iceberg",
            },
        },
    }
}

_NON_REST_NESSIE_SOURCE = {
    "db": {
        "parquet_export": {
            "s3_configs": [
                {"endpoint_url": "http://192.0.2.40:9000", "bucket": "routable"},
            ],
            "iceberg": {
                "catalog_type": "sql",
                "catalog_uri": "http://nessie:19120/iceberg",
            },
        }
    }
}

_LOOPBACK_SOURCE = {
    "db": {
        "s3_config": {"endpoint_url": "http://localhost:9000", "bucket": "assets"},
        "parquet_export": {
            "s3_configs": [
                {"endpoint_url": "http://127.0.0.1:19000", "bucket": "a"},
            ],
            "iceberg": {
                "catalog_type": "rest",
                "catalog_uri": "http://localhost:19120/iceberg",
            },
        },
    }
}

_LOOPBACK_EXTERNALIZED_EXPECTED = {
    "db": {
        "s3_config": {"endpoint_url": "http://192.0.2.10:19000", "bucket": "assets"},
        "parquet_export": {
            "s3_configs": [
                {"endpoint_url": "http://192.0.2.10:19000", "bucket": "a"},
            ],
            "iceberg": {
                "catalog_type": "rest",
                "catalog_uri": "http://192.0.2.10:29120/iceberg",
            },
        },
    }
}


@dataclass
class ExternalizeUrlsTestCase:
    """Test case for externalize_internal_service_urls_in_yaml."""

    name: str
    public_s3_endpoint: Optional[str]
    public_nessie_uri: Optional[str]
    source: object
    expected: object
    expected_warning_env_vars: List[str]


TEST_CASES_EXTERNALIZE_URLS: List[ExternalizeUrlsTestCase] = [
    ExternalizeUrlsTestCase(
        name="rewrites_all_internal_values_verbatim",
        public_s3_endpoint="http://192.0.2.10:19000",
        public_nessie_uri="http://192.0.2.10:29120/iceberg",
        source=_INTERNAL_ENDPOINT_SOURCE,
        expected=_EXTERNALIZED_ENDPOINT_EXPECTED,
        expected_warning_env_vars=[],
    ),
    ExternalizeUrlsTestCase(
        name="unset_public_values_retain_internal_values_and_warn",
        public_s3_endpoint=None,
        public_nessie_uri=None,
        source=_LOCAL_S3_AND_REST_NESSIE_SOURCE,
        expected=_LOCAL_S3_AND_REST_NESSIE_SOURCE,
        expected_warning_env_vars=[
            "AODT_PUBLIC_S3_ENDPOINT",
            "AODT_PUBLIC_NESSIE_URI",
        ],
    ),
    ExternalizeUrlsTestCase(
        name="empty_public_values_retain_internal_values_and_warn",
        public_s3_endpoint="",
        public_nessie_uri="",
        source=_LOCAL_S3_AND_REST_NESSIE_SOURCE,
        expected=_LOCAL_S3_AND_REST_NESSIE_SOURCE,
        expected_warning_env_vars=[
            "AODT_PUBLIC_S3_ENDPOINT",
            "AODT_PUBLIC_NESSIE_URI",
        ],
    ),
    ExternalizeUrlsTestCase(
        name="non_rest_nessie_and_routable_ip_are_not_rewritten",
        public_s3_endpoint="http://192.0.2.10:19000",
        public_nessie_uri="http://192.0.2.10:29120/iceberg",
        source=_NON_REST_NESSIE_SOURCE,
        expected=_NON_REST_NESSIE_SOURCE,
        expected_warning_env_vars=[],
    ),
    ExternalizeUrlsTestCase(
        name="localhost_and_loopback_are_rewritten",
        public_s3_endpoint="http://192.0.2.10:19000",
        public_nessie_uri="http://192.0.2.10:29120/iceberg",
        source=_LOOPBACK_SOURCE,
        expected=_LOOPBACK_EXTERNALIZED_EXPECTED,
        expected_warning_env_vars=[],
    ),
]


def _set_optional_env(
    monkeypatch: pytest.MonkeyPatch, name: str, value: Optional[str]
) -> None:
    """Set one environment value, or remove it when the case uses None."""
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_EXTERNALIZE_URLS,
    ids=[tc.name for tc in TEST_CASES_EXTERNALIZE_URLS],
)
def test_externalize_internal_service_urls_in_yaml(
    test_case: ExternalizeUrlsTestCase,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Rewrite only exact internal local-S3/REST-Nessie URLs, or warn when unset."""
    _set_optional_env(
        monkeypatch, "AODT_PUBLIC_S3_ENDPOINT", test_case.public_s3_endpoint
    )
    _set_optional_env(
        monkeypatch, "AODT_PUBLIC_NESSIE_URI", test_case.public_nessie_uri
    )

    with caplog.at_level(logging.WARNING):
        result = externalize_internal_service_urls_in_yaml(
            yaml.safe_dump(test_case.source)
        )

    assert isinstance(result, Success)
    assert yaml.safe_load(result.value) == test_case.expected
    messages = [record.getMessage() for record in caplog.records]
    for env_var in test_case.expected_warning_env_vars:
        assert any(env_var in message for message in messages)


def test_externalize_urls_returns_failure_on_bad_yaml() -> None:
    """Malformed YAML surfaces as Failure instead of a silent crash."""
    result = externalize_internal_service_urls_in_yaml("db: [unclosed")
    assert isinstance(result, Failure)


def test_redact_submitted_sim_config_yaml_redacts_and_externalizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The unified entrypoint both redacts credentials and externalizes URLs."""
    monkeypatch.setenv("AODT_PUBLIC_S3_ENDPOINT", "http://192.0.2.10:19000")
    monkeypatch.setenv("AODT_PUBLIC_NESSIE_URI", "http://192.0.2.10:29120/iceberg")
    source = {
        "db": {
            "s3_config": {
                "endpoint_url": "http://local-s3:9000",
                "bucket": "assets",
                "access_key": "asset-key",
                "secret_key": "asset-secret",
            },
            "parquet_export": {
                "s3_configs": [],
                "iceberg": {
                    "catalog_type": "rest",
                    "catalog_uri": "http://nessie:19120/iceberg",
                },
            },
        }
    }

    result = redact_submitted_sim_config_yaml(yaml.safe_dump(source))
    assert isinstance(result, Success)
    out = yaml.safe_load(result.value)

    assert out["db"]["s3_config"]["endpoint_url"] == "http://192.0.2.10:19000"
    assert out["db"]["s3_config"]["access_key"] == ""
    assert out["db"]["s3_config"]["secret_key"] == ""
    assert out["db"]["parquet_export"]["iceberg"]["catalog_uri"] == (
        "http://192.0.2.10:29120/iceberg"
    )


# =============================================================================
# redact_inline_credentials_in_yaml
# =============================================================================


PathPart = Union[str, int]
YamlPath = Tuple[PathPart, ...]


@dataclass
class RedactInlineCredentialsTestCase:
    """Test case for redact_inline_credentials_in_yaml."""

    name: str
    source: object
    expected_values: List[Tuple[YamlPath, object]]
    absent_paths: List[YamlPath]


TEST_CASES_REDACT_INLINE_CREDENTIALS: List[RedactInlineCredentialsTestCase] = [
    RedactInlineCredentialsTestCase(
        name="db_s3_config_credentials",
        source={
            "db": {
                "sim_id": "demo",
                "s3_config": {
                    "endpoint_url": "http://local-s3:9000",
                    "bucket": "warehouse",
                    "access_key": "AKIA-LITERAL",
                    "secret_key": "raw-secret",
                },
            }
        },
        expected_values=[
            (("db", "s3_config", "access_key"), ""),
            (("db", "s3_config", "secret_key"), ""),
            (("db", "s3_config", "bucket"), "warehouse"),
            (("db", "sim_id"), "demo"),
        ],
        absent_paths=[],
    ),
    RedactInlineCredentialsTestCase(
        name="each_parquet_export_s3_config",
        source={
            "db": {
                "parquet_export": {
                    "s3_configs": [
                        {"bucket": "a", "access_key": "k1", "secret_key": "s1"},
                        {"bucket": "b", "access_key": "k2", "secret_key": "s2"},
                    ]
                }
            }
        },
        expected_values=[
            (
                ("db", "parquet_export", "s3_configs", 0, "access_key"),
                "",
            ),
            (
                ("db", "parquet_export", "s3_configs", 0, "secret_key"),
                "",
            ),
            (
                ("db", "parquet_export", "s3_configs", 1, "access_key"),
                "",
            ),
            (
                ("db", "parquet_export", "s3_configs", 1, "secret_key"),
                "",
            ),
            (("db", "parquet_export", "s3_configs", 0, "bucket"), "a"),
            (("db", "parquet_export", "s3_configs", 1, "bucket"), "b"),
        ],
        absent_paths=[],
    ),
    RedactInlineCredentialsTestCase(
        name="missing_credentials_do_not_invent_keys",
        source={"db": {"sim_id": "demo", "s3_config": {"bucket": "w"}}},
        expected_values=[
            (("db", "s3_config", "bucket"), "w"),
            (("db", "sim_id"), "demo"),
        ],
        absent_paths=[
            ("db", "s3_config", "access_key"),
            ("db", "s3_config", "secret_key"),
        ],
    ),
    RedactInlineCredentialsTestCase(
        name="missing_db_section_returns_valid_yaml",
        source={"sim": {"Scenario": {"default": "x"}}},
        expected_values=[(("sim", "Scenario", "default"), "x")],
        absent_paths=[],
    ),
    RedactInlineCredentialsTestCase(
        name="env_var_placeholders_are_redacted",
        source={
            "db": {
                "s3_config": {
                    "access_key": "${AWS_ACCESS_KEY_ID}",
                    "secret_key": "${AWS_SECRET_ACCESS_KEY}",
                },
                "parquet_export": {
                    "s3_configs": [
                        {
                            "access_key": "${PARQUET_ACCESS_KEY}",
                            "secret_key": "${PARQUET_SECRET_KEY}",
                        }
                    ]
                },
            }
        },
        expected_values=[
            (("db", "s3_config", "access_key"), ""),
            (("db", "s3_config", "secret_key"), ""),
            (
                ("db", "parquet_export", "s3_configs", 0, "access_key"),
                "",
            ),
            (
                ("db", "parquet_export", "s3_configs", 0, "secret_key"),
                "",
            ),
        ],
        absent_paths=[],
    ),
]


def _value_at_path(value: object, path: YamlPath) -> object:
    """Return nested YAML value at path."""
    current = value
    for part in path:
        if isinstance(part, int):
            assert isinstance(current, list)
            current = current[part]
        else:
            assert isinstance(current, dict)
            current = current[part]
    return current


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_REDACT_INLINE_CREDENTIALS,
    ids=[tc.name for tc in TEST_CASES_REDACT_INLINE_CREDENTIALS],
)
def test_redact_inline_credentials_in_yaml(
    test_case: RedactInlineCredentialsTestCase,
) -> None:
    """Verify inline S3 credentials are redacted without changing unrelated data."""
    src = yaml.safe_dump(test_case.source)

    out = redact_inline_credentials_in_yaml(src)
    parsed = yaml.safe_load(out)

    for path, expected in test_case.expected_values:
        assert _value_at_path(parsed, path) == expected

    for path in test_case.absent_paths:
        parent = _value_at_path(parsed, path[:-1])
        assert isinstance(parent, dict)
        assert path[-1] not in parent


# =============================================================================
# SIM_CONFIG_YAML_KEY_NAMES
# =============================================================================


def test_sim_config_yaml_key_names_contains_only_submitted() -> None:
    """Expose only the submitted sim config YAML sidecar filename."""
    assert SIM_CONFIG_YAML_KEY_NAMES.submitted == "sim_config_submitted.yml"
    assert not hasattr(SIM_CONFIG_YAML_KEY_NAMES, "normalized")


# =============================================================================
# _pick_export_s3_config
# =============================================================================


@dataclass
class PickExportS3ConfigTestCase:  # pylint: disable=too-many-instance-attributes
    """Test case for _pick_export_s3_config."""

    name: str
    parquet_export: Optional[SimConfigParquetExport]
    patch_localhost: bool
    patch_converter_failure: bool
    expected_success: bool
    expected_none: bool
    expected_bucket: Optional[str] = None
    expected_endpoint_url: Optional[str] = None
    expected_provider: Optional[S3Provider] = None


TEST_CASES_PICK_EXPORT_S3_CONFIG: List[PickExportS3ConfigTestCase] = [
    PickExportS3ConfigTestCase(
        name="parquet_export_missing",
        parquet_export=None,
        patch_localhost=False,
        patch_converter_failure=False,
        expected_success=True,
        expected_none=True,
    ),
    PickExportS3ConfigTestCase(
        name="s3_configs_empty",
        parquet_export=SimConfigParquetExport(s3_configs=[]),
        patch_localhost=False,
        patch_converter_failure=False,
        expected_success=True,
        expected_none=True,
    ),
    PickExportS3ConfigTestCase(
        name="first_s3_config_from_converter",
        parquet_export=SimConfigParquetExport(
            s3_configs=[
                SimConfigS3(
                    endpoint_url="http://localhost:9000",
                    bucket="results",
                    access_key="k",
                    secret_key="s",
                    provider="S3COMPATIBLE",
                )
            ]
        ),
        patch_localhost=True,
        patch_converter_failure=False,
        expected_success=True,
        expected_none=False,
        expected_bucket="results",
        expected_endpoint_url="http://192.0.2.10:9000",
        expected_provider=S3Provider.S3COMPATIBLE,
    ),
    PickExportS3ConfigTestCase(
        name="invalid_provider_returns_failure",
        parquet_export=SimConfigParquetExport(
            s3_configs=[SimConfigS3(bucket="results", provider="not-a-provider")]
        ),
        patch_localhost=False,
        patch_converter_failure=False,
        expected_success=False,
        expected_none=False,
    ),
    PickExportS3ConfigTestCase(
        name="converter_failure_is_propagated",
        parquet_export=SimConfigParquetExport(
            s3_configs=[SimConfigS3(bucket="results", provider="s3compatible")]
        ),
        patch_localhost=False,
        patch_converter_failure=True,
        expected_success=False,
        expected_none=False,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_PICK_EXPORT_S3_CONFIG,
    ids=[tc.name for tc in TEST_CASES_PICK_EXPORT_S3_CONFIG],
)
def test_pick_export_s3_config(
    test_case: PickExportS3ConfigTestCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Select parquet export S3 config through runtime conversion rules."""
    container = _make_container(asset_prefix="local", scene_url="local/scene.usd")
    container.db.parquet_export = test_case.parquet_export

    if test_case.patch_localhost:
        monkeypatch.setattr(
            "aodt.database.parquet_config_helpers.resolve_localhost_endpoint",
            lambda url: url.replace("localhost", "192.0.2.10"),
        )

    if test_case.patch_converter_failure:
        monkeypatch.setattr(
            "aodt.fetcher.s3_handler.sim_config_parquet_to_parquet_export_config",
            lambda _pe: Failure(-1),
        )

    result = _pick_export_s3_config(container)

    if not test_case.expected_success:
        assert isinstance(result, Failure)
        return

    assert isinstance(result, Success)
    if test_case.expected_none:
        assert result.value is None
        return

    picked = result.value
    assert picked is not None
    assert picked.bucket == test_case.expected_bucket
    assert picked.endpoint_url == test_case.expected_endpoint_url
    assert picked.provider == test_case.expected_provider


# =============================================================================
# upload_sim_config_yaml_to_s3
# =============================================================================


def _yaml_for_upload(sim_id: str, provider: str = "s3compatible") -> str:
    """Return submitted YAML text for upload tests."""
    body = {
        "db": {
            "sim_id": sim_id,
            "s3_config": {
                "bucket": "asset-bucket",
                "access_key": "asset-key",
                "secret_key": "asset-secret",
            },
            "parquet_export": {
                "s3_configs": [
                    {
                        "endpoint_url": "http://local-s3:9000",
                        "bucket": "results",
                        "access_key": "raw-key",
                        "secret_key": "raw-secret",
                        "provider": provider,
                    }
                ]
            },
        }
    }
    return yaml.safe_dump(body)


def _parquet_export_for_upload(
    provider: str = "s3compatible",
    endpoint_url: Optional[str] = "http://local-s3:9000",
) -> SimConfigParquetExport:
    """Return a parquet export config for upload tests."""
    return SimConfigParquetExport(
        s3_configs=[
            SimConfigS3(
                endpoint_url=endpoint_url,
                bucket="results",
                access_key="raw-key",
                secret_key="raw-secret",
                provider=provider,
            )
        ]
    )


def _container_for_upload(
    sim_id: str,
    provider: str = "s3compatible",
    endpoint_url: Optional[str] = "http://local-s3:9000",
) -> SimConfigContainer:
    """Return a sim config container for upload tests."""
    container = _make_container(asset_prefix="local", scene_url="local/scene.usd")
    container.db.sim_id = sim_id
    container.db.parquet_export = _parquet_export_for_upload(provider, endpoint_url)
    return container


@dataclass
class UploadSimConfigYamlSuccessTestCase:
    """Success test case for upload_sim_config_yaml_to_s3."""

    name: str
    provider: str
    endpoint_url: Optional[str]
    expected_submitted_url: str


TEST_CASES_UPLOAD_SIM_CONFIG_YAML_SUCCESS: List[UploadSimConfigYamlSuccessTestCase] = [
    UploadSimConfigYamlSuccessTestCase(
        name="s3compatible_puts_redacted_object_and_returns_http_url",
        provider="s3compatible",
        endpoint_url="http://local-s3:9000",
        expected_submitted_url=(
            "http://local-s3:9000/results/demo-sim/sim_config_submitted.yml"
        ),
    ),
    UploadSimConfigYamlSuccessTestCase(
        name="aws_endpoint_url_still_returns_s3_url",
        provider="aws",
        endpoint_url="https://s3.us-west-2.amazonaws.com",
        expected_submitted_url="s3://results/demo-sim/sim_config_submitted.yml",
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_UPLOAD_SIM_CONFIG_YAML_SUCCESS,
    ids=[tc.name for tc in TEST_CASES_UPLOAD_SIM_CONFIG_YAML_SUCCESS],
)
def test_upload_sim_config_yaml_to_s3_success(
    test_case: UploadSimConfigYamlSuccessTestCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Upload the submitted config YAML sidecar to S3."""
    monkeypatch.delenv("AODT_PUBLIC_S3_ENDPOINT", raising=False)
    monkeypatch.delenv("AODT_PUBLIC_NESSIE_URI", raising=False)
    sim_id = "demo-sim"
    yaml_str = _yaml_for_upload(sim_id, provider=test_case.provider)
    container = _container_for_upload(
        sim_id,
        provider=test_case.provider,
        endpoint_url=test_case.endpoint_url,
    )
    mock_client = MagicMock()

    with patch(
        "aodt.fetcher.s3_handler.S3Config.get_boto3_client",
        return_value=mock_client,
    ):
        result = upload_sim_config_yaml_to_s3(yaml_str, container)

    assert isinstance(result, Success)
    assert isinstance(result.value, SimConfigYamlSidecarUrls)
    assert result.value.submitted == test_case.expected_submitted_url
    assert not hasattr(result.value, "normalized")
    assert mock_client.put_object.call_count == 1

    submitted_kwargs = mock_client.put_object.call_args.kwargs
    assert submitted_kwargs["Bucket"] == "results"
    assert submitted_kwargs["Key"] == (
        f"{sim_id}/{SIM_CONFIG_YAML_KEY_NAMES.submitted}"
    )
    assert submitted_kwargs["ContentType"] == "application/yaml"

    prepared = redact_submitted_sim_config_yaml(yaml_str)
    assert isinstance(prepared, Success)
    expected_yaml = prepared.value
    assert submitted_kwargs["Body"] == expected_yaml.encode("utf-8")

    body_text = submitted_kwargs["Body"].decode("utf-8")
    assert "raw-key" not in body_text
    assert "raw-secret" not in body_text
    assert "asset-key" not in body_text
    assert "asset-secret" not in body_text
    assert "" in body_text


def test_upload_sim_config_yaml_to_s3_uses_externalized_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Upload the prepared sidecar without mutating runtime configuration."""
    sim_id = "externalized-sim"
    yaml_source = {
        "db": {
            "sim_id": sim_id,
            "s3_config": {
                "endpoint_url": "http://local-s3:9000",
                "bucket": "assets",
                "access_key": "asset-key",
                "secret_key": "asset-secret",
            },
            "parquet_export": {
                "s3_configs": [
                    {
                        "endpoint_url": "http://local-s3:9000",
                        "bucket": "results",
                        "access_key": "result-key",
                        "secret_key": "result-secret",
                    }
                ],
                "iceberg": {
                    "catalog_type": "rest",
                    "catalog_uri": "http://nessie:19120/original/?ref=dev",
                },
            },
        }
    }
    yaml_str = yaml.safe_dump(yaml_source)
    container = _container_for_upload(sim_id)
    parquet_export = container.db.parquet_export
    assert parquet_export is not None
    original_runtime_endpoint = parquet_export.s3_configs[0].endpoint_url
    mock_client = MagicMock()
    monkeypatch.setenv("AODT_PUBLIC_S3_ENDPOINT", "http://192.0.2.10:19000")
    monkeypatch.setenv("AODT_PUBLIC_NESSIE_URI", "http://192.0.2.10:29120/iceberg")
    monkeypatch.setattr(
        "aodt.fetcher.s3_handler.S3Config.get_boto3_client",
        lambda _s3_config: mock_client,
    )

    result = upload_sim_config_yaml_to_s3(yaml_str, container)

    assert isinstance(result, Success)
    uploaded = yaml.safe_load(
        mock_client.put_object.call_args.kwargs["Body"].decode("utf-8")
    )
    assert uploaded["db"]["s3_config"]["endpoint_url"] == "http://192.0.2.10:19000"
    assert uploaded["db"]["parquet_export"]["s3_configs"][0]["endpoint_url"] == (
        "http://192.0.2.10:19000"
    )
    assert uploaded["db"]["parquet_export"]["iceberg"]["catalog_uri"] == (
        "http://192.0.2.10:29120/iceberg"
    )
    assert uploaded["db"]["s3_config"]["access_key"] == ""
    assert uploaded["db"]["s3_config"]["secret_key"] == ""
    assert parquet_export.s3_configs[0].endpoint_url == original_runtime_endpoint


@dataclass
class UploadSimConfigYamlSkipFailureTestCase:  # pylint: disable=too-many-instance-attributes
    """Skip/failure test case for upload_sim_config_yaml_to_s3."""

    name: str
    parquet_export: Optional[SimConfigParquetExport]
    patch_redaction_failure: bool
    put_object_raises_client_error: bool
    expected_success: bool
    expected_value_none: bool
    expect_client_requested: bool
    expected_put_call_count: int
    expected_log_substring: str


TEST_CASES_UPLOAD_SIM_CONFIG_YAML_SKIP_FAILURE: List[
    UploadSimConfigYamlSkipFailureTestCase
] = [
    UploadSimConfigYamlSkipFailureTestCase(
        name="skip_when_no_parquet_export",
        parquet_export=None,
        patch_redaction_failure=False,
        put_object_raises_client_error=False,
        expected_success=True,
        expected_value_none=True,
        expect_client_requested=False,
        expected_put_call_count=0,
        expected_log_substring="skipping sim config yaml sidecar upload",
    ),
    UploadSimConfigYamlSkipFailureTestCase(
        name="skip_when_s3_configs_empty",
        parquet_export=SimConfigParquetExport(s3_configs=[]),
        patch_redaction_failure=False,
        put_object_raises_client_error=False,
        expected_success=True,
        expected_value_none=True,
        expect_client_requested=False,
        expected_put_call_count=0,
        expected_log_substring="skipping sim config yaml sidecar upload",
    ),
    UploadSimConfigYamlSkipFailureTestCase(
        name="invalid_parquet_s3_config_returns_failure",
        parquet_export=SimConfigParquetExport(
            s3_configs=[SimConfigS3(bucket="results", provider="not-a-provider")]
        ),
        patch_redaction_failure=False,
        put_object_raises_client_error=False,
        expected_success=False,
        expected_value_none=False,
        expect_client_requested=False,
        expected_put_call_count=0,
        expected_log_substring="failed to build parquet-export s3 config",
    ),
    UploadSimConfigYamlSkipFailureTestCase(
        name="redaction_failure_returns_failure_without_client",
        parquet_export=_parquet_export_for_upload(),
        patch_redaction_failure=True,
        put_object_raises_client_error=False,
        expected_success=False,
        expected_value_none=False,
        expect_client_requested=False,
        expected_put_call_count=0,
        expected_log_substring="failed to prepare submitted sim config yaml sidecar",
    ),
    UploadSimConfigYamlSkipFailureTestCase(
        name="clienterror_returns_failure",
        parquet_export=_parquet_export_for_upload(),
        patch_redaction_failure=False,
        put_object_raises_client_error=True,
        expected_success=False,
        expected_value_none=False,
        expect_client_requested=True,
        expected_put_call_count=1,
        expected_log_substring="failed to upload sim config yaml sidecar",
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_UPLOAD_SIM_CONFIG_YAML_SKIP_FAILURE,
    ids=[tc.name for tc in TEST_CASES_UPLOAD_SIM_CONFIG_YAML_SKIP_FAILURE],
)
def test_upload_sim_config_yaml_to_s3_skip_and_failure(
    test_case: UploadSimConfigYamlSkipFailureTestCase,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Skip upload without export config and fail cleanly on upload errors."""
    monkeypatch.delenv("AODT_PUBLIC_S3_ENDPOINT", raising=False)
    monkeypatch.delenv("AODT_PUBLIC_NESSIE_URI", raising=False)
    sim_id = "demo-sim"
    yaml_str = _yaml_for_upload(sim_id, provider="s3compatible")
    container = _make_container(asset_prefix="local", scene_url="local/scene.usd")
    container.db.sim_id = sim_id
    container.db.parquet_export = test_case.parquet_export
    mock_client = MagicMock()

    if test_case.patch_redaction_failure:
        monkeypatch.setattr(
            "aodt.fetcher.s3_handler.redact_submitted_sim_config_yaml",
            lambda _yaml_str: Failure(-1),
        )

    if test_case.put_object_raises_client_error:
        mock_client.put_object.side_effect = ClientError(
            error_response={"Error": {"Code": "NoSuchBucket", "Message": "no bucket"}},
            operation_name="PutObject",
        )

    with (
        patch(
            "aodt.fetcher.s3_handler.S3Config.get_boto3_client",
            return_value=mock_client,
        ) as mock_get_client,
        caplog.at_level(logging.WARNING),
    ):
        result = upload_sim_config_yaml_to_s3(yaml_str, container)

    if test_case.expected_success:
        assert isinstance(result, Success)
        if test_case.expected_value_none:
            assert result.value is None
    else:
        assert isinstance(result, Failure)

    if test_case.expect_client_requested:
        mock_get_client.assert_called_once()
    else:
        mock_get_client.assert_not_called()

    assert mock_client.put_object.call_count == test_case.expected_put_call_count

    assert any(
        test_case.expected_log_substring in record.getMessage().lower()
        for record in caplog.records
    )


# =============================================================================
# handle_post_cal_sim_config_upload
# =============================================================================


@dataclass
class PostCalSimConfigUploadTestCase:
    """Success test case for handle_post_cal_sim_config_upload."""

    name: str
    cfg_type: str
    expected_filename: str
    expected_yaml_sim_id: str
    expect_cal_section: bool
    cal_beams_codebook_path: Optional[str] = None


_TRAINED_CODEBOOK = "runs/calibration_e2e/Calibrated/Codebooks/RU_1_codebook.csv"

TEST_CASES_POST_CAL_SIM_CONFIG_UPLOAD: List[PostCalSimConfigUploadTestCase] = [
    PostCalSimConfigUploadTestCase(
        name="submitted_writes_redacted_cal_yaml_under_original_sim_id",
        cfg_type="submitted",
        expected_filename="sim_config_submitted_cal.yml",
        expected_yaml_sim_id="demo-sim",
        expect_cal_section=True,
    ),
    PostCalSimConfigUploadTestCase(
        name="calibrated_writes_runnable_yaml_under_calibrated_sim_id",
        cfg_type="calibrated",
        expected_filename="sim_config_calibrated.yml",
        expected_yaml_sim_id="demo-sim_calibrated",
        expect_cal_section=False,
    ),
    PostCalSimConfigUploadTestCase(
        name="submitted_keeps_trained_codebook_path_in_cal_beams",
        cfg_type="submitted",
        expected_filename="sim_config_submitted_cal.yml",
        expected_yaml_sim_id="demo-sim",
        expect_cal_section=True,
        cal_beams_codebook_path=_TRAINED_CODEBOOK,
    ),
    PostCalSimConfigUploadTestCase(
        name="calibrated_stays_runnable_when_a_codebook_was_trained",
        cfg_type="calibrated",
        expected_filename="sim_config_calibrated.yml",
        expected_yaml_sim_id="demo-sim_calibrated",
        expect_cal_section=False,
        cal_beams_codebook_path=_TRAINED_CODEBOOK,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_POST_CAL_SIM_CONFIG_UPLOAD,
    ids=[tc.name for tc in TEST_CASES_POST_CAL_SIM_CONFIG_UPLOAD],
)
def test_handle_post_cal_sim_config_upload_success(
    test_case: PostCalSimConfigUploadTestCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write post-calibration YAML to a temp folder and upload it to S3."""
    container = _make_container(asset_prefix="local", scene_url="local/scene.usd")
    container.db.sim_id = "demo-sim"
    container.db.s3_config = SimConfigS3(
        endpoint_url="http://local-s3:9000",
        bucket="aerial-data",
        access_key="asset-key",
        secret_key="asset-secret",
        provider="s3compatible",
    )
    container.cal = SimConfigCalibration(
        output=CalOutputTarget(folder_key="runs/calibration_e2e"),
    )
    if test_case.cal_beams_codebook_path is not None:
        container.cal.beams = CalBeams(
            codebook=CalBeamsCodebook(path=test_case.cal_beams_codebook_path)
        )
    monkeypatch.setenv("AODT_PUBLIC_S3_ENDPOINT", "http://192.0.2.10:19000")
    monkeypatch.setenv("AODT_PUBLIC_NESSIE_URI", "http://192.0.2.10:29120/iceberg")
    mock_client = MagicMock()
    uploaded_yaml: dict[str, object] = {}

    def capture_upload_folder(
        client: object,
        bucket: str,
        src_dir: str,
        prefix: str,
        max_attempts: int = 3,
    ) -> Success[int]:
        _ = max_attempts
        assert client is mock_client
        assert bucket == "aerial-data"
        assert prefix == "runs/calibration_e2e/"
        yaml_path = Path(src_dir) / test_case.expected_filename
        assert yaml_path.exists()
        uploaded_yaml.update(yaml.safe_load(yaml_path.read_text(encoding="utf-8")))
        return Success(1)

    monkeypatch.setattr(
        "aodt.fetcher.s3_handler.S3Config.get_boto3_client",
        lambda _s3_config: mock_client,
    )
    monkeypatch.setattr(
        "aodt.fetcher.s3_handler.upload_folder_to_s3",
        capture_upload_folder,
    )

    result = handle_post_cal_sim_config_upload(
        container,
        test_case.cfg_type,
        "runs/calibration_e2e/",
    )

    assert isinstance(result, Success)
    db_section = cast(dict[str, object], uploaded_yaml["db"])
    db_s3_config = cast(dict[str, object], db_section["s3_config"])
    sim_section = cast(dict[str, object], uploaded_yaml["sim"])

    assert db_section["sim_id"] == test_case.expected_yaml_sim_id
    assert db_s3_config["endpoint_url"] == "http://local-s3:9000"
    assert db_s3_config["access_key"] == ""
    assert db_s3_config["secret_key"] == ""
    assert ("cal" in uploaded_yaml) is test_case.expect_cal_section
    if test_case.expect_cal_section:
        cal_section = cast(dict[str, object], uploaded_yaml["cal"])
        assert "coordinate_transformer" not in cal_section
        if test_case.cal_beams_codebook_path is not None:
            assert cal_section["beams"] == {
                "codebook": {"path": test_case.cal_beams_codebook_path}
            }
    else:
        bldg_exterior = cast(dict[str, object], sim_section["BldgExterior"])
        bldg_interior = cast(dict[str, object], sim_section["BldgInterior"])
        assert bldg_exterior["default"] == ""
        assert bldg_interior["default"] == ""


# =============================================================================
# upload_folder_to_s3
# =============================================================================


@dataclass
class UploadFolderToS3TestCase:
    """Test case for upload_folder_to_s3 behavior."""

    name: str
    source_kind: str
    upload_side_effect: Optional[list[object]]
    max_attempts: int
    expect_success_count: Optional[int]
    expected_attempted_keys: list[str]
    expected_error_log: Optional[str]


TEST_CASES_UPLOAD_FOLDER_TO_S3 = [
    UploadFolderToS3TestCase(
        name="uploads_all_files",
        source_kind="populated_dir",
        upload_side_effect=None,
        max_attempts=3,
        expect_success_count=2,
        expected_attempted_keys=["calib/run1/a.bin", "calib/run1/sub/b.bin"],
        expected_error_log=None,
    ),
    UploadFolderToS3TestCase(
        name="empty_existing_dir_returns_failure",
        source_kind="empty_dir",
        upload_side_effect=None,
        max_attempts=3,
        expect_success_count=None,
        expected_attempted_keys=[],
        expected_error_log="Upload source directory is empty",
    ),
    UploadFolderToS3TestCase(
        name="missing_dir_fails",
        source_kind="missing_dir",
        upload_side_effect=None,
        max_attempts=3,
        expect_success_count=None,
        expected_attempted_keys=[],
        expected_error_log="not found or not a directory",
    ),
    UploadFolderToS3TestCase(
        name="propagates_file_failure",
        source_kind="single_file_dir",
        upload_side_effect=[Exception("boom")],
        max_attempts=1,
        expect_success_count=None,
        expected_attempted_keys=["calib/run1/a.bin"],
        expected_error_log="Failed to upload",
    ),
]


def _create_upload_folder_source(tmp_path: Path, source_kind: str) -> Path:
    """Create the source directory shape for one upload_folder_to_s3 test case."""
    src = tmp_path / source_kind
    if source_kind == "populated_dir":
        (src / "sub").mkdir(parents=True)
        (src / "a.bin").write_bytes(b"a")
        (src / "sub" / "b.bin").write_bytes(b"b")
    elif source_kind == "empty_dir":
        src.mkdir()
    elif source_kind == "single_file_dir":
        src.mkdir()
        (src / "a.bin").write_bytes(b"a")
    elif source_kind == "missing_dir":
        pass
    else:
        raise ValueError(f"unknown source_kind: {source_kind}")
    return src


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_UPLOAD_FOLDER_TO_S3,
    ids=[tc.name for tc in TEST_CASES_UPLOAD_FOLDER_TO_S3],
)
def test_upload_folder_to_s3(
    test_case: UploadFolderToS3TestCase,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Upload all files under a folder, including empty and failure cases."""
    src = _create_upload_folder_source(tmp_path, test_case.source_kind)
    client = MagicMock()
    if test_case.upload_side_effect is not None:
        client.upload_file.side_effect = test_case.upload_side_effect

    with caplog.at_level(logging.ERROR), patch("aodt.fetcher.s3_handler.time.sleep"):
        result = upload_folder_to_s3(
            client,
            "bucket-x",
            str(src),
            "calib/run1",
            max_attempts=test_case.max_attempts,
        )

    if test_case.expect_success_count is not None:
        match result:
            case Success(value=count):
                assert count == test_case.expect_success_count
            case _:
                pytest.fail(
                    f"expected Success({test_case.expect_success_count}), got {result}"
                )
    else:
        match result:
            case Failure(code=-1):
                pass
            case _:
                pytest.fail(f"expected Failure(-1), got {result}")

    attempted = sorted(
        (call.args[0], call.args[1], call.args[2])
        for call in client.upload_file.call_args_list
    )
    expected_upload_calls = sorted(
        (
            str(src / key.removeprefix("calib/run1/")),
            "bucket-x",
            key,
        )
        for key in test_case.expected_attempted_keys
    )
    assert attempted == expected_upload_calls
    if test_case.expected_error_log:
        assert test_case.expected_error_log in caplog.text


def test_codebook_download_does_not_collide_with_measurement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A codebook key sharing a basename with a measurement lands apart.

    _file_handler keeps only the key's basename, so without a separate
    subdir the codebook download would overwrite the measurement file in
    the shared calibration cache.
    """
    downloads: list[tuple[str, str]] = []

    def _fake_download(_client: object, _bucket: str, key: str, dest: str) -> object:
        downloads.append((key, dest))
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_text(key, encoding="utf-8")
        return Success(None)

    monkeypatch.setattr(s3_handler, "download_s3_file", _fake_download)
    monkeypatch.setattr(
        s3_handler, "_get_cache_dir", lambda base, sim_id: str(tmp_path)
    )

    cal_cfg = SimpleNamespace(
        measurements=[SimpleNamespace(measurement_file="runs/a/measurements/data.csv")],
        beams=SimpleNamespace(
            codebook=SimpleNamespace(path="runs/a/codebooks/data.csv")
        ),
    )
    # pylint: disable-next=protected-access
    result = s3_handler._calibration_handler(
        client=cast(BaseClient, object()),
        s3config=_make_s3_config(),
        cal_cfg=cast("SimConfigCalibration", cal_cfg),
        sim_id="sim1",
    )
    assert isinstance(result, Success)
    meas_dest = cal_cfg.measurements[0].measurement_file
    cb_dest = cal_cfg.beams.codebook.path
    assert meas_dest != cb_dest
    assert Path(meas_dest).read_text(encoding="utf-8") == "runs/a/measurements/data.csv"
    assert Path(cb_dest).read_text(encoding="utf-8") == "runs/a/codebooks/data.csv"


def test_material_files_sharing_a_name_download_apart(tmp_path: Path) -> None:
    """Two listed material files with one file name land in distinct cache files.

    Chained calibration runs each list an association.json; one cache file
    per name would keep only the last download for both entries.
    """
    container = SimConfigContainer()
    keys = [
        "runs/a/Calibrated/Assets/Materials/association.json",
        "runs/b/Calibrated/Assets/Materials/association.json",
    ]
    container.sim.Materials.calibration.assignment = list(keys)
    client = MagicMock()
    result = s3_handler._material_handler(  # pylint: disable=protected-access
        cast(BaseClient, client), _make_s3_config(), container, str(tmp_path)
    )
    assert is_success(result)
    paths = container.sim.Materials.calibration.assignment
    assert len(set(paths)) == 2
    assert [call.args[1] for call in client.download_file.call_args_list] == keys
    assert [call.args[2] for call in client.download_file.call_args_list] == paths
