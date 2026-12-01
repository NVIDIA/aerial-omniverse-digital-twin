# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for S3 uploader."""

import importlib
from pathlib import Path
from typing import Callable
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError
from unittest.mock import MagicMock, patch
from aodt_py.sim_ctrl_interface.models import S3UploadConfig
from aodt_py.sim_ctrl_interface.s3_client import (
    _build_s3_client,
    download_s3_keys_to_dir,
    upload_folder_to_s3,
)

_S3_UPLOADER = importlib.import_module("aodt_py.sim_ctrl_interface.s3_client")
_DEFAULT_S3_ENDPOINT_URL = "http://local-s3:9000"


def _require_assign_meta_rec() -> Callable[[Path], dict[str, str]]:
    """Resolve assign_meta_rec once production wiring exists (TDD red phase otherwise)."""
    fn = getattr(_S3_UPLOADER, "assign_meta_rec", None)
    if fn is None:
        pytest.fail(
            "assign_meta_rec is not defined on aodt_py.sim_ctrl_interface.s3_client "
            "(expected until metadata helper is implemented)"
        )
    return fn


def _make_config(**overrides: object) -> S3UploadConfig:
    """Build an S3UploadConfig with sensible defaults, overridable per-test."""
    defaults = {"bucket": "bucket", "folder_key": "prefix"}
    return S3UploadConfig(**{**defaults, **overrides})  # type: ignore[arg-type]


class TestUploadFolderToS3:
    """Tests for upload_folder_to_s3 with mocked boto3."""

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_upload_folder_success(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """Upload a directory tree; each file gets the correct S3 key."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        sim_dir = tmp_path / "sim"
        sim_dir.mkdir()
        (sim_dir / "master.usd").write_bytes(b"usd data")
        (tmp_path / "extra.txt").write_bytes(b"extra")

        config = _make_config(bucket="bucket", folder_key="maps/job1")
        upload_folder_to_s3(tmp_path, config)
        mock_build.assert_called_once_with(
            endpoint_url=None,
            region_name="us-east-1",
            access_key=None,
            secret_key=None,
        )
        uploaded_keys = sorted(
            call.args[2] for call in mock_client.upload_file.call_args_list
        )
        assert uploaded_keys == [
            "maps/job1/extra.txt",
            "maps/job1/sim/master.usd",
        ]

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_upload_folder_strips_trailing_slash(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """Trailing slash on folder_key does not double-slash the key."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        (tmp_path / "a.bin").write_bytes(b"x")

        config = _make_config(folder_key="prefix/")
        upload_folder_to_s3(tmp_path, config)
        key = mock_client.upload_file.call_args.args[2]
        assert key == "prefix/a.bin"

    def test_upload_folder_not_found(self, tmp_path: Path) -> None:
        """Raise RuntimeError when local directory does not exist."""
        missing = tmp_path / "no_such_dir"
        with pytest.raises(RuntimeError, match="Local directory not found"):
            upload_folder_to_s3(missing, _make_config())

    def test_upload_folder_not_a_directory(self, tmp_path: Path) -> None:
        """Raise RuntimeError when local path is a file, not a directory."""
        a_file = tmp_path / "file.txt"
        a_file.write_bytes(b"data")
        with pytest.raises(RuntimeError, match="not a directory"):
            upload_folder_to_s3(a_file, _make_config())

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_upload_folder_empty_raises(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """Raise RuntimeError when local directory contains no files."""
        with pytest.raises(RuntimeError, match="No files found"):
            upload_folder_to_s3(tmp_path, _make_config())

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_upload_folder_forwards_s3_config_to_client(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """S3UploadConfig endpoint/region forwarded to _build_s3_client."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        (tmp_path / "file.usd").write_bytes(b"usd")

        config = _make_config(
            folder_key="output",
            endpoint_url=_DEFAULT_S3_ENDPOINT_URL,
            region="eu-west-1",
        )
        upload_folder_to_s3(tmp_path, config)
        mock_build.assert_called_once_with(
            endpoint_url=_DEFAULT_S3_ENDPOINT_URL,
            region_name="eu-west-1",
            access_key=None,
            secret_key=None,
        )


    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_upload_folder_partial_failure_reports_all_errors(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """Partial upload failure: all files attempted, error summary raised."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        (tmp_path / "a.usd").write_bytes(b"data_a")
        (tmp_path / "b.usd").write_bytes(b"data_b")
        (tmp_path / "c.usd").write_bytes(b"data_c")

        # Fail on b.usd only
        def _selective_fail(
            local_path: str, bucket: str, key: str, **kwargs: object
        ) -> None:
            if "b.usd" in key:
                raise Exception("connection reset")

        mock_client.upload_file.side_effect = _selective_fail

        config = _make_config(folder_key="output")

        with pytest.raises(RuntimeError, match=r"1/3 file\(s\)") as exc_info:
            upload_folder_to_s3(tmp_path, config)

        assert "b.usd" in str(exc_info.value)
        # a.usd and c.usd should have been attempted (upload_file called 3 times)
        assert mock_client.upload_file.call_count == 3

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_upload_folder_skips_gml_files(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """.gml / .GML files under local_dir are not re-uploaded (they were downloaded inputs)."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        (tmp_path / "master.usd").write_bytes(b"usd")
        (tmp_path / "metadata.json").write_bytes(b"{}")
        staging = tmp_path / "_gml_inputs"
        staging.mkdir()
        (staging / "a.gml").write_bytes(b"<xml/>")
        (staging / "B.GML").write_bytes(b"<xml/>")

        config = _make_config(bucket="bucket", folder_key="maps/job1")
        upload_folder_to_s3(tmp_path, config)

        uploaded_keys = sorted(
            call.args[2] for call in mock_client.upload_file.call_args_list
        )
        assert uploaded_keys == [
            "maps/job1/master.usd",
            "maps/job1/metadata.json",
        ]

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_upload_folder_only_gml_raises_no_files_found(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """A directory containing only .gml files is effectively empty for upload."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        (tmp_path / "only.gml").write_bytes(b"<xml/>")
        (tmp_path / "caps.GML").write_bytes(b"<xml/>")

        with pytest.raises(RuntimeError, match="No files found in local directory"):
            upload_folder_to_s3(tmp_path, _make_config())

        assert mock_client.upload_file.call_count == 0

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_upload_folder_s3_keys_unchanged_and_extra_args_per_file(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """S3 keys preserve the local relative path under folder_key; each upload sets ExtraArgs from the file type."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        (tmp_path / "plain.json").write_bytes(b"[]")
        (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (tmp_path / "gzipped.json").write_bytes(b"\x1f\x8b" + b"payload")
        (tmp_path / "readme.unknown").write_bytes(b"note")

        config = _make_config(bucket="bucket", folder_key="maps/job1")
        upload_folder_to_s3(tmp_path, config)

        keys = sorted(call.args[2] for call in mock_client.upload_file.call_args_list)
        assert keys == [
            "maps/job1/gzipped.json",
            "maps/job1/photo.png",
            "maps/job1/plain.json",
            "maps/job1/readme.unknown",
        ]

        extras_by_key = {
            call.args[2]: call.kwargs.get("ExtraArgs")
            for call in mock_client.upload_file.call_args_list
        }
        # assign_meta_rec adds Cache-Control: no-cache so a map regenerated at
        # the same key is revalidated instead of served stale.
        assert extras_by_key["maps/job1/plain.json"] == {
            "ContentType": "application/json",
            "CacheControl": "no-cache",
        }
        assert extras_by_key["maps/job1/photo.png"] == {
            "ContentType": "image/png",
            "CacheControl": "no-cache",
        }
        assert extras_by_key["maps/job1/gzipped.json"] == {
            "ContentType": "application/json",
            "ContentEncoding": "gzip",
            "CacheControl": "no-cache",
        }
        assert extras_by_key["maps/job1/readme.unknown"] == {
            "ContentType": "application/octet-stream",
            "CacheControl": "no-cache",
        }


class TestBuildS3Client:
    """Tests for _build_s3_client validation and error wrapping."""

    def test_invalid_region_name_raises(self) -> None:
        """Reject empty/blank region names."""
        with pytest.raises(RuntimeError, match="region_name must be non-empty"):
            _build_s3_client(region_name="   ")

    def test_invalid_endpoint_url_raises(self) -> None:
        """Reject malformed endpoint URL values."""
        with pytest.raises(RuntimeError, match="endpoint_url must be a valid http"):
            _build_s3_client(
                endpoint_url="local-s3:9000",
                region_name="us-east-1",
            )

    @patch("aodt_py.sim_ctrl_interface.s3_client.boto3.client")
    def test_boto_client_error_is_wrapped(self, mock_boto_client: MagicMock) -> None:
        """Wrap boto3 client construction failures with RuntimeError."""
        mock_boto_client.side_effect = Exception("boom")

        with pytest.raises(RuntimeError, match="unable to create client"):
            _build_s3_client(
                endpoint_url=_DEFAULT_S3_ENDPOINT_URL,
                region_name="us-east-1",
            )


# Content-Type values must stay aligned with scripts/upload_tiles_s3.sh content_type_for().
_ASSIGN_META_REC_EXTENSION_CASES: list[tuple[str, bytes, dict[str, str]]] = [
    ("tile.json", b"{}", {"ContentType": "application/json", "CacheControl": "no-cache"}),
    ("tile.b3dm", b"b3", {"ContentType": "application/octet-stream", "CacheControl": "no-cache"}),
    ("tile.glb", b"glb", {"ContentType": "model/gltf-binary", "CacheControl": "no-cache"}),
    ("tile.gltf", b"{}", {"ContentType": "model/gltf+json", "CacheControl": "no-cache"}),
    ("tile.terrain", b"qm", {"ContentType": "application/vnd.quantized-mesh", "CacheControl": "no-cache"}),
    ("tile.png", b"\x89PNG\r\n\x1a\n", {"ContentType": "image/png", "CacheControl": "no-cache"}),
    ("tile.jpg", b"\xff\xd8\xff", {"ContentType": "image/jpeg", "CacheControl": "no-cache"}),
    ("tile.jpeg", b"\xff\xd8\xff", {"ContentType": "image/jpeg", "CacheControl": "no-cache"}),
    ("tile.tif", b"II", {"ContentType": "image/tiff", "CacheControl": "no-cache"}),
    ("tile.tiff", b"II", {"ContentType": "image/tiff", "CacheControl": "no-cache"}),
    ("tile.xml", b"<a/>", {"ContentType": "application/xml", "CacheControl": "no-cache"}),
    ("tile.html", b"<html/>", {"ContentType": "text/html", "CacheControl": "no-cache"}),
    ("tile.css", b"a{}", {"ContentType": "text/css", "CacheControl": "no-cache"}),
    ("tile.js", b"void 0", {"ContentType": "application/javascript", "CacheControl": "no-cache"}),
    ("tile.unknown_ext", b"x", {"ContentType": "application/octet-stream", "CacheControl": "no-cache"}),
]


class TestAssignMetaRec:
    """Shell-parity metadata for S3 uploads (see scripts/upload_tiles_s3.sh)."""

    @pytest.mark.parametrize(
        "filename,content,expected_extra",
        _ASSIGN_META_REC_EXTENSION_CASES,
        ids=[c[0] for c in _ASSIGN_META_REC_EXTENSION_CASES],
    )
    def test_extension_content_type_map_matches_shell_script(
        self, tmp_path: Path, filename: str, content: bytes, expected_extra: dict[str, str]
    ) -> None:
        assign_meta_rec = _require_assign_meta_rec()
        path = tmp_path / filename
        path.write_bytes(content)
        assert assign_meta_rec(path) == expected_extra

    @pytest.mark.parametrize(
        "filename,expected_content_type",
        [
            ("data.json", "application/json"),
            ("blob.no_ext", "application/octet-stream"),
        ],
    )
    def test_gzip_magic_prefix_sets_content_encoding(
        self, tmp_path: Path, filename: str, expected_content_type: str
    ) -> None:
        """Gzip magic (1f 8b) matches upload_tiles_s3.sh is_gzipped + attrs order."""
        assign_meta_rec = _require_assign_meta_rec()
        path = tmp_path / filename
        path.write_bytes(b"\x1f\x8b" + b"not-necessarily-valid-gzip-payload")
        assert assign_meta_rec(path) == {
            "ContentType": expected_content_type,
            "CacheControl": "no-cache",
            "ContentEncoding": "gzip",
        }


def _client_error(code: str, http_status: int | None = None) -> ClientError:
    """Build a ClientError mirroring the shape produced by this botocore version."""
    response: dict[str, object] = {"Error": {"Code": code, "Message": code}}
    if http_status is not None:
        response["ResponseMetadata"] = {"HTTPStatusCode": http_status}
    return ClientError(response, "GetObject")


def test_fatal_s3_codes_is_module_level_frozenset() -> None:
    """_FATAL_S3_CODES must live at module scope so both upload and download share it."""
    from aodt_py.sim_ctrl_interface.s3_client import _FATAL_S3_CODES

    assert isinstance(_FATAL_S3_CODES, frozenset)
    expected = {
        "InvalidArgument",
        "AccessDenied",
        "InvalidAccessKeyId",
        "SignatureDoesNotMatch",
        "NoSuchBucket",
        "AccountProblem",
        "InvalidBucketName",
    }
    assert expected <= set(_FATAL_S3_CODES)


class TestDownloadS3KeysToDir:
    """Tests for download_s3_keys_to_dir with mocked boto3."""

    def test_empty_keys_raises_value_error(self, tmp_path: Path) -> None:
        """Rule: input_files must be non-empty."""
        with pytest.raises(ValueError, match=r"(?i)empty|non-empty"):
            download_s3_keys_to_dir([], tmp_path / "stage", _make_config())

    def test_missing_gml_suffix_raises_value_error(self, tmp_path: Path) -> None:
        """Rule: each key must end with .gml and the offender is named."""
        offender = "/inputs/a.txt"
        with pytest.raises(ValueError, match=r"/inputs/a\.txt"):
            download_s3_keys_to_dir([offender], tmp_path / "stage", _make_config())

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_gml_suffix_is_case_insensitive(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """Rule: .GML is accepted (case-insensitive)."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        download_s3_keys_to_dir(
            ["/INPUTS/a.GML"], tmp_path / "stage", _make_config()
        )

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_happy_path_returns_paths_in_input_order(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """Returned list[Path] matches input order; files land at local_dir/<basename>."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        def _write(Bucket: str, Key: str, Filename: str) -> None:
            Path(Filename).write_bytes(b"data-" + Key.encode())

        mock_client.download_file.side_effect = _write

        stage = tmp_path / "stage"
        keys = ["/b/second.gml", "/a/first.gml"]
        result = download_s3_keys_to_dir(
            keys, stage, _make_config(bucket="bucket")
        )

        assert result == [stage / "second.gml", stage / "first.gml"]
        for p in result:
            assert p.exists()
        assert mock_client.download_file.call_count == 2
        call_kwargs = [c.kwargs for c in mock_client.download_file.call_args_list]
        assert call_kwargs[0] == {
            "Bucket": "bucket",
            "Key": "b/second.gml",
            "Filename": str(stage / "second.gml"),
        }
        assert call_kwargs[1] == {
            "Bucket": "bucket",
            "Key": "a/first.gml",
            "Filename": str(stage / "first.gml"),
        }

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_creates_nested_local_dir(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """local_dir is created with parents=True, exist_ok=True."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        def _write(Bucket: str, Key: str, Filename: str) -> None:
            Path(Filename).write_bytes(b"x")

        mock_client.download_file.side_effect = _write

        nested = tmp_path / "deep" / "nested" / "stage"
        assert not nested.exists()

        download_s3_keys_to_dir(["/a.gml"], nested, _make_config())

        assert nested.is_dir()

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_forwards_s3_config_to_client(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """S3UploadConfig fields are forwarded to _build_s3_client like the uploader does."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        config = _make_config(
            folder_key="output",
            endpoint_url=_DEFAULT_S3_ENDPOINT_URL,
            region="eu-west-1",
        )
        download_s3_keys_to_dir(["/a.gml"], tmp_path / "stage", config)

        mock_build.assert_called_once_with(
            endpoint_url=_DEFAULT_S3_ENDPOINT_URL,
            region_name="eu-west-1",
            access_key=None,
            secret_key=None,
        )

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_fatal_access_denied_short_circuits(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """AccessDenied on the first key aborts the loop immediately."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client
        mock_client.download_file.side_effect = _client_error("AccessDenied")

        with pytest.raises(RuntimeError, match="AccessDenied"):
            download_s3_keys_to_dir(
                ["/a.gml", "/b.gml"], tmp_path / "stage", _make_config()
            )

        assert mock_client.download_file.call_count == 1

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_fatal_no_such_bucket_short_circuits(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """NoSuchBucket is infra → RuntimeError, no further keys attempted."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client
        mock_client.download_file.side_effect = _client_error("NoSuchBucket")

        with pytest.raises(RuntimeError, match="NoSuchBucket"):
            download_s3_keys_to_dir(
                ["/a.gml", "/b.gml"], tmp_path / "stage", _make_config()
            )

        assert mock_client.download_file.call_count == 1

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_endpoint_connection_error_raises_runtime_error(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """EndpointConnectionError is infra → RuntimeError immediately."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client
        mock_client.download_file.side_effect = EndpointConnectionError(
            endpoint_url="http://x"
        )

        with pytest.raises(RuntimeError, match=r"(?i)connection"):
            download_s3_keys_to_dir(
                ["/a.gml", "/b.gml"], tmp_path / "stage", _make_config()
            )

        assert mock_client.download_file.call_count == 1

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_no_such_key_is_value_error_after_full_loop(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """NoSuchKey is business → ValueError after all keys attempted."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        stage = tmp_path / "stage"

        def _side_effect(Bucket: str, Key: str, Filename: str) -> None:
            if Key == "b.gml":
                raise _client_error("NoSuchKey", http_status=404)
            Path(Filename).write_bytes(b"x")

        mock_client.download_file.side_effect = _side_effect

        with pytest.raises(ValueError) as exc_info:
            download_s3_keys_to_dir(
                ["/a.gml", "/b.gml"], stage, _make_config()
            )

        assert mock_client.download_file.call_count == 2
        assert "b.gml" in str(exc_info.value)

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_http_404_without_no_such_key_code_is_value_error(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """An HTTP-404 ClientError (even without 'NoSuchKey' code) maps to ValueError."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client
        mock_client.download_file.side_effect = _client_error("404", http_status=404)

        with pytest.raises(ValueError) as exc_info:
            download_s3_keys_to_dir(
                ["/a.gml"], tmp_path / "stage", _make_config()
            )

        assert "a.gml" in str(exc_info.value)

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_non_fatal_client_error_aggregates_into_runtime_error(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """InternalError on one key: all keys still attempted, RuntimeError at the end."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        stage = tmp_path / "stage"

        def _side_effect(Bucket: str, Key: str, Filename: str) -> None:
            if Key == "b.gml":
                raise _client_error("InternalError")
            Path(Filename).write_bytes(b"x")

        mock_client.download_file.side_effect = _side_effect

        with pytest.raises(RuntimeError) as exc_info:
            download_s3_keys_to_dir(
                ["/a.gml", "/b.gml", "/c.gml"], stage, _make_config()
            )

        assert mock_client.download_file.call_count == 3
        assert "b.gml" in str(exc_info.value)

    @patch("aodt_py.sim_ctrl_interface.s3_client._build_s3_client")
    def test_business_error_wins_over_infra_error(
        self, mock_build: MagicMock, tmp_path: Path
    ) -> None:
        """When NoSuchKey and a non-fatal InternalError both occur, ValueError wins."""
        mock_client = MagicMock()
        mock_build.return_value = mock_client

        stage = tmp_path / "stage"

        def _side_effect(Bucket: str, Key: str, Filename: str) -> None:
            if Key == "a.gml":
                raise _client_error("NoSuchKey", http_status=404)
            if Key == "b.gml":
                raise _client_error("InternalError")
            Path(Filename).write_bytes(b"x")

        mock_client.download_file.side_effect = _side_effect

        with pytest.raises(ValueError) as exc_info:
            download_s3_keys_to_dir(
                ["/a.gml", "/b.gml", "/c.gml"], stage, _make_config()
            )

        assert mock_client.download_file.call_count == 3
        assert "a.gml" in str(exc_info.value)
