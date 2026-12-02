# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for s3_table_resolver module."""

import logging
from dataclasses import dataclass
from typing import Generator, List, Optional
from unittest.mock import patch, MagicMock
from uuid import uuid4
import pytest
from clickhouse_driver import Client
from pyiceberg.catalog import load_catalog
from aodt.database import (  # type: ignore[attr-defined]
    create_database_and_tables,
    clear_table,
    DBSettings,
    insert_ues,
)
from aodt.mobility import (  # type: ignore[attr-defined]
    User,
    UserVec,
)
from aodt.database.parquet_config import (
    S3Config,
    S3Provider,
    IcebergConfig,
    IcebergCatalogType,
    ParquetExportConfig,
)
from aodt.database.parquet_export_worker import ParquetExportWorker
from aodt.database.s3_table_reader import (
    s3_location_to_http_url,
    s3_file_path_to_http_url,
    _build_filter_where_clause,
    load_s3_table_to_clickhouse,
    read_s3_table,
    ReadS3TableParams,
)
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.database.test_database import create_test_ues


# ---------------------------------------------------------------------------
# s3_location_to_http_url
# ---------------------------------------------------------------------------


@dataclass
class S3LocationToHttpUrlTestCase:
    """Test case for s3_location_to_http_url."""

    name: str
    s3_location: str
    endpoint_url: Optional[str]
    bucket: str
    provider: S3Provider
    region: str
    expected_url: str


TEST_CASES_S3_LOCATION_TO_HTTP_URL = [
    S3LocationToHttpUrlTestCase(
        name="s3compatible_path_style",
        s3_location="s3://sim-data/my_sim/ues",
        endpoint_url="http://local-s3:9000",
        bucket="sim-data",
        provider=S3Provider.S3COMPATIBLE,
        region="us-east-1",
        expected_url="http://local-s3:9000/sim-data/my_sim/ues/",
    ),
    S3LocationToHttpUrlTestCase(
        name="s3compatible_trailing_slash_preserved",
        s3_location="s3://sim-data/my_sim/ues/",
        endpoint_url="http://local-s3:9000",
        bucket="sim-data",
        provider=S3Provider.S3COMPATIBLE,
        region="us-east-1",
        expected_url="http://local-s3:9000/sim-data/my_sim/ues/",
    ),
    S3LocationToHttpUrlTestCase(
        name="s3compatible_endpoint_trailing_slash_stripped",
        s3_location="s3://sim-data/path",
        endpoint_url="http://local-s3:9000/",
        bucket="sim-data",
        provider=S3Provider.S3COMPATIBLE,
        region="us-east-1",
        expected_url="http://local-s3:9000/sim-data/path/",
    ),
    S3LocationToHttpUrlTestCase(
        name="aws_virtual_hosted_style",
        s3_location="s3://sim-data/my_sim/ues",
        endpoint_url=None,
        bucket="sim-data",
        provider=S3Provider.AWS,
        region="us-west-2",
        expected_url="https://sim-data.s3.us-west-2.amazonaws.com/my_sim/ues/",
    ),
]


TEST_CASES_S3_FILE_PATH_TO_HTTP_URL = [
    S3LocationToHttpUrlTestCase(
        name="s3compatible_file_path",
        s3_location="s3://aerial-data/sim123/ues/data/ues.parquet",
        endpoint_url="http://local-s3:9000",
        bucket="aerial-data",
        provider=S3Provider.S3COMPATIBLE,
        region="us-east-1",
        expected_url="http://local-s3:9000/aerial-data/sim123/ues/data/ues.parquet",
    ),
    S3LocationToHttpUrlTestCase(
        name="aws_file_path",
        s3_location="s3://aerial-data/sim123/ues/data/ues.parquet",
        endpoint_url=None,
        bucket="aerial-data",
        provider=S3Provider.AWS,
        region="us-west-2",
        expected_url="https://aerial-data.s3.us-west-2.amazonaws.com/sim123/ues/data/ues.parquet",
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_S3_FILE_PATH_TO_HTTP_URL,
    ids=[tc.name for tc in TEST_CASES_S3_FILE_PATH_TO_HTTP_URL],
)
def test_s3_file_path_to_http_url(test_case: S3LocationToHttpUrlTestCase) -> None:
    """Verify s3:// file paths convert to HTTP URLs without trailing slash."""
    s3_config = S3Config(
        endpoint_url=test_case.endpoint_url,
        bucket=test_case.bucket,
        provider=test_case.provider,
        region=test_case.region,
    )
    result = s3_file_path_to_http_url(test_case.s3_location, s3_config)
    match result:
        case Success(value=url):
            assert url == test_case.expected_url
        case Failure(_):
            pytest.fail(
                f"s3_file_path_to_http_url returned Failure for {test_case.name}"
            )


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_S3_LOCATION_TO_HTTP_URL,
    ids=[tc.name for tc in TEST_CASES_S3_LOCATION_TO_HTTP_URL],
)
def test_s3_location_to_http_url(test_case: S3LocationToHttpUrlTestCase) -> None:
    """Verify s3:// locations are converted to HTTP URLs for ClickHouse icebergS3()."""
    s3_config = S3Config(
        endpoint_url=test_case.endpoint_url,
        bucket=test_case.bucket,
        provider=test_case.provider,
        region=test_case.region,
    )
    result = s3_location_to_http_url(test_case.s3_location, s3_config)
    match result:
        case Success(value=url):
            assert url == test_case.expected_url
        case Failure(_):
            pytest.fail(
                f"s3_location_to_http_url returned Failure for {test_case.name}"
            )


def test_build_filter_where_clause_int_values() -> None:
    """Integer filters are rendered as an IN predicate."""
    result = _build_filter_where_clause({"user_id": [2, 5]})

    assert isinstance(result, Success)
    assert result.value == " WHERE user_id IN (2, 5)"


def test_build_filter_where_clause_string_values_are_escaped() -> None:
    """String filters escape SQL quotes before rendering."""
    result = _build_filter_where_clause({"name": ["O'Brien", "alpha"]})

    assert isinstance(result, Success)
    assert result.value == " WHERE name IN ('O''Brien', 'alpha')"


def test_build_filter_where_clause_invalid_column_rejected() -> None:
    """Invalid filter column identifiers are rejected."""
    result = _build_filter_where_clause({"user_id; DROP TABLE ues": [1]})

    assert isinstance(result, Failure)


def test_read_s3_table_dispatches_rus_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    """The generic S3 table reader dispatches `rus` rows to read_rus."""
    read_calls = []

    class FakeWorker:
        """Small stand-in for ParquetExportWorker used by read_s3_table."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Accept the same constructor shape as ParquetExportWorker."""

        def build_catalog_properties(
            self, iceberg_config: IcebergConfig
        ) -> dict[str, str]:
            """Return fake catalog properties."""
            return {"catalog": iceberg_config.catalog_name}

        def shutdown(self) -> None:
            """Match ParquetExportWorker shutdown interface."""
            return

    def fake_load_s3_table_to_clickhouse(**kwargs: object) -> object:
        assert kwargs["filters"] == {"ID": [1, 2]}
        return Success(DBSettings("clickhouse", "_tmp", 9000))

    def fake_read_rus(dbs: DBSettings) -> object:
        read_calls.append(dbs)
        return ["ru-info"]

    monkeypatch.setattr("aodt.database.s3_table_reader.ParquetExportWorker", FakeWorker)
    monkeypatch.setattr(
        "aodt.database.s3_table_reader.load_s3_table_to_clickhouse",
        fake_load_s3_table_to_clickhouse,
    )
    monkeypatch.setattr("aodt.database.s3_table_reader.read_rus", fake_read_rus)

    params = ReadS3TableParams(
        s3_config=S3Config(endpoint_url="http://local-s3:9000", bucket="aerial-data"),
        iceberg_config=IcebergConfig(),
        db_settings=DBSettings("clickhouse", "sim", 9000),
        table="rus",
        scale=1.0,
        filters={"ID": [1, 2]},
    )

    result: Result[object] = read_s3_table(params)

    assert isinstance(result, Success)
    assert result.value == ["ru-info"]
    assert len(read_calls) == 1
    assert read_calls[0].name == "_tmp"


def test_load_s3_table_to_clickhouse_with_mocked_deps() -> None:
    """Verify load_s3_table_to_clickhouse orchestrates catalog + CH correctly."""
    s3_config = S3Config(
        endpoint_url="http://local-s3:9000",
        bucket="aerial-data",
        access_key="aodtadmin",
        secret_key="aodtadmin",
        provider=S3Provider.S3COMPATIBLE,
    )
    local_dbs = DBSettings("clickhouse", "local_sim", 9000)

    # Build catalog properties the same way the worker does
    iceberg_config = IcebergConfig()
    worker = ParquetExportWorker(
        config=ParquetExportConfig(
            node_id="node0",
            s3_config=s3_config,
            iceberg=iceberg_config,
            max_workers=1,
        ),
        db_settings=local_dbs,
        tables=["ues"],
    )
    catalog_props = worker.build_catalog_properties(iceberg_config)
    worker.shutdown()

    # Mock PyIceberg to return a known file path
    mock_file_task = MagicMock()
    mock_file_task.file.file_path = "s3://aerial-data/local_sim/ues/data/ues.parquet"
    mock_scan = MagicMock()
    mock_scan.plan_files.return_value = [mock_file_task]
    mock_table = MagicMock()
    mock_table.scan.return_value = mock_scan
    mock_catalog = MagicMock()
    mock_catalog.return_value.load_table.return_value = mock_table

    # Mock clickhouse_driver.Client
    mock_ch_client_instance = MagicMock()
    mock_ch_client_class = MagicMock(return_value=mock_ch_client_instance)
    mock_ch_client_instance.__enter__ = MagicMock(return_value=mock_ch_client_instance)
    mock_ch_client_instance.__exit__ = MagicMock(return_value=False)

    def fake_execute(sql: str) -> list[tuple[str, str]]:
        if sql.startswith("DESCRIBE TABLE"):
            return [("ID", "UInt32"), ("height", "Float32")]
        return []

    mock_ch_client_instance.execute.side_effect = fake_execute

    with (
        patch("aodt.database.s3_table_reader.load_catalog", mock_catalog),
        patch("aodt.database.s3_table_reader.ch_Client", mock_ch_client_class),
    ):
        result = load_s3_table_to_clickhouse(
            s3_config=s3_config,
            catalog_properties=catalog_props,
            catalog_name=iceberg_config.catalog_name,
            iceberg_table_name="local_sim.ues",
            local_dbs=local_dbs,
            table="ues",
        )

    match result:
        case Success(value=temp_dbs):
            assert temp_dbs.address == "clickhouse"
            assert temp_dbs.port == 9000
            assert temp_dbs.name.startswith("_s3_import_")
        case Failure(_):
            pytest.fail("load_s3_table_to_clickhouse returned Failure")

    # Verify ClickHouse calls: CREATE DATABASE, CREATE TABLE, INSERT
    calls = [str(c) for c in mock_ch_client_instance.execute.call_args_list]
    assert any("CREATE DATABASE" in c for c in calls)
    assert any("ENGINE = Memory" in c for c in calls)
    assert any("INSERT INTO" in c for c in calls)
    assert any("s3(" in c for c in calls)
    # The insert names the target columns instead of relying on the file's
    # column order, so an extra column in an older file is ignored.
    insert = next(c for c in calls if "INSERT INTO" in c)
    assert "(`ID`, `height`) SELECT `ID`, `height` FROM s3(" in insert


@dataclass
class E2ERoundTripContext:
    """Fixture data for the live S3/Iceberg round-trip test."""

    sim_id: str
    table: str
    scale: float
    s3_config: S3Config
    iceberg_config: IcebergConfig
    db_settings: DBSettings


def _make_round_trip_worker(context: E2ERoundTripContext) -> ParquetExportWorker:
    """Create a worker configured for the round-trip test."""
    return ParquetExportWorker(
        config=ParquetExportConfig(
            node_id="node0",
            s3_config=context.s3_config,
            iceberg=context.iceberg_config,
            max_workers=1,
        ),
        db_settings=context.db_settings,
        tables=[context.table],
    )


def _drop_iceberg_namespace(
    worker: ParquetExportWorker, context: E2ERoundTripContext
) -> None:
    """Drop the now-empty Iceberg namespace used by the round-trip test."""
    try:
        namespace = tuple(context.iceberg_config.database.split("."))
        catalog = load_catalog(
            context.iceberg_config.catalog_name,
            **worker.build_catalog_properties(context.iceberg_config),
        )
        catalog.drop_namespace(namespace)
    except Exception as exc:  # pylint: disable=broad-except
        logging.warning(
            f"Failed to drop Iceberg namespace {context.iceberg_config.database} "
            f"during test cleanup: {exc}"
        )


def _drop_clickhouse_database(db_settings: DBSettings) -> None:
    """Drop the ClickHouse database created for the round-trip test."""
    try:
        with Client(host=db_settings.address, port=db_settings.port) as client:
            client.execute(f"DROP DATABASE IF EXISTS {db_settings.name}")
    except Exception as exc:  # pylint: disable=broad-except
        logging.warning(
            f"Failed to drop ClickHouse database {db_settings.name} "
            f"during test cleanup: {exc}"
        )


def _cleanup_e2e_round_trip(context: E2ERoundTripContext) -> None:
    """Cleanup the external state created by the round-trip test."""
    worker: Optional[ParquetExportWorker] = None
    try:
        worker = _make_round_trip_worker(context)
        if worker.cleanup_previous_run() < 0:
            logging.warning(
                f"Failed to cleanup S3/Iceberg state for sim_id {context.sim_id}"
            )
        _drop_iceberg_namespace(worker, context)
    except Exception as exc:  # pylint: disable=broad-except
        logging.warning(
            f"Failed to cleanup round-trip test state for sim_id {context.sim_id}: {exc}"
        )
    finally:
        if worker is not None:
            worker.shutdown()
        _drop_clickhouse_database(context.db_settings)


@pytest.fixture(name="e2e_round_trip_context")
def fixture_e2e_round_trip_context() -> Generator[E2ERoundTripContext, None, None]:
    """Provide an isolated S3/Iceberg namespace and tear it down afterwards."""
    sim_id = f"asim_test_{uuid4().hex[:8]}"

    context = E2ERoundTripContext(
        sim_id=sim_id,
        table="ues",
        scale=1.0,
        s3_config=S3Config(
            endpoint_url="http://local-s3:9000",
            bucket="aerial-data",
            access_key="aodtadmin",
            secret_key="aodtadmin",
            provider=S3Provider.S3COMPATIBLE,
            nodes=["node0"],
        ),
        iceberg_config=IcebergConfig(
            catalog_type=IcebergCatalogType.REST,
            catalog_uri="http://nessie:19120/iceberg/",
            database=sim_id,
        ),
        db_settings=DBSettings("clickhouse", sim_id, 9000),
    )

    try:
        yield context
    finally:
        _cleanup_e2e_round_trip(context)


# ---------------------------------------------------------------------------
# E2E: insert → export → Iceberg resolve → read back from S3
# ---------------------------------------------------------------------------


def _insert_ues(dbs: DBSettings) -> List[User]:

    exp = create_test_ues()
    scale = 2.0

    assert clear_table(dbs, "ues") == 0
    assert insert_ues(dbs, UserVec(exp), scale) == 0
    return exp


def test_read_s3_table_e2e(
    e2e_round_trip_context: E2ERoundTripContext,
) -> None:
    """E2E round-trip: insert UEs -> export to S3 -> load via Memory table -> read back.

    Requires running ClickHouse, local S3, and Nessie/Iceberg catalog.
    Verifies the full pipeline:
      1. create_database_and_tables + insert_ues populates local ClickHouse
      2. ParquetExportWorker.export_setup_tables exports to S3 + registers in Iceberg
      3. load_s3_table_to_clickhouse resolves files and loads into Memory table
      4. read_ues with local DBSettings reads from the Memory table
      5. Returned UEs match the originals
    """
    context = e2e_round_trip_context

    # -- Step 1: create DB and insert test UEs --
    assert create_database_and_tables(context.db_settings) == 0
    exp = _insert_ues(context.db_settings)

    # -- Step 2: export to S3 + register in Iceberg --
    worker = _make_round_trip_worker(context)
    try:
        exported = worker.export_setup_tables([context.table])
    finally:
        worker.shutdown()
    assert exported >= 1, f"export_setup_tables returned {exported}"

    try:
        # -- Step 3: load from S3 into Memory table --
        read_s3_table_params = ReadS3TableParams(
            s3_config=context.s3_config,
            iceberg_config=context.iceberg_config,
            db_settings=context.db_settings,
            table=context.table,
            scale=context.scale,
        )
        match read_s3_table(read_s3_table_params):
            case Success(value=ues_from_s3):
                assert len(ues_from_s3) == len(exp)
                for ue_from_s3, ue_exp in zip(ues_from_s3, exp):
                    assert ue_from_s3.user_id == ue_exp.user_id
                    assert ue_from_s3.is_manual is ue_exp.is_manual
                    assert ue_from_s3.is_manual_mobility is ue_exp.is_manual_mobility
                    assert ue_from_s3.is_indoor_mobility is ue_exp.is_indoor_mobility
                    assert ue_from_s3.params.radiated_power_w == pytest.approx(
                        ue_exp.params.radiated_power_w
                    )
                    assert ue_from_s3.params.height == pytest.approx(
                        ue_exp.params.height
                    )
            case Failure(code):
                pytest.fail(f"read_s3_table failed with code {code}")
    except Exception as e:  # pylint: disable=broad-except
        pytest.fail(f"Failed to read S3 table: {e}")
