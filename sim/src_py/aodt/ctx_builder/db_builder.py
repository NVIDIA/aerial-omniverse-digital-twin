# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Simulation context builder for static configuration."""

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional
import logging
import os
import time
from aodt.fetcher.sim_config_parser import SimConfigDb
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.stage.db_reader import setup_database
from aodt.connector.omni_messages import format_timestamp
from aodt.database import (  # type: ignore[attr-defined]
    DBInfo,
    DBSettings,
)
from aodt.utils import StringVec, dict_to_string_pair_vec  # type: ignore[attr-defined]
from aodt.database.parquet_config import ParquetExportConfig
from aodt.database.parquet_config_helpers import (
    sim_config_parquet_to_parquet_export_config,
)


@dataclass
# pylint: disable-next=too-many-instance-attributes
class DBContextContainer:
    """Container for database configurations."""

    db_settings: DBSettings  # derived from sim_id, db_host, db_port
    sim_id: str = ""
    db_host: str = ""
    db_port: int = 9000
    db_author: str = ""
    db_notes: str = ""
    opt_in_tables: List[str] = field(default_factory=list)
    opt_in_tables_options: Dict[str, str] = field(default_factory=dict)
    # "process", "thread", or empty for the built-in default (thread).
    worker_mode: str = ""

    parquet_export: Optional[ParquetExportConfig] = None


def _initialize_db(db_cfg: SimConfigDb) -> Result[None]:
    """Initialize the database."""
    try:
        timestamp = format_timestamp(time.time())
        db_info_insert = DBInfo(
            scene_url="",
            scene_timestamp=timestamp,
            db_author=db_cfg.db_author,
            db_notes=db_cfg.db_notes,
            db_timestamp=timestamp,
            db_schemas_version="1.6.0",
            db_content="",
            du_asset_path="",
            ru_asset_path="",
            ue_asset_path="",
            material_asset_path="",
            vehicle_asset_path="",
            vegetation_asset_path=StringVec([]),
            vegetation_material_asset_path="",
            opt_in_tables=StringVec(db_cfg.opt_in_tables),
            opt_in_tables_options=dict_to_string_pair_vec(db_cfg.opt_in_tables_options),
        )

        if (
            setup_database(
                db_settings=DBSettings(db_cfg.db_host, db_cfg.sim_id, db_cfg.db_port),
                db_info=db_info_insert,
                restore_session_from_db=False,
                restore_session_db_name="",
            )
            != 0
        ):
            return Failure(-1)
        return Success(None)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to initialize database: {e}")
        return Failure(-1)


def build_db_context(db_cfg: SimConfigDb) -> Result[DBContextContainer]:
    """Build DBContextContainer from db_cfg."""
    # Allow CLICKHOUSE_URL env var (format: host or host:port) to override
    # the db_host/db_port from the config file. This is used in CI where the
    # ClickHouse service is reachable at a known hostname (e.g. "clickhouse:9000").
    clickhouse_url = os.environ.get("CLICKHOUSE_URL", "")
    if clickhouse_url:
        if ":" in clickhouse_url:
            ch_host, ch_port_str = clickhouse_url.rsplit(":", 1)
            try:
                ch_port = int(ch_port_str)
            except ValueError:
                logging.warning(
                    f"CLICKHOUSE_URL port '{ch_port_str}' is not a valid integer; "
                    f"using port from config ({db_cfg.db_port})"
                )
                ch_port = db_cfg.db_port
        else:
            ch_host = clickhouse_url
            ch_port = db_cfg.db_port
        logging.info(
            f"CLICKHOUSE_URL override: {db_cfg.db_host}:{db_cfg.db_port} -> "
            f"{ch_host}:{ch_port}"
        )
        db_cfg = replace(db_cfg, db_host=ch_host, db_port=ch_port)

    if not db_cfg.sim_id or not db_cfg.db_host or not db_cfg.db_port:
        logging.error(
            f"sim_id, db_host, and db_port are required.\n"
            f"sim_id: {db_cfg.sim_id}\n"
            f"db_host: {db_cfg.db_host}\n"
            f"db_port: {db_cfg.db_port}"
        )
        return Failure(-1)
    try:
        match _initialize_db(db_cfg):
            case Success(value=None):
                pass
            case Failure(code=_):
                return Failure(-1)

        match sim_config_parquet_to_parquet_export_config(db_cfg.parquet_export):
            case Success(value=parquet_export):
                pass
            case Failure(code=_):
                return Failure(-1)

        return Success(
            DBContextContainer(
                sim_id=db_cfg.sim_id,
                db_host=db_cfg.db_host,
                db_port=db_cfg.db_port,
                db_author=db_cfg.db_author,
                db_notes=db_cfg.db_notes,
                opt_in_tables=db_cfg.opt_in_tables,
                opt_in_tables_options=db_cfg.opt_in_tables_options,
                worker_mode=db_cfg.worker_mode,
                db_settings=DBSettings(db_cfg.db_host, db_cfg.sim_id, db_cfg.db_port),
                parquet_export=parquet_export,
            )
        )
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to build DBContextContainer from db_cfg: {e}")
        return Failure(-1)
