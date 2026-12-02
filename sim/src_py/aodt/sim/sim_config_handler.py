# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=too-many-lines

"""Handling the --sim-config mode.

The main function is sim_config_handler, which handles the --sim-config mode.
The logic is as follows:
1. create the target DB if not exists. Copy the db_info from src to dst.
2. get stage by restoring src db_content.
3. update stage.
4. save stage to target db_content.
5. return 0 if success, -1 if failure.

"""

from typing import List, Dict, Union, TypeAlias, Type, Any, Optional, Tuple
from dataclasses import dataclass, field, fields
import logging
import time
from pathlib import PurePosixPath
from urllib.parse import urlparse, urlunparse
from omegaconf import OmegaConf
from pxr import Usd, Tf, Sdf
from mobility_model.utils import CoordinateTransformer
from aodt.database import (  # type: ignore[attr-defined]
    DBSettings,
    DBInfo,
)
from aodt.stage.db_reader import (
    restore_stage_from_db,
    save_stage_to_db,
    check_db_exists,
    db_has_sim_results,
    setup_database,
    read_db_info_table,
    clear_existing_sim_result,
    AssetInfoContainer,
)
from aodt.stage.update_prim_attr import (
    ConfigUpdateAttr,
    construct_config_update_attr,
    update_attr_per_attr_group,
    is_stage_valid,
)
from aodt.stage.add_du_ru_ue import (
    ConfigAddDuRuUe,
    construct_config_add_du_ru_ue,
    add_du_ru_ue_prim_per_folder,
    normalize_config_positions_to_cartesian,
)
from aodt.stage.create_db_content import (
    reset_db_content,
)
from aodt.connector.omni_messages import format_timestamp
from aodt.stage.world_reader import get_coordinate_transformer
from aodt.utils import StringVec, dict_to_string_pair_vec  # type: ignore[attr-defined]
from aodt.stage.world_reader import (
    ConfigSpawnZone,
    construct_config_spawn_zone,
    create_spawn_zone_prim_to_stage,
)
from aodt.stage.gis_reader import (
    SCGisContainer,
    parse_sim_config_gis,
    import_geojson,
    add_veg_to_stage,
    resolve_asset_path,
)
from aodt.connector.live_session import check_file_exists
from aodt.fetcher.sim_config_parser import SimConfigS3


@dataclass
class SimConfigDbContainer:
    """Config container for the 'db' section of --sim-config.

    Attributes:
        reset: bool. Set as True to reset the source database db_content.
        scene_url: str (optional). The path to the scene file (.usd).
        db_author: str (optional). The author of the database.
        db_notes: str (optional). The notes of the database.
        opt_in_tables: List[str] (optional). The opt-in tables for the database.
        opt_in_tables_options: Dict[str, str] (optional). The options for the opt-in tables.
    """

    reset: bool
    scene_url: str = ""
    db_author: str = ""
    db_notes: str = ""
    opt_in_tables: List[str] = field(default_factory=list)
    opt_in_tables_options: Dict[str, str] = field(default_factory=dict)
    s3_config: SimConfigS3 = field(default_factory=SimConfigS3)

    def __post_init__(self) -> None:
        """Validate the opt_in_tables_options as a Dict[str, str]."""
        if not isinstance(self.opt_in_tables_options, dict):
            raise TypeError(
                f"opt_in_tables_options must be a Dict[str, str], "
                f"got {type(self.opt_in_tables_options)}"
            )


@dataclass
class SimConfigSimAddContainer:
    """Config container for the 'add' section of --sim-config.

    Attributes:
        position: Dict[str, float] (optional). The position of the prim.
    """

    config_add_du_ru_ue: ConfigAddDuRuUe = field(default_factory=ConfigAddDuRuUe)
    config_spawn_zone: ConfigSpawnZone = field(default_factory=ConfigSpawnZone)


@dataclass
class SimConfigSimContainer:
    """Config container for the 'sim' section of --sim-config.

    Attributes:
        folder: str (optional). The folder name, now supported folders are:
            - "/Scenario"
            - "/DUs"
            - "/RUs"
            - "/UEs"
            - "/Panels"
            - "/Materials"
            - "/World/buildings"
            - "/World/buildings/exterior"
            - "/World/buildings/interior"
            - "/World/scatterers"
            - "/World/spawn_zone"
        asset: str (optional). The asset path for the folder.
        add: ConfigAddDuRuUe (optional). Hold the dataclass for add_du_ru_ue_prim().
        update: List[ConfigUpdateAttr] (optional). Hold the dataclass for update_prim_attributes().
        delete_ids: List[Union[str, int]] (optional). Hold the ids of prims to be deleted.
        active: bool (optional). Whether the config file contains this folder.
    """

    folder: str = ""
    asset: str = ""
    add: SimConfigSimAddContainer = field(default_factory=SimConfigSimAddContainer)
    update: List[ConfigUpdateAttr] = field(default_factory=list)
    delete_ids: List[Union[str, int]] = field(default_factory=list)
    active: bool = False


@dataclass
class SimConfigContainer:
    """Config container for the --sim-config.

    Attributes:
        db: SimConfigDbContainer (optional).
        sim: Dict[str, SimConfigSimContainer] (optional).
        gis: SCGisContainer (optional).
    """

    db: SimConfigDbContainer | None = None
    sim: Dict[str, SimConfigSimContainer] | None = None
    gis: SCGisContainer = field(default_factory=SCGisContainer)


def _parse_db_section_from_sim_config(
    data_db: Dict[str, Union[str, bool]],
) -> SimConfigDbContainer | None:
    """Parse the 'db' section in --sim-config.

    This function will:
    (1) parse the 'db' section to SimConfigDbContainer.
    (2) validate the input config file format.

    Args:
        data_db: Dict[str, Union[str, bool]], 'db' section in --sim-config.

    Returns:
        SimConfigDbContainer on success, None on failure
    """
    try:
        ret_db_config = SimConfigDbContainer(**data_db)  # type: ignore[arg-type]
        return ret_db_config
    except TypeError as e:
        logging.error(f"Error parsing 'db' section from --sim-config: {e}")
        return None


UnionAllConfigs: TypeAlias = Union[
    Type[SimConfigSimContainer],
    Type[SimConfigDbContainer],
]


def _validate_keys_in_config(
    folder: str,
    section_name: str,
    config_keys: List[str],
    dataclass_type: UnionAllConfigs,
) -> bool:
    """Validate that all keys in the config are valid for the dataclass.

    This function is to report error for invalid keys (e.g., typos) and alarm users.
    """
    fields_in_dataclass = {field.name for field in fields(dataclass_type)}
    if not all(key in fields_in_dataclass for key in config_keys):
        logging.error(
            f"For folder '{folder}' and section '{section_name}', "
            f"expected {fields_in_dataclass} from --sim-config, "
            f"but got {config_keys}."
        )
        return False
    return True


def _construct_add_section_from_sim_config(  # type: ignore[explicit-any]
    folder: str, config_detail: Dict[str, Any]
) -> Tuple[SimConfigSimAddContainer, int]:
    sim_config_sim_add_container = SimConfigSimAddContainer()
    if folder in {"/DUs", "/RUs", "/UEs"}:
        config_add_du_ru_ue = construct_config_add_du_ru_ue(
            list_of_dict_for_add=config_detail.get("add", []),
            asset_path=config_detail.get("asset", ""),
            delete_ids=config_detail.get("delete_ids", []),
            folder=folder,
        )
        if config_add_du_ru_ue is None:
            return sim_config_sim_add_container, -1
        sim_config_sim_add_container.config_add_du_ru_ue = config_add_du_ru_ue

    if folder == "/World/spawn_zone" and "add" in config_detail:
        config_spawn_zone, ret = construct_config_spawn_zone(
            asset=config_detail.get("asset", ""),
            add_dict_data=config_detail["add"],
        )
        if ret != 0:
            return sim_config_sim_add_container, -1
        sim_config_sim_add_container.config_spawn_zone = config_spawn_zone

    return sim_config_sim_add_container, 0


def _parse_sim_section_from_sim_config(  # type: ignore[explicit-any]
    data_sim: Dict[str, Any],
) -> Dict[str, SimConfigSimContainer] | None:
    """Parse the 'sim' section in --sim-config.

    Each returned SimConfigSimContainer is validated through dataclass validation.
    """
    sim_config: Dict[str, SimConfigSimContainer] = {
        "/Scenario": SimConfigSimContainer(),
        "/DUs": SimConfigSimContainer(),
        "/RUs": SimConfigSimContainer(),
        "/UEs": SimConfigSimContainer(),
        "/Panels": SimConfigSimContainer(),
        "/Materials": SimConfigSimContainer(),
        "/World/buildings": SimConfigSimContainer(),
        "/World/buildings/exterior": SimConfigSimContainer(),
        "/World/buildings/interior": SimConfigSimContainer(),
        "/World/scatterers": SimConfigSimContainer(),
        "/World/spawn_zone": SimConfigSimContainer(),
    }

    for prim_parent, config_detail in data_sim.items():
        folder = "/" + prim_parent
        if not isinstance(config_detail, dict):
            logging.error(
                f"Expected a YAML object (dict) from --sim-config, got {type(config_detail)}"
            )
            return None
        if folder not in sim_config:
            logging.error(
                f"Unsupported folder: {folder}, supported folders are {sim_config.keys()}"
            )
            return None

        if not _validate_keys_in_config(
            folder=prim_parent,
            section_name="sim",
            config_keys=list(config_detail.keys()),
            dataclass_type=SimConfigSimContainer,
        ):
            return None

        list_of_config_update_attr = construct_config_update_attr(
            config_detail.get("update", [])
        )
        if list_of_config_update_attr is None:
            return None

        sim_config_sim_add_container, ret = _construct_add_section_from_sim_config(
            folder=folder, config_detail=config_detail
        )
        if ret != 0:
            return None

        sim_config[folder] = SimConfigSimContainer(
            folder=folder,
            asset=config_detail.get("asset", ""),
            add=sim_config_sim_add_container,
            update=list_of_config_update_attr,
            delete_ids=config_detail.get("delete_ids", []),
            active=True,
        )

    return sim_config


def import_sim_config(  # noqa: C901, # pylint: disable=too-many-return-statements
    sim_config_path: str,
) -> SimConfigContainer | None:
    """Read and parse the YAML file specified by --sim-config to dataclasses.

    This function will:
    (1) parse the 'sim' section to SimConfigContainer.sim.
    (2) parse the 'db' section to SimConfigContainer.db.
    (3) parse the 'gis' section to SimConfigContainer.gis.
    It is responsible to validate the input config file format.

    Args:
        sim_config_path: str. The path to the YAML file.

    Returns:
        SimConfigContainer on success, None on failure
    """
    start = time.time()
    if not sim_config_path.endswith(".yml") and not sim_config_path.endswith(".yaml"):
        logging.error(
            f"AODT only supports YAML files for --sim-config, please check {sim_config_path}"
        )
        return None

    try:
        data = OmegaConf.to_container(OmegaConf.load(sim_config_path), resolve=True)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Error parsing sim config file: {e}")
        return None

    if not data or not isinstance(data, dict):
        logging.error(
            f"Expected a non-empty YAML object (dict) from --sim-config, got {type(data)}"
        )
        return None

    ret_config_container = SimConfigContainer()

    if "db" in data:
        db_config_from_sim_config = _parse_db_section_from_sim_config(data["db"])
        if db_config_from_sim_config is None:
            logging.error(f"Content of 'db' section in {sim_config_path} is invalid")
            return None
        ret_config_container.db = db_config_from_sim_config

    if "sim" in data:
        sim_config = _parse_sim_section_from_sim_config(data["sim"])
        if sim_config is None:
            logging.error(f"Content of 'sim' section in {sim_config_path} is invalid")
            return None

        ret_config_container.sim = sim_config

    if "gis" in data:
        gis_config, ret = parse_sim_config_gis(data["gis"])
        if ret != 0:
            logging.error(f"Error parsing 'gis' section in {sim_config_path}")
            return None
        ret_config_container.gis = gis_config

    seconds = time.time() - start
    logging.debug(f"Finished importing sim config in {seconds:0.3f} seconds")

    return ret_config_container


def update_prim_attributes(
    stage: Usd.Stage, sim_config_sim: Dict[str, SimConfigSimContainer]
) -> int:
    """Update prim attributes based on 'sim:update' in --sim-config.

    Args:
        stage: Usd.Stage
        sim_config_sim: Dict[str, SimConfigSimContainer]

    Returns:
        int: 0 on success, -1 on failure
    """
    start = time.time()
    folders = [
        "/Scenario",
        "/DUs",
        "/RUs",
        "/UEs",
        "/Panels",
        "/Materials",
        "/World/buildings",
        "/World/buildings/exterior",
        "/World/buildings/interior",
        "/World/spawn_zone",
    ]
    for folder in folders:
        config = sim_config_sim[folder]
        if not config.active or not config.update:
            continue

        for (
            config_update_attr
        ) in config.update:  # config.update is a list of ConfigUpdateAttr
            if (
                update_attr_per_attr_group(
                    stage=stage, folder=folder, config_update_attr=config_update_attr
                )
                != 0
            ):
                logging.error(f"Failed to update attributes for {folder}")
                return -1

    seconds = time.time() - start
    logging.debug(f"Finished updating attributes in {seconds:0.3f} seconds")

    return 0


def add_du_ru_ue_prim(
    stage: Usd.Stage,
    sim_config_sim: Dict[str, SimConfigSimContainer],
    coordinate_transformer: Optional[CoordinateTransformer],
) -> int:
    """Add DU, RU, UE prims into stage from 'sim:add' in --sim-config.

    This function will:
    (1) add du/ru/ue prims into stage .
    (2) Delete existing du/ru/ue prims in stage from 'sim:delete_ids'.

    Args:
        stage: Usd.Stage
        sim_config: Dict[str, SimConfigSimContainer]

    Returns:
        int: 0 on success, -1 on failure
    """
    start = time.time()

    for folder, config in sim_config_sim.items():
        if (
            not config.active
            or not config.add.config_add_du_ru_ue.active
            or folder not in ["/DUs", "/RUs", "/UEs"]
        ):
            continue

        if (
            normalize_config_positions_to_cartesian(
                stage=stage,
                config_positions=config.add.config_add_du_ru_ue.position_waypoints,
                coordinate_transformer=coordinate_transformer,
            )
            != 0
        ):
            logging.error(f"Failed to normalize coordinates to Cartesian for {folder}")
            return -1

        if (
            add_du_ru_ue_prim_per_folder(
                stage=stage, folder=folder, config=config.add.config_add_du_ru_ue
            )
            != 0
        ):
            logging.error(f"Failed to add deployment prims for {folder}")
            return -1
    seconds = time.time() - start
    logging.debug(f"Finished adding deployment prims in {seconds:0.3f} seconds")

    return 0


def add_spawn_zone_prim(
    stage: Usd.Stage,
    sim_config_sim: Dict[str, SimConfigSimContainer],
    coordinate_transformer: Optional[CoordinateTransformer],
) -> int:
    """Add the spawn zone prim to the stage from 'sim:add' in --sim-config."""
    sim_config = sim_config_sim["/World/spawn_zone"]
    if not sim_config.active or not sim_config.add.config_spawn_zone.active:
        return 0

    if (
        create_spawn_zone_prim_to_stage(
            stage, sim_config.add.config_spawn_zone, coordinate_transformer
        )
        != 0
    ):
        logging.error("Failed to add spawn zone prim to the stage")
        return -1

    return 0


def _create_db_if_not_exists(
    db_src: DBSettings,
    sim_config_db: SimConfigDbContainer,
    sim_config_sim: Dict[str, SimConfigSimContainer],
) -> int:
    """Create the source database if it does not exist.

    Args:
        db_src: DBSettings
        sim_config_db: SimConfigDbContainer, 'db' section of --sim-config
        sim_config_sim: Dict[str, SimConfigSimContainer], 'sim' section of --sim-config

    Returns:
        int: 0 on success, -1 on failure
    """
    db_src_exists = check_db_exists(db_src)
    if not db_src_exists:  # create the source database if it does not exist
        allowed_opt_in_tables = {
            "raypaths",
            "cirs",
            "cfrs",
        }
        if not all(
            table in allowed_opt_in_tables for table in sim_config_db.opt_in_tables
        ) or not all(
            table in allowed_opt_in_tables
            for table in sim_config_db.opt_in_tables_options
        ):
            logging.error(
                f"Invalid opt-in tables: {sim_config_db.opt_in_tables}, "
                f"or opt-in tables options: {sim_config_db.opt_in_tables_options},"
                f"allowed opt-in tables: {allowed_opt_in_tables}"
            )
            return -1

        logging.info(
            f"Source database {db_src.address}:{db_src.name}:{db_src.port} "
            "does not exist, creating it..."
        )
        ts = format_timestamp(time.time())
        db_info_insert = DBInfo(
            scene_url=sim_config_db.scene_url,
            scene_timestamp=ts,
            db_author=sim_config_db.db_author,
            db_notes=sim_config_db.db_notes,
            db_timestamp=ts,
            db_schemas_version="1.3.0",
            db_content="",
            du_asset_path=sim_config_sim[
                "/DUs"
            ].asset,  # src_db does not exist, change anyhow
            ru_asset_path=sim_config_sim["/RUs"].asset,
            ue_asset_path=sim_config_sim["/UEs"].asset,
            opt_in_tables=StringVec(sim_config_db.opt_in_tables),
            opt_in_tables_options=dict_to_string_pair_vec(
                sim_config_db.opt_in_tables_options
            ),
        )
        if (
            setup_database(
                db_settings=db_src,
                db_info=db_info_insert,
                restore_session_from_db=False,
                restore_session_db_name="",
            )
            != 0
        ):
            logging.error(
                f"Failed to create source database in {db_src.address}:{db_src.name}:{db_src.port}"
            )
            return -1

        logging.info(
            "Set 'reset' to True in --sim-config since source database does not exist"
        )
        sim_config_db.reset = True

    return 0


def _clear_existing_sim_result_guaranteed(dbs: DBSettings, num_trials: int = 4) -> int:
    """Clear the existing sim result of the database with checks.

    Args:
        db_src: DBSettings

    Returns:
        int: 0 on guaranteed clear, -1 on failure
    """
    try:
        clear_existing_sim_result(dbs)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(
            f"Failed to clear existing sim result in {dbs.address}:{dbs.name} "
            f"with error {e}"
        )
        return -1

    for idx_trials in range(num_trials):
        if not db_has_sim_results(dbs):
            logging.debug(f"Confirmed empty db_content after {idx_trials+1} attempts")
            return 0
        time.sleep(5)
        logging.debug(
            f"Failed to confirm empty db_content after {idx_trials+1} attempts"
        )
    logging.error(
        f"Failed to clear existing sim result in {dbs.address}:{dbs.name} "
        f"after {num_trials} attempts, check the database connection"
    )
    return -1


def _reset_db_content_if_required(
    db_src: DBSettings,
    sim_config_db: SimConfigDbContainer,
    sim_config_sim: Dict[str, SimConfigSimContainer],
) -> int:
    """Reset the db_content of the source database if needed.

    Args:
        db_src: DBSettings
        sim_config_db: SimConfigDbContainer, 'db' section of --sim-config
        sim_config_sim: Dict[str, SimConfigSimContainer], 'sim' section of --sim-config

    Returns:
        int: 0 on success, -1 on failure
    """
    if sim_config_db.reset:  # reset the db_content only if it sim_config_db.reset==True
        logging.info(
            f"Resetting db_content of {db_src.address}:{db_src.name}:{db_src.port} because "
            f"--sim-config: 'db.reset': {sim_config_db.reset}"
        )

        if _clear_existing_sim_result_guaranteed(db_src, num_trials=4) != 0:
            logging.error(
                f"Failed to clear existing sim result in {db_src.address}:{db_src.name}"
            )
            return -1

        asset_info_container = AssetInfoContainer(
            ru_asset_path=sim_config_sim["/RUs"].asset,
            du_asset_path=sim_config_sim["/DUs"].asset,
            ue_asset_path=sim_config_sim["/UEs"].asset,
            vehicle_asset_path=sim_config_sim["/World/scatterers"].asset,
            material_asset_path=sim_config_sim["/Materials"].asset,
            vegetation_asset_path=StringVec(),
            vegetation_material_asset_path="",
        )
        for field_obj in fields(asset_info_container):
            field_name = field_obj.name
            field_value = getattr(asset_info_container, field_name)
            if field_value and not check_file_exists(field_value):  # check if not empty
                logging.error(
                    f"Asset file {field_value} for {field_name} does not exist"
                )
                return -1

        if reset_db_content(dbs=db_src, asset_info=asset_info_container) != 0:
            logging.error(
                f"Failed to refresh database content in "
                f"{db_src.address}:{db_src.name}:{db_src.port}"
            )
            return -1

    return 0


def setup_source_database(
    sim_config_db: SimConfigDbContainer,
    sim_config_sim: Dict[str, SimConfigSimContainer],
    db_src: DBSettings,
) -> int:
    """Set up the source database in the preprocess step.

    This function will:
    (1) create `db_src` if it does not exist.
    (2) reset the db_content of `db_src` if 'reset'=True in the 'db' section of --sim-config

    Args:
        sim_config_db: SimConfigDbContainer, 'db' section of --sim-config
        sim_config_sim: Dict[str, SimConfigSimContainer], 'sim' section of --sim-config
        db_src: DBSettings

    Returns:
        int: 0 on success, -1 on failure
    """
    start = time.time()

    if _create_db_if_not_exists(db_src, sim_config_db, sim_config_sim) != 0:
        return -1

    if _reset_db_content_if_required(db_src, sim_config_db, sim_config_sim) != 0:
        return -1

    seconds = time.time() - start
    logging.debug(f"Finished setting up source database in {seconds:0.3f} seconds")

    return 0


def _update_db_info_from_sim_config(  # noqa: C901 # pylint: disable=too-many-branches
    db_src: DBSettings,
    sim_config_db: Optional[SimConfigDbContainer],
    sim_config_sim: Dict[str, SimConfigSimContainer],
) -> Optional[DBInfo]:
    """Get the db_info from the database and update it with the sim_config_db.

    Args:
        db_src: DBSettings
        sim_config_db: SimConfigDbContainer, 'db' section of --sim-config
        sim_config_sim: Dict[str, SimConfigSimContainer], 'sim' section of --sim-config
    """
    db_info_src, ret = read_db_info_table(db_src)
    if ret != 0:
        logging.error(f"Failed to read database info from {db_src.name}")
        return None

    ts = format_timestamp(time.time())
    db_info_src.scene_timestamp = ts
    db_info_src.db_timestamp = ts

    if sim_config_db:  # use the db_info_src as is
        # override the db_info_src with the sim_config_db
        if sim_config_db.scene_url:
            db_info_src.scene_url = sim_config_db.scene_url
        if sim_config_db.db_author:
            db_info_src.db_author = sim_config_db.db_author
        if sim_config_db.db_notes:
            db_info_src.db_notes = sim_config_db.db_notes
        if sim_config_db.opt_in_tables:
            db_info_src.opt_in_tables = StringVec(sim_config_db.opt_in_tables)
        if sim_config_db.opt_in_tables_options:
            db_info_src.opt_in_tables_options = dict_to_string_pair_vec(
                sim_config_db.opt_in_tables_options
            )

    # override the asset paths if specified in sim_config_sim
    if sim_config_sim["/DUs"].asset:
        db_info_src.du_asset_path = sim_config_sim["/DUs"].asset
    if sim_config_sim["/RUs"].asset:
        db_info_src.ru_asset_path = sim_config_sim["/RUs"].asset
    if sim_config_sim["/UEs"].asset:
        db_info_src.ue_asset_path = sim_config_sim["/UEs"].asset
    if sim_config_sim["/World/scatterers"].asset:
        db_info_src.vehicle_asset_path = sim_config_sim["/World/scatterers"].asset
    if sim_config_sim["/Materials"].asset:
        db_info_src.material_asset_path = sim_config_sim["/Materials"].asset

    # db_content will later be updated in copy_and_update_db_content through save_stage_to_db
    db_info_src.db_content = ""

    return db_info_src


def _update_db_info_from_sim_config_gis(
    db_info_src: DBInfo, sim_config_gis: SCGisContainer
) -> Tuple[DBInfo, int]:
    if not sim_config_gis.vegetation.active:
        return db_info_src, 0
    try:
        if sim_config_gis.vegetation.vegetation_asset_path:
            db_info_src.vegetation_asset_path = StringVec(
                sim_config_gis.vegetation.vegetation_asset_path
            )
        # TODO: remove this file. No need to fix. # pylint: disable=fixme
        # if sim_config_gis.vegetation.material_asset:
        #     db_info_src.vegetation_material_asset_path = (
        #         sim_config_gis.vegetation.material_asset
        #     )
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to update db_info from sim_config_gis: {e}")
        return db_info_src, -1
    return db_info_src, 0


def _update_gis_assets_from_db_info(
    db_info_src: DBInfo, sim_config_gis: SCGisContainer
) -> Tuple[SCGisContainer, int]:
    if not sim_config_gis.vegetation.active:
        return sim_config_gis, 0

    geo_json_url = ""
    # TODO: remove this file. No need to fix. # pylint: disable=fixme
    # material_asset_url = ""

    try:
        # if 1) geojson or 2) material_asset is not set
        # generate default paths from the scene_url
        if (
            not sim_config_gis.vegetation.geojson
            # TODO: remove this check. No need to fix. # pylint: disable=fixme
            # or not sim_config_gis.vegetation.material_asset
        ):
            scene_url = db_info_src.scene_url
            # Parse scene_url to extract components
            # Example: "omniverse://omniverse-server.com/Users/aerial/plateau/tokyo_small.usd"
            parsed_url = urlparse(scene_url)
            scene_path = PurePosixPath(parsed_url.path)

            # Extract home directory (up to and including username directory)
            # For path: /Users/aerial/plateau/tokyo_small.usd
            # Home dir should be: /Users/aerial/
            # TODO: remove this file. No need to fix. # pylint: disable=fixme
            # path_split = parsed_url.path.split("/")
            # TODO: remove this file. No need to fix. # pylint: disable=fixme
            # home_dir_path = PurePosixPath("/".join(path_split[:3]))

            # tokyo_small.usd -> tokyo_small
            map_name = scene_path.stem

            # Create gis_asset_dir_name, e.g. "tokyo_small_assets"
            gis_asset_dir_name = f"{map_name}_assets"

            # Build new path: replace filename with gis_asset_dir_name/autosave_vegetation.geojson
            geo_json_path = (
                scene_path.parent / gis_asset_dir_name / "autosave_vegetation.geojson"
            )

            # Reconstruct the full geo_json_url
            geo_json_url = urlunparse(
                (
                    parsed_url.scheme,
                    parsed_url.netloc,
                    str(geo_json_path),
                    parsed_url.params,
                    parsed_url.query,
                    parsed_url.fragment,
                )
            )
            # TODO: remove this file. No need to fix. # pylint: disable=fixme
            # Reconstruct the full material_asset_url
            # material_asset_url = urlunparse(
            #     (
            #         parsed_url.scheme,
            #         parsed_url.netloc,
            #         str(home_dir_path / "assets" / "vegetation_materials.usda"),
            #         parsed_url.params,
            #         parsed_url.query,
            #         parsed_url.fragment,
            #     )
            # )
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to update gis assets from db_info: {e}")
        return sim_config_gis, -1

    if not sim_config_gis.vegetation.geojson:
        sim_config_gis.vegetation.geojson = [geo_json_url]

    # TODO: remove this file. No need to fix. # pylint: disable=fixme
    # if not sim_config_gis.vegetation.material_asset:
    #     sim_config_gis.vegetation.material_asset = material_asset_url

    return sim_config_gis, 0


def _get_stage_from_db(
    dbs: DBSettings,
    scene_url: str,
) -> Usd.Stage | None:
    """Get the stage from the database.

    This function will:
    (1) open the stage from the database.
    (2) restore the stage from the database.
    (3) return the stage.

    Args:
        dbs: DBSettings
        scene_url: str

    Returns:
        Usd.Stage on success, None on failure
    """
    try:
        # not create from memory for /World/buildings
        stage = Usd.Stage.Open(resolve_asset_path(scene_url))
    except Tf.ErrorException as e:
        logging.error(f"Failed to open stage {scene_url}: {e}")
        return None

    # db_src->db_content has been checked in setup_source_database->reset_db_content
    if restore_stage_from_db(stage, dbs) != 0:
        logging.error(
            f"Failed to restore stage from database in "
            f"{dbs.address}:{dbs.name}:{dbs.port}"
        )
        return None
    return stage


def _preprocess_stage(stage: Usd.Stage) -> int:
    """Preprocess the stage for back compatibility.

    Preprocessing to create required attributes for back compatibility.
    1. Create 'sim:ue:radius' attribute from 'sim:em:sphere_radius' if not exists.

    Args:
        stage: Usd.Stage
    """
    scenario = stage.GetPrimAtPath("/Scenario")
    if not scenario.IsValid():
        logging.error("Did not find /Scenario prim in the stage.")
        return -1

    attr_name = "sim:ue:radius"
    if not scenario.HasAttribute(attr_name):  # old DB use "sim:em:sphere_radius"
        try:
            old_attr_name = "sim:em:sphere_radius"
            logging.warning(
                f"Did not find '{attr_name}' attribute in /Scenario."
                f"Maybe replaying an old DB. Creating it from '{old_attr_name}'"
            )
            sphere_radius_attr: Usd.Attribute = scenario.GetAttribute(old_attr_name)
            ue_radius_attr: Usd.Attribute = scenario.CreateAttribute(
                attr_name, Sdf.ValueTypeNames.Float, True
            )
            ue_radius_attr.Set(sphere_radius_attr.Get())
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(
                f"Failed to create '{attr_name}' attribute from '{old_attr_name}': {e}"
            )
            return -1

    return 0


def copy_and_update_db_content(  # noqa: C901 # pylint: disable=too-many-return-statements
    db_src: DBSettings,
    db_dst: DBSettings,
    scc: SimConfigContainer,
) -> int:
    """Copy and update the db_content of the database from db_src to db_dst.

    Args:
        db_src: DBSettings
        db_dst: DBSettings
        sim_config_sim: Dict[str, SimConfigSimContainer]

    Returns:
        int: 0 on success, -1 on failure
    """
    sim_config_db = scc.db
    sim_config_sim = scc.sim
    sim_config_gis = scc.gis

    if not sim_config_sim:
        logging.error("'sim' section is empty in --sim-config")
        return -1

    db_info_updated = _update_db_info_from_sim_config(
        db_src, sim_config_db, sim_config_sim
    )
    if db_info_updated is None:
        logging.error(f"Failed to update db_info from {db_src.name}")
        return -1

    # update geoJSON and material asset paths if not set in YAML
    sim_config_gis, ret = _update_gis_assets_from_db_info(
        db_info_updated, sim_config_gis
    )
    if ret != 0:
        logging.error("Failed to update gis assets from db_info")
        return -1

    if import_geojson(sim_config_gis.vegetation) != 0:
        logging.error("Failed to import geojson")
        return -1

    # update db_info with the new geoJSON and material asset paths
    db_info_updated, ret = _update_db_info_from_sim_config_gis(
        db_info_updated, sim_config_gis
    )
    if ret != 0:
        logging.error("Failed to update db_info from sim_config_gis")
        return -1

    logging.debug(f"Updated db_info: {db_info_updated}.")

    stage = _get_stage_from_db(db_src, db_info_updated.scene_url)
    if stage is None:
        return -1

    if (
        setup_database(
            db_settings=db_dst,
            db_info=db_info_updated,
            restore_session_from_db=False,
            restore_session_db_name="",
        )
        != 0
    ):
        logging.error(
            f"Failed to set up destination database in "
            f"{db_dst.address}:{db_dst.name}:{db_dst.port}"
        )
        return -1

    coordinate_transformer, ret = get_coordinate_transformer(stage)
    if ret == -1:
        logging.error("Failed to get coordinate transformer from the ground plane prim")
        return -1

    if (
        _preprocess_stage(stage) != 0
        or add_du_ru_ue_prim(stage, sim_config_sim, coordinate_transformer) != 0
        or add_veg_to_stage(stage, sim_config_gis.vegetation) != 0
        or add_spawn_zone_prim(stage, sim_config_sim, coordinate_transformer) != 0
        or update_prim_attributes(stage, sim_config_sim) != 0
    ):
        return -1

    if not is_stage_valid(stage):
        logging.error(
            "Stage is not valid after updates, please check configurations in --sim-config."
        )
        return -1

    if save_stage_to_db(db_dst, stage, num_check_saved=5) != 0:
        logging.error(
            f"Failed to save stage to database at the last step of sim_config_handler, "
            f"check the database connection for {db_dst.address}:{db_dst.name}:{db_dst.port}"
        )
        return -1

    return 0


def sim_config_handler(
    sim_config_path: str, db_src: DBSettings, db_dst: DBSettings
) -> int:
    """Preprocess the --sim-config.

    This function will:
    (1) import the --sim-config
    (2) create the source database if it does not exist.
        - Reset db_content if 'reset' is set to True in the 'db' section of --sim-config.
    (3) copy and update the db_content from db_src to db_dst.

    Args:
        sim_config_path: str

    Returns:
        int: 0 on success, -1 on failure
    """
    logging.debug(f"Handling --sim-config for {sim_config_path}.")
    start = time.time()

    scc = import_sim_config(sim_config_path)
    if scc is None:
        logging.error(f"Failed to import sim config from {sim_config_path}")
        return -1

    if (
        scc.db is not None
        and scc.sim is not None
        and setup_source_database(scc.db, scc.sim, db_src) != 0
    ):
        return -1

    if scc.sim is not None:
        if copy_and_update_db_content(db_src, db_dst, scc) != 0:
            return -1

    seconds = time.time() - start
    logging.debug(f"Finished preprocess sim config in {seconds:0.3f} seconds")

    return 0
