# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The 1st layer of the configuration parser.

This layer is responsible for parsing the SimConfig YAML file into a SimConfigContainer object.
"""

from dataclasses import dataclass, field, make_dataclass
import logging
from typing import Any, List, Dict, Union, TypeAlias, Optional
import yaml
from omegaconf import OmegaConf, MISSING
from omegaconf.errors import ConfigKeyError
from aodt.stage.gis_reader import ConfigVegContainer, SceneContainer
from aodt.calibration.models import SimConfigCalibration, _SimConfigCalibrationYaml
from aodt.utils.return_wrapper import Result, Success, Failure, is_success


UpdateId: TypeAlias = Union[int, str]
PosCoordinate: TypeAlias = Dict[str, float]


@dataclass
class Position:
    """Container for position in SimYAML."""

    pos: PosCoordinate = field(default_factory=dict)
    speed: float = 0.0
    pause_duration: float = 0.0
    azimuth_offset: float = 0.0
    arrival_time: float = -1.0


@dataclass
class GPXConfig:
    """Container for GPX source in SimConfig YAML."""

    src: str = ""
    use_pathfinding: bool = True


@dataclass
class UpdateAttrGroup:  # type: ignore[explicit-any]
    """Container for parsing 'update' section of SimConfig YAML file."""

    ids: List[UpdateId] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)  # type: ignore[explicit-any]


@dataclass
class AddNode:
    """Container for parsing 'add' section for RU, UE of SimConfig YAML file."""

    id: int = MISSING
    waypoints: List[Position] = field(default_factory=list)
    position: Position = field(default_factory=Position)
    gpx: GPXConfig = field(default_factory=GPXConfig)


@dataclass
class AddPanel:
    """Container for parsing 'add' section for Panel of SimConfig YAML file."""

    id: int = MISSING
    panel_file: str = ""


@dataclass
class SimConfigBase:
    """Base container for parsing SimConfig YAML file."""

    default: str = ""
    update: List[UpdateAttrGroup] = field(default_factory=list)


@dataclass
class SimConfigNode(SimConfigBase):
    """Container for parsing RU/UE of SimConfig YAML file."""

    add: List[AddNode] = field(default_factory=list)


@dataclass
class SimConfigPanel(SimConfigBase):
    """Container for parsing Panel of SimConfig YAML file."""

    add: List[AddPanel] = field(default_factory=list)


@dataclass
class MaterialCalibrationConfig:
    """Section `sim.Materials.calibration` of SimConfig YAML file.

    The same section exists under `sim.VegetationMaterials`.

    - definition: material files loaded after `default`, in list order. A
      material's id is its position in that load order; a name an earlier
      file already defines is replaced by the later definition and keeps the
      earlier id, so the ids stay unique.
    - assignment: assignment files, each a JSON object
      `{"<GlobalSurfaceHash>": "<material name>"}`; for vegetation the key is
      the instance's `vegetation:MaterialHash`. A name may be any loaded
      material, including the standard ones of `default`. A file may be
      hand-written or exported by the viewer; it does not have to come from a
      calibration run. The files are applied in list order, and for a hash
      present in several files the later file wins; a calibration run appends
      its own file last. A hash with no entry takes the first material of
      `default`, and the load logs a WARNING with the counts per mesh type.
    """

    definition: List[str] = field(default_factory=list)
    assignment: List[str] = field(default_factory=list)


@dataclass
class SimConfigMaterial(SimConfigBase):
    """Container for parsing Material of SimConfig YAML file."""

    calibration: MaterialCalibrationConfig = field(
        default_factory=MaterialCalibrationConfig
    )


@dataclass
class SimConfigSpawnZone(SimConfigBase):
    """Container for parsing SpawnZone of SimConfig YAML file."""

    points_ccw: List[PosCoordinate] = field(default_factory=list)


@dataclass
class SimConfigS3:  # pylint: disable=too-many-instance-attributes
    """Container for one S3 config in parquet_export.s3_configs.

    Maps to aodt.database.parquet_config.S3Config. Use string values for
    provider (e.g. 's3compatible', 'aws') for YAML compatibility.
    """

    endpoint_url: Optional[str] = None
    bucket: str = ""
    nodes: List[str] = field(default_factory=list)
    access_key: Optional[str] = None
    secret_key: Optional[str] = None
    provider: str = "s3compatible"
    region: str = "us-east-1"
    use_ssl: bool = False


@dataclass
class SimConfigIceberg:
    """Container for parquet_export.iceberg (Iceberg catalog config).

    Maps to aodt.database.parquet_config.IcebergConfig. Use string
    catalog_type (e.g. 'sql', 'rest', 'glue', 'hive') for YAML.
    """

    catalog_name: str = "default"
    catalog_uri: str = "sqlite:///iceberg_catalog.db"
    catalog_type: str = "sql"
    database: str = ""
    aws_region: str = ""
    nessie_ref: str = "main"


@dataclass
class SimConfigParquetExport:
    """Container for the 'parquet_export' section (under db or top-level).

    Maps to aodt.database.parquet_config.ParquetExportConfig.

    Attributes:
        s3_configs: One or more S3 configs (endpoint, bucket, credentials).
            Export is enabled when non-empty. Multi-node: one config per node; worker uses first.
        max_workers: Max concurrent export workers per node.
        compression: Parquet compression codec (e.g. "zstd", "snappy", "gzip", "lz4").
        timesteps_per_file: Number of timesteps per Parquet file before flush/upload.
        verify_exports: If True, verify row counts after export.
        iceberg: Optional Iceberg catalog config for table registration.
    """

    s3_configs: List[SimConfigS3] = field(default_factory=list)
    max_workers: int = 2
    compression: str = "zstd"
    timesteps_per_file: int = 100
    verify_exports: bool = True
    iceberg: Optional[SimConfigIceberg] = None


@dataclass
class SimConfigSim:  # pylint: disable=too-many-instance-attributes
    """Container for SimConfig.Sim section."""

    # pylint: disable=invalid-name
    Scenario: SimConfigBase = field(default_factory=SimConfigBase)
    RUs: SimConfigNode = field(default_factory=SimConfigNode)
    UEs: SimConfigNode = field(default_factory=SimConfigNode)
    Panels: SimConfigPanel = field(default_factory=SimConfigPanel)
    Materials: SimConfigMaterial = field(default_factory=SimConfigMaterial)
    VegetationMaterials: SimConfigMaterial = field(default_factory=SimConfigMaterial)
    Scatterers: SimConfigBase = field(default_factory=SimConfigBase)
    BldgExterior: SimConfigBase = field(default_factory=SimConfigBase)
    BldgInterior: SimConfigBase = field(default_factory=SimConfigBase)


@dataclass
class SimConfigDb:
    """Config container for the 'db' section of --sim-config."""

    # pylint: disable=too-many-instance-attributes
    sim_id: str = ""  # simulation ID, used as db_name and identifier
    db_host: str = ""
    db_port: int = 9000
    db_author: str = ""
    db_notes: str = ""
    opt_in_tables: List[str] = field(default_factory=list)
    # Options per opt-in table, e.g. {"raypaths": "full"}.  The client
    # SimConfig always writes this map ("full" unless changed).  A YAML
    # written without it gets the simulation's fallback, raypaths=first:
    # element pair (0, 0) of every path; the setup log names which applied.
    opt_in_tables_options: Dict[str, str] = field(default_factory=dict)
    s3_config: SimConfigS3 = field(default_factory=SimConfigS3)
    parquet_export: Optional[SimConfigParquetExport] = None
    # Where the result-table inserts run: "thread" for worker threads of the
    # simulation process, "process" for forked worker processes (slower, but a
    # fault in an insert does not take the simulation down).  Empty selects
    # the built-in default, thread (aodt.database.db_worker.DEFAULT_WORKER_MODE).
    worker_mode: str = ""

    def __post_init__(self) -> None:
        """Validate the opt_in_tables_options as a Dict[str, str]."""
        if not isinstance(self.opt_in_tables_options, dict):
            raise TypeError(
                f"opt_in_tables_options must be a Dict[str, str], "
                f"got {type(self.opt_in_tables_options)}"
            )


@dataclass
class SimConfigGis:  # pylint: disable=too-many-instance-attributes
    """Config container for the 'gis' section of --sim-config.

    Attributes:
        scene: SceneContainer. The scene configuration.
        vegetation: ConfigVegContainer. The vegetation configuration.
        spawn_zone: SimConfigSpawnZone. The spawn zone configuration.
        bbox_window: List[Position]. The bounding box window configuration.
    """

    scene: SceneContainer = field(default_factory=SceneContainer)
    vegetation: ConfigVegContainer = field(default_factory=ConfigVegContainer)
    spawn_zone: SimConfigSpawnZone = field(default_factory=SimConfigSpawnZone)
    bbox_window: List[PosCoordinate] = field(default_factory=list)


@dataclass
class SimConfigContainer:
    """Container for parsing SimConfig YAML file."""

    db: SimConfigDb = field(default_factory=SimConfigDb)
    sim: SimConfigSim = field(default_factory=SimConfigSim)
    gis: SimConfigGis = field(default_factory=SimConfigGis)
    cal: Optional[SimConfigCalibration] = None


def _yaml_safe_load(text: str) -> object:
    """``yaml.safe_load`` through libyaml's CSafeLoader when PyYAML has it.

    Same documents, same objects: CSafeLoader is the C implementation of the
    SafeLoader.  The pure-python SafeLoader takes about 0.6 s on a 250 KB
    SimConfig (1 110 UEs), the C loader about 0.1 s.
    """
    loader = yaml.CSafeLoader if yaml.__with_libyaml__ else yaml.SafeLoader
    return yaml.load(text, Loader=loader)


_SimConfigContainerYaml = make_dataclass(
    "_SimConfigContainerYaml",
    [("cal", Optional[_SimConfigCalibrationYaml], field(default=None))],
    bases=(SimConfigContainer,),
)


_DEPRECATED_S3_PROVIDERS = ("minio", "")


def validate_db(db: SimConfigDb) -> Result[None]:
    """Reject S3 provider values left over from the MinIO-based local stack.

    An explicit ``provider: minio`` or ``provider: ""`` comes from YAML written
    for the old MinIO service. A missing ``provider`` key is fine: it defaults
    to ``s3compatible``.
    """
    s3_configs = [("db.s3_config", db.s3_config)]
    if db.parquet_export is not None:
        s3_configs += [
            (f"db.parquet_export.s3_configs[{i}]", c)
            for i, c in enumerate(db.parquet_export.s3_configs)
        ]
    for path, s3_config in s3_configs:
        if s3_config.provider.strip().lower() in _DEPRECATED_S3_PROVIDERS:
            logging.error(
                f"{path}.provider is {s3_config.provider!r}. MinIO is no longer "
                "supported by AODT. The default local S3 service is now VersityGW "
                "(Compose service local-s3); use provider: s3compatible, or "
                "regenerate the YAML. Shut down and relaunch the containers "
                "(./deploy/down.sh, ./deploy/up.sh) to run the latest services."
            )
            return Failure(-1)
    return Success(value=None)


def parse_yaml_to_sim_config_container(
    sim_config_yaml_str: str,
) -> Result[SimConfigContainer]:
    """Parse SimConfig YAML file to SimConfigContainer."""
    try:
        schema = OmegaConf.structured(_SimConfigContainerYaml)
        yaml_obj = _yaml_safe_load(sim_config_yaml_str)
        if not yaml_obj:
            logging.error("SimConfig YAML is parsed to None.")
            return Failure(-1)
        if not isinstance(yaml_obj, dict):
            logging.error(
                "SimConfig YAML must be a mapping at the top level, "
                f"got {type(yaml_obj)}"
            )
            return Failure(-1)
        dict_conf = OmegaConf.create(yaml_obj)
        merged_conf = OmegaConf.merge(schema, dict_conf)
        parsed = OmegaConf.to_object(merged_conf)
        if parsed.cal is not None:  # type: ignore[union-attr]
            parsed.cal = parsed.cal.to_native()  # type: ignore[union-attr]
        container = SimConfigContainer(**vars(parsed))
        return (
            Success(value=container)
            if is_success(validate_db(container.db))
            else Failure(-1)
        )
    except yaml.YAMLError:
        logging.exception("Failed to parse SimConfig YAML text.")
        return Failure(-1)
    except ConfigKeyError as e:
        logging.error(
            f"Unknown key {e.full_key or e.key} in SimConfig YAML. "
            "Check for a typo or a deprecated key."
        )
        return Failure(-1)
    except Exception:  # pylint: disable=broad-exception-caught
        logging.exception("Unexpected error while parsing SimConfig YAML.")
        return Failure(-1)
