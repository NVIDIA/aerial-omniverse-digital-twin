# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AODT calibration helper panel submodule for calibration."""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    AbstractSet,
    Dict,
    List,
    Tuple,
)

from aodt.connector.omni_messages import StartSimResult
from aodt.fetcher.antenna_prim import PanelPrim
from aodt.fetcher.sim_config_parser import SimConfigContainer
from aodt.stage.antenna_reader import built_in_patterns
from aodt.utils.return_wrapper import Failure, Result, Success


class PPSrc(Enum):
    """Panel pattern source type."""

    PANEL_FILE = "panel_file"
    ELEMENT_FILE_OR_BUILTIN = "element_or_builtin"
    DEFAULT_ASSET = "default_asset"


@dataclass
class PanelPatternInSimCfg:
    """Panel pattern in submitted sim config.

    If pattern_type is PANEL_FILE, read `.panel_file`, otherwise read `.patterns`.
    Attributes:
        pattern_type: Type of pattern source.
        panel_file: Panel file path.
        patterns: List of pattern names. Empty if pattern_type is PANEL_FILE or DEFAULT_ASSET.
    """

    pattern_type: PPSrc = PPSrc.ELEMENT_FILE_OR_BUILTIN
    panel_file: str = ""
    patterns: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class PanelInverseMaps:
    """Per-panel-id inverse mapping derived from ssr.panels x sim_cfg_submitted."""

    pattern_ssr_to_src: Dict[str, str]
    pattern_src_to_type: Dict[str, PPSrc]
    pattern_by_panel_id: Dict[int, PanelPatternInSimCfg]


@dataclass(frozen=True)
class PanelMergeHints:
    """Output-only merge hints for calibration-created panels."""

    panel_excluded_fields_by_id: Dict[int, AbstractSet[str]]
    panel_file_by_panel_id: Dict[int, str]


def restore_panel_prim_antenna_names(
    panel_prims: Dict[int, PanelPrim],
    maps: PanelInverseMaps,
) -> Result[None]:
    """Restore panel prim antenna names to submitted YAML tokens."""
    builtin_names = set(built_in_patterns())
    existing_panel_ids: List[int] = []
    offenders: List[Tuple[int, str]] = []
    restored_by_panel_id: Dict[int, List[str]] = {}

    panel_ids_in_scfg = set(maps.pattern_by_panel_id.keys())

    for panel_id, prim in panel_prims.items():
        if panel_id in panel_ids_in_scfg:
            existing_panel_ids.append(panel_id)
            continue
        restored_names: List[str] = []
        for name in prim.antenna_names:
            if name in builtin_names:
                restored_names.append(name)
                continue
            src_name = maps.pattern_ssr_to_src.get(name)
            if src_name is None:
                offenders.append((panel_id, name))
                continue
            restored_names.append(src_name)
        restored_by_panel_id[panel_id] = restored_names

    has_errors = False
    if existing_panel_ids:
        logging.error(
            f"Calibration touched panel ids {sorted(existing_panel_ids)} in "
            "submitted SimConfig. Calibration should only generate new panels."
        )
        has_errors = True
    if offenders:
        logging.error(
            "Calibration panels reference unknown pattern names: "
            f"{sorted(offenders)}; calibration must reuse built-ins or "
            "existing submitted panel/element files"
        )
        has_errors = True
    if has_errors:
        return Failure(-1)

    for panel_id, restored_names in restored_by_panel_id.items():
        panel_prims[panel_id].antenna_names = restored_names
    return Success(None)


def build_panel_merge_hints(  # noqa: C901
    panel_prims: Dict[int, PanelPrim], maps: PanelInverseMaps
) -> Result[PanelMergeHints]:
    """Build output hints for calibration-created panel add and update groups."""
    builtin_names = set(built_in_patterns())
    panel_excluded_fields_by_id: Dict[int, AbstractSet[str]] = {}
    panel_file_by_panel_id: Dict[int, str] = {}
    unknown_sources: List[Tuple[int, str]] = []
    mixed_sources: List[int] = []

    for panel_id, prim in panel_prims.items():
        panel_file_names: List[str] = []
        has_non_panel_file_source = False
        for name in prim.antenna_names:
            if name in builtin_names:
                has_non_panel_file_source = True
                continue
            source_type = maps.pattern_src_to_type.get(name)
            if source_type is None:
                unknown_sources.append((panel_id, name))
                continue
            if source_type is PPSrc.PANEL_FILE:
                panel_file_names.append(name)
            else:
                has_non_panel_file_source = True

        if not panel_file_names:
            continue
        unique_panel_files = set(panel_file_names)
        if len(unique_panel_files) != 1 or has_non_panel_file_source:
            mixed_sources.append(panel_id)
            continue
        panel_file = next(iter(unique_panel_files))
        panel_file_by_panel_id[panel_id] = panel_file
        panel_excluded_fields_by_id[panel_id] = frozenset({"antenna_names"})

    has_errors = False
    if unknown_sources:
        logging.error(
            "Calibration panels reference unknown restored pattern sources: "
            f"{sorted(unknown_sources)}."
        )
        has_errors = True
    if mixed_sources:
        logging.error(
            "Calibration panels have mixed panel_file sources with other antenna names: "
            f"{sorted(mixed_sources)}; panel_file-backed panels must use one "
            "panel_file source only."
        )
        has_errors = True
    if has_errors:
        return Failure(-1)
    return Success(
        PanelMergeHints(
            panel_excluded_fields_by_id=panel_excluded_fields_by_id,
            panel_file_by_panel_id=panel_file_by_panel_id,
        )
    )


def _build_panel_to_pattern_map(
    sim_cfg_submitted: SimConfigContainer, ssr: StartSimResult
) -> Result[Dict[int, PanelPatternInSimCfg]]:
    """Build mapping from panel ID to its list of patterns in submitted sim config.

    This function is used to build the mapping from panel ID to its list of patterns
    in submitted sim config.
    The mapping is used to restore the panel names in the SSR to the submitted sim config.
    """
    panel_cfgs = sim_cfg_submitted.sim.Panels
    panel2patterns_cfg: Dict[int, PanelPatternInSimCfg] = {}
    for panel_cfg in panel_cfgs.add:
        if panel_cfg.panel_file:
            panel2patterns_cfg[panel_cfg.id] = PanelPatternInSimCfg(
                pattern_type=PPSrc.PANEL_FILE,
                panel_file=panel_cfg.panel_file,
            )
        else:
            panel2patterns_cfg[panel_cfg.id] = PanelPatternInSimCfg(
                pattern_type=PPSrc.DEFAULT_ASSET,
                patterns=[],
            )

    for update_group in panel_cfgs.update:
        raw_antenna_names = update_group.attributes.get("antenna_names", [])
        if not raw_antenna_names:
            continue
        if not isinstance(raw_antenna_names, list) or not all(
            isinstance(name, str) for name in raw_antenna_names
        ):
            logging.error("Panel update antenna_names must be a list of strings.")
            return Failure(-1)
        antenna_names = [name for name in raw_antenna_names if isinstance(name, str)]
        for panel_id in update_group.ids:
            if not isinstance(panel_id, int):
                logging.error(
                    "Panel update antenna_names must use concrete integer ids; "
                    f"got {panel_id!r}."
                )
                return Failure(-1)
            cfg = panel2patterns_cfg.get(panel_id)
            if cfg is None:
                logging.error(
                    f"Invalid submitted SimConfig: panel id {panel_id} is updated "
                    "before being added."
                )
                return Failure(-1)
            cfg.patterns = antenna_names
            cfg.pattern_type = PPSrc.ELEMENT_FILE_OR_BUILTIN
            cfg.panel_file = ""
    if not hasattr(ssr, "panels"):
        logging.error("StartSimResult is missing panels; cannot restore panel names.")
        return Failure(-1)

    return Success(panel2patterns_cfg)


def _normalize_submitted_patterns_for_panel(
    panel_name: str,
    ssr_antenna_names: List[str],
    submitted_patterns: List[str],
) -> Result[List[str]]:
    """Align submitted YAML antenna names with runtime-expanded SSR names.

    The panel deployment path accepts a singleton ``antenna_names`` entry for a
    MIMO panel and repeats it to match the panel element count. Calibration
    inverse mapping compares submitted YAML tokens with SSR/runtime panel names,
    so it must apply the same singleton expansion before building the positional
    mapping. Non-singleton count mismatches remain invalid.
    """
    if len(ssr_antenna_names) == len(submitted_patterns):
        return Success(submitted_patterns)
    if len(submitted_patterns) == 1 and len(ssr_antenna_names) > 1:
        return Success(submitted_patterns * len(ssr_antenna_names))
    logging.error(
        f"Panel `{panel_name}` has {len(ssr_antenna_names)} antenna names,"
        f" but {len(submitted_patterns)} pattern names in submitted SimConfig."
        " Unexpected Error."
    )
    return Failure(-1)


def _build_pattern_maps(
    panel2patterns_cfg: Dict[int, PanelPatternInSimCfg], ssr: StartSimResult
) -> Result[Tuple[Dict[str, str], Dict[str, PPSrc]]]:
    """Build pattern runtime-to-source and source-to-type maps.

    Ignore built-in patterns.
    """
    builtin_patterns = set(built_in_patterns())
    pattern_ssr_to_src: Dict[str, str] = {}
    pattern_src_to_type: Dict[str, PPSrc] = {}
    for panel in ssr.panels:
        panel_id = int(panel.name.split("_")[-1])
        if panel_id not in panel2patterns_cfg:
            logging.error(
                f"Panel ID `{panel_id}` in SSR not found in submitted SimConfig."
                " Unexpected Error."
            )
            return Failure(-1)

        p2p = panel2patterns_cfg[panel_id]
        match p2p.pattern_type:
            case PPSrc.PANEL_FILE:
                pattern_ssr_to_src.update(
                    {pt: p2p.panel_file for pt in panel.antenna_names}
                )
                pattern_src_to_type[p2p.panel_file] = PPSrc.PANEL_FILE
            case PPSrc.DEFAULT_ASSET:
                continue
            case _:
                match _normalize_submitted_patterns_for_panel(
                    panel.name,
                    panel.antenna_names,
                    p2p.patterns,
                ):
                    case Success(value=n_patterns_ssr):
                        pass
                    case _:
                        return Failure(-1)
                for name_ssr, name_cfg in zip(panel.antenna_names, n_patterns_ssr):
                    if name_ssr in builtin_patterns:
                        continue
                    pattern_ssr_to_src.update({name_ssr: name_cfg})
                    pattern_src_to_type[name_cfg] = PPSrc.ELEMENT_FILE_OR_BUILTIN

    return Success((pattern_ssr_to_src, pattern_src_to_type))


def build_panel_inverse_maps(
    ssr: StartSimResult, sim_cfg_submitted: SimConfigContainer
) -> Result[PanelInverseMaps]:
    """Build inverse mapping for panel IDs and pattern names."""
    match _build_panel_to_pattern_map(sim_cfg_submitted, ssr):
        case Success(value=panel2patterns_cfg):
            pass
        case _:
            return Failure(-1)

    match _build_pattern_maps(panel2patterns_cfg, ssr):
        case Success(value=(pattern_ssr_to_src, pattern_src_to_type)):
            pass
        case _:
            return Failure(-1)

    return Success(
        PanelInverseMaps(
            pattern_ssr_to_src=pattern_ssr_to_src,
            pattern_src_to_type=pattern_src_to_type,
            pattern_by_panel_id=panel2patterns_cfg,
        )
    )
