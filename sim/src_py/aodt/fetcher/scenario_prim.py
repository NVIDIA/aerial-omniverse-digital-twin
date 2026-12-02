# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Handler for AODT Scenario from parsing SimConfigContainer."""

import logging
from typing import Dict, Literal
from pydantic import Field, PrivateAttr, model_validator
from aodt.fetcher.prim_base import (
    PrimBase,
    create_prim_from_asset_file,
    update_prim_from_dict,
)
from aodt.fetcher.sim_config_parser import SimConfigBase
from aodt.utils.return_wrapper import Result, Success, Failure

# Where a scenario attribute got its value, in the words the setup log uses.
ASSET_SOURCE = "the scenario asset"
CONFIG_FILE_SOURCE = "the configuration file"
CLIENT_DEFAULT_SOURCE = "the client default"


class ScenarioPrim(PrimBase):  # type: ignore[explicit-any]
    """Scenario configuration."""

    # Filled by create_scenario_prim; empty for a prim built any other way.
    _attribute_sources: Dict[str, str] = PrivateAttr(default_factory=dict)

    # -------------------------------------------------------------------------
    # Path Visualization
    # -------------------------------------------------------------------------
    pathViz_enableTemperatureColor: bool = Field(  # noqa: N815
        default=True,
        alias="pathViz:enableTemperatureColor",
        description="Enable temperature-based coloring for path visualization",
    )
    pathViz_raysWidth: float = Field(  # noqa: N815
        default=8.0,
        alias="pathViz:raysWidth",
        ge=0.0,
        description="Width of rays in path visualization",
    )

    # -------------------------------------------------------------------------
    # Simulation Batching
    # -------------------------------------------------------------------------
    sim_batches: int = Field(
        default=1,
        alias="sim:batches",
        ge=1,
        le=100000,
        description="Number of simulation batches",
    )

    # -------------------------------------------------------------------------
    # 3GPP Channel Model
    # -------------------------------------------------------------------------
    sim_channel_model_3gpp_enabled: bool = Field(
        default=False,
        alias="sim:channel_model_3gpp:enabled",
    )
    sim_channel_model_3gpp_intersite_distance_m: float = Field(
        default=200.0,
        alias="sim:channel_model_3gpp:intersite_distance_m",
        gt=0.0,
    )
    sim_channel_model_3gpp_min_ru_ue_distance_m: float = Field(
        default=10.0,
        alias="sim:channel_model_3gpp:min_ru_ue_distance_m",
        ge=0.0,
    )
    sim_channel_model_3gpp_num_cells: int = Field(
        default=1,
        alias="sim:channel_model_3gpp:num_cells",
        ge=1,
    )
    sim_channel_model_3gpp_o2i_building_penetration: str = Field(
        default="Low Loss",
        alias="sim:channel_model_3gpp:o2i_building_penetration",
    )
    sim_channel_model_3gpp_o2i_car_penetration: str = Field(
        default="Basic Loss",
        alias="sim:channel_model_3gpp:o2i_car_penetration",
    )
    sim_channel_model_3gpp_path_loss_equation: str = Field(
        default="Standard",
        alias="sim:channel_model_3gpp:path_loss_equation",
    )
    sim_channel_model_3gpp_path_loss_shadowing_enabled: bool = Field(
        default=True,
        alias="sim:channel_model_3gpp:path_loss_shadowing_enabled",
    )
    sim_channel_model_3gpp_scenario: str = Field(
        default="UMi - Street Canyon",
        alias="sim:channel_model_3gpp:scenario",
    )

    # -------------------------------------------------------------------------
    # Simulation Timing
    # -------------------------------------------------------------------------
    sim_duration: float = Field(
        default=1.0,
        alias="sim:duration",
        ge=0.0,
        description="Simulation duration in seconds (0 = slot/symbol mode)",
    )
    sim_interval: float = Field(
        default=1.0,
        alias="sim:interval",
        ge=0.0,
        description="Simulation interval in seconds (0 = slot/symbol mode)",
    )

    # -------------------------------------------------------------------------
    # EM Solver Configuration
    # -------------------------------------------------------------------------
    sim_em_diffuse_type: Literal[0, 1] = Field(
        default=0,
        alias="sim:em:diffuse_type",
        description="EM diffuse type enum value",
    )
    sim_em_interactions: int = Field(
        default=5,
        alias="sim:em:interactions",
        ge=0,
        le=100,
        description="Maximum number of ray interactions/bounces",
    )
    sim_em_max_num_paths_per_ant_pair: int = Field(
        default=1000,
        alias="sim:em:max_num_paths_per_ant_pair",
        ge=1,
        le=5000,
        description="Maximum paths per antenna pair",
    )
    sim_em_rays: int = Field(
        default=500,
        alias="sim:em:rays",
        ge=1,
        le=100000,
        description="Number of rays in thousands",
    )
    sim_em_sphere_radius: float = Field(
        default=2.0,
        alias="sim:em:sphere_radius",
        ge=0.1,
        le=2.0,
        description="RX sphere radius in meters",
    )
    sim_em_vegetation_model: int = Field(
        default=0,
        alias="sim:em:vegetation_model",
        description="Vegetation model enum value",
    )
    sim_em_fast_mode: bool = Field(
        default=True,
        description=(
            "EM solver fast mode (the default): the receiver centres are traced "
            "and the per-antenna-pair records are derived from those centre "
            "paths; false traces every antenna pair at every symbol"
        ),
    )
    sim_em_vram_budget_bytes: int = Field(
        default=0,
        ge=0,
        description=(
            "Solver VRAM planning budget in bytes; zero selects automatic sizing"
        ),
    )
    sim_em_max_num_transmissions: int = Field(
        default=10,
        ge=0,
        le=10,
        description="Maximum number of transmission interactions on a path",
    )
    sim_em_truncation_scope: Literal[0, 1] = Field(
        default=1,
        description="Path-truncation scope enum value (0=Pooled, 1=CommonSet)",
    )
    sim_em_write_truncation_receipts: bool = Field(
        default=True,
        description="Emit slow-mode truncation-receipt diagnostics as INFO logs",
    )
    sim_em_write_cir_angles: bool = Field(
        default=False,
        description=(
            "Accepted for compatibility and not applied: the simulation path "
            "never reads the CIR angle buffers and runs with them off; an "
            "on-demand CIR allocation takes the flag from CIRResultsAllocRequest"
        ),
    )
    sim_em_edge_min_dihedral_deg: float = Field(
        default=5.0,
        ge=1.0,
        le=89.0,
        description=(
            "Smallest angle between two faces, in degrees, that makes their "
            "shared edge a diffracting edge"
        ),
    )
    sim_em_edge_capsule_radius_cm: float = Field(
        default=200.0,
        ge=10.0,
        le=2000.0,
        description=(
            "Radius of the detector cylinder around every diffracting edge "
            "chain, in centimeters"
        ),
    )
    sim_em_truncation_policy: Literal[0, 1, 2] = Field(
        default=2,
        description=(
            "Order in which candidate paths are admitted when the per-pair "
            "cap binds (0=WeightedStable, 1=NonDiffuseFirst, "
            "2=StrongestPower, the solver's own default)"
        ),
    )
    sim_em_rx_sphere_radius_max_cm: float = Field(
        default=500.0,
        ge=0.0,
        description=(
            "Cap of the range-dependent receiver detector window, in "
            "centimeters; 0 keeps the fixed sphere of sim_em_sphere_radius"
        ),
    )
    sim_em_edge_capsule_radius_max_cm: float = Field(
        default=500.0,
        ge=0.0,
        description=(
            "Cap of the range-dependent detector window around a diffracting "
            "edge chain, in centimeters; 0 keeps the fixed radius of "
            "sim_em_edge_capsule_radius_cm"
        ),
    )
    sim_em_aimed_los_rays: Literal[0, 1] = Field(
        default=1,
        description=(
            "One line-of-sight probe per receiver beside the ray lattice "
            "(1=cast the probe, 0=lattice sampling only)"
        ),
    )
    sim_em_relaunch_election: Literal[0, 1] = Field(
        default=1,
        description=(
            "One exact relaunch per discovered interaction chain and receiver "
            "(1=elect the smallest launch rank, 0=relaunch on every crossing)"
        ),
    )
    # The upper bound is the solver's own MAX_NUM_BOUNCES - 1: a chain needs
    # the scatter and then its reflections, so the depth cannot exceed the
    # bounce budget the solver is compiled with.
    sim_em_scatter_first_reflections: int = Field(
        default=1,
        ge=-1,
        le=5,
        description=(
            "Specular reflections after the diffuse scatter that starts a "
            "scatter-first chain (1=one reflection, the solver's own default, "
            "k=up to k of them, -1=any depth within the bounce budget, 0=off)"
        ),
    )
    sim_em_building_contact_tol_cm: float = Field(
        default=20.0,
        ge=0.0,
        description=(
            "Contact tolerance of the building guards, in centimeters; 0 "
            "leaves every piece of a diffracting edge chain a detector"
        ),
    )
    sim_em_building_inside_guard: Literal[0, 1, 2] = Field(
        default=2,
        description=(
            "Inside-building state of a ray that crossed a wall (2=skip the "
            "faces of other building meshes until it leaves the one it "
            "entered and read a wall drawn twice as one, 1=the same without "
            "that party-wall rule, 0=off)"
        ),
    )
    sim_em_keller_exact_children: Literal[0, 1] = Field(
        default=1,
        description=(
            "Exact diffraction children toward the receivers at every "
            "diffraction record (1=solve them, the solver's own default, "
            "0=the sampled diffraction fan only)"
        ),
    )
    sim_em_diffraction_coefficient: Literal[0, 1] = Field(
        default=1,
        description=(
            "Wedge diffraction coefficient of every diffraction record "
            "(1=exact weights, the solver's own default, 0=weight free)"
        ),
    )
    # The bounds are the solver's: -1, or up to its MAX_NUM_BOUNCES - 1
    # reflections before the diffuse scatter that ends the chain.
    sim_em_diffuse_after_reflections: int = Field(
        default=-1,
        ge=-1,
        le=5,
        description=(
            "Specular reflections a chain may carry before a wall hit ends it "
            "in one diffuse scatter (-1=any depth within the bounce budget, "
            "the solver's own default, 0=the first surface hit only, k=up to "
            "k reflections)"
        ),
    )

    # -------------------------------------------------------------------------
    # UE Configuration
    # -------------------------------------------------------------------------
    sim_ue_panel_type: int = Field(
        default=1,
        alias="sim:ue:panel_type",
    )
    sim_ue_batch_drop_radius: float = Field(
        default=10.0,
        alias="sim:ue:batch_drop_radius",
        ge=0.0,
    )
    sim_ue_max_speed: float = Field(
        default=2.5,
        alias="sim:ueMaxSpeed",
        ge=0.0,
        le=140.0,
        description="Maximum UE speed in m/s",
    )
    sim_ue_min_speed: float = Field(
        default=1.5,
        alias="sim:ueMinSpeed",
        ge=0.0,
        le=140.0,
        description="Minimum UE speed in m/s",
    )

    # -------------------------------------------------------------------------
    # Simulation Modes and Flags
    # -------------------------------------------------------------------------
    sim_enable_wideband: bool = Field(
        default=False,
        alias="sim:enable_wideband",
    )
    sim_enable_dynamic_scattering: bool = Field(
        default=False,
        alias="sim:enable_dynamic_scattering",
    )
    sim_is_seeded: bool = Field(
        default=False,
        alias="sim:is_seeded",
    )
    sim_seed: int = Field(
        default=0,
        alias="sim:seed",
        ge=0,
    )
    sim_mobility: int = Field(
        default=0,
        alias="sim:mobility",
    )
    sim_simulation_mode: Literal[0, 1] = Field(
        default=0,
        alias="sim:simulation_mode",
    )

    # -------------------------------------------------------------------------
    # User Counts
    # -------------------------------------------------------------------------
    sim_num_procedural_ues: int = Field(
        default=0,
        alias="sim:num_procedural_ues",
        ge=0,
        le=1000000,
    )
    sim_num_users: int = Field(
        default=0,
        alias="sim:num_users",
        ge=0,
    )
    sim_perc_indoor_procedural_ues: float = Field(
        default=0.0,
        alias="sim:perc_indoor_procedural_ues",
        ge=0.0,
        le=100.0,
    )

    # -------------------------------------------------------------------------
    # Playback Control
    # -------------------------------------------------------------------------
    sim_pause: int = Field(default=0, alias="sim:pause")
    sim_play: int = Field(default=0, alias="sim:play")
    sim_stop: int = Field(default=1, alias="sim:stop")

    # -------------------------------------------------------------------------
    # Slot/Symbol Mode
    # -------------------------------------------------------------------------
    sim_samples_per_slot: Literal[0, 1, 14] = Field(
        default=1,
        alias="sim:samples_per_slot",
    )
    sim_slots_per_batch: int = Field(
        default=0,
        alias="sim:slots_per_batch",
        ge=0,
        le=100000000,
    )

    # -------------------------------------------------------------------------
    # Panel Types
    # -------------------------------------------------------------------------
    sim_gnb_panel_type: int = Field(
        default=2,
        alias="sim:gnb:panel_type",
    )

    # -------------------------------------------------------------------------
    # Urban Mobility
    # -------------------------------------------------------------------------
    um_enable_urban_mobility: bool = Field(
        default=False,
        alias="um:enable_urban_mobility",
    )
    um_num_vehicles: int = Field(
        default=0,
        alias="um:num_vehicles",
        ge=0,
        le=150,
    )

    # -------------------------------------------------------------------------
    # Scale
    # -------------------------------------------------------------------------
    meters_per_unit: float = Field(
        default=0.01,
        gt=0.0,
        description="Scale factor: meters per USD unit",
    )

    # -------------------------------------------------------------------------
    # Cross-Field Validators
    # -------------------------------------------------------------------------
    @model_validator(mode="after")
    def validate_speed_range(self) -> "ScenarioPrim":
        """Ensure min speed <= max speed."""
        if self.sim_ue_min_speed > self.sim_ue_max_speed:
            raise ValueError(
                f"UE min speed ({self.sim_ue_min_speed}) > max speed ({self.sim_ue_max_speed})"
            )
        return self

    @model_validator(mode="after")
    def validate_detector_window_caps(self) -> "ScenarioPrim":
        """Ensure each detector-window cap is one the solver accepts.

        Both caps take 0 -- the fixed window of every earlier release -- or a
        value inside the range of the floor they cap; anything else is
        refused by the solver when it is built, which is late and far from
        the configuration that asked for it.
        """
        for name, lowest, highest in (
            ("sim_em_rx_sphere_radius_max_cm", 10.0, 500.0),
            ("sim_em_edge_capsule_radius_max_cm", 10.0, 2000.0),
        ):
            value = getattr(self, name)
            if value != 0.0 and not lowest <= value <= highest:
                raise ValueError(
                    f"{name} ({value}) must be 0 or within "
                    f"[{lowest}, {highest}] centimeters"
                )
        return self

    @model_validator(mode="after")
    def validate_building_guards(self) -> "ScenarioPrim":
        """Ensure the two building guards are a pair the solver accepts.

        The contact tolerance takes 0 -- the program before the guards --
        or a value inside the range the solver checks; and the party-wall
        rule of the inside-building state needs a tolerance, because that
        is the band in which it reads two walls as one.  Both are refused
        when the solver is built, which is late and far from the
        configuration that asked for them.
        """
        tolerance = self.sim_em_building_contact_tol_cm
        if tolerance != 0.0 and not 1.0 <= tolerance <= 100.0:
            raise ValueError(
                f"sim_em_building_contact_tol_cm ({tolerance}) must be 0 or "
                f"within [1.0, 100.0] centimeters"
            )
        if self.sim_em_building_inside_guard == 2 and tolerance == 0.0:
            raise ValueError(
                "sim_em_building_inside_guard = 2 (a wall drawn twice read "
                "as one) needs sim_em_building_contact_tol_cm > 0"
            )
        return self

    def record_attribute_sources(self, sources: Dict[str, str]) -> None:
        """Record where each attribute of this scenario got its value.

        Args:
            sources: Field name to the words naming its source
        """
        self._attribute_sources = dict(sources)

    def attribute_source(self, field_name: str) -> str:
        """Return where one attribute got its value.

        The configuration file wins over the scenario asset, which wins over
        the default declared here: an asset that carries a value hides the
        default, so a configuration that omits the key does NOT get the
        default this model declares.

        Args:
            field_name: Name of the field to ask about

        Returns:
            The words naming the source, "the client default" when the value
            was neither in the asset nor in the configuration file
        """
        return self._attribute_sources.get(field_name, CLIENT_DEFAULT_SOURCE)


def create_scenario_prim(cfg_scenario: SimConfigBase) -> Result[ScenarioPrim]:
    """Create a ScenarioPrim from a SimConfigScenario."""
    try:
        match create_prim_from_asset_file(ScenarioPrim, cfg_scenario.default):
            case Success(value=scenario_prim):
                pass
            case Failure(code=c):
                return Failure(c)
        sources = {
            field_name: ASSET_SOURCE for field_name in scenario_prim.model_fields_set
        }
        for update_group in cfg_scenario.update:
            attrs = update_group.attributes
            match update_prim_from_dict(scenario_prim, attrs):
                case Success():
                    pass
                case Failure(code=c):
                    return Failure(c)
            sources.update({field_name: CONFIG_FILE_SOURCE for field_name in attrs})
        scenario_prim.record_attribute_sources(sources)
        return Success(scenario_prim)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to create ScenarioPrim: {e}")
        return Failure(-1)


def validate_scenario(scenario: ScenarioPrim) -> bool:
    """Validate the scenario prim."""
    errors = ""
    if scenario.um_num_vehicles > 0:
        logging.debug(
            "Urban mobility detected, enable dynamic scattering and urban mobility"
        )
        scenario.sim_enable_dynamic_scattering = True
        scenario.um_enable_urban_mobility = True

    if scenario.sim_enable_dynamic_scattering and not scenario.um_enable_urban_mobility:
        errors += "Dynamic scattering is enabled but urban mobility is not enabled"
        return False

    if errors:
        logging.error(f"Invalid scenario prim: {errors}")
        return False
    return True
