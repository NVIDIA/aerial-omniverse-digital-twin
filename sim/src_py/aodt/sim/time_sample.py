# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Time sample helper functions."""

import logging
from dataclasses import dataclass
from typing import List, Tuple
from aodt.database import (  # type: ignore[attr-defined]
    insert_time_info,
    TimeInfo,
    TimeInfoVec,
    DBSettings,
)
from aodt.mobility import (  # type: ignore[attr-defined]
    ReadOnlyUserVec,
    ReadOnlyScattererVec,
    MobilityConfig,
)


@dataclass
class TimeParams:
    """Parameters for time index calculations.

    Attributes:
        time_idx: The time index to convert
        slot_symbol_mode: Whether to use slot/symbol mode calculations
        slots_per_batch: Number of slots in each batch
        samples_per_slot: Number of samples in each slot
        num_time_steps: Total number of time steps
        batches: Total number of batches
    """

    time_idx: int
    slot_symbol_mode: bool
    slots_per_batch: int
    samples_per_slot: int
    num_time_steps: int
    batches: int


def check_invalid_slot_mode(params: TimeParams) -> bool:
    """Check if the parameters represent an invalid slot mode configuration.

    Args:
        params: TimeParams instance containing calculation parameters

    Returns:
        True if slot mode is invalid, False otherwise
    """
    return params.slot_symbol_mode and (
        params.slots_per_batch == 0 or params.samples_per_slot == 0
    )


def calculate_timesteps_per_batch(params: TimeParams) -> int:
    """
    Calculate the number of timesteps per batch.

    Args:
        params: TimeParams containing timing parameters and mode configuration

    Returns:
        int: Number of timesteps per batch
    """
    if params.slot_symbol_mode:
        return params.slots_per_batch * params.samples_per_slot
    return (
        params.num_time_steps // params.batches
        if params.batches > 0
        else params.num_time_steps
    )


def is_first_sample_of_batch(params: TimeParams) -> bool:
    """
    Determine if the current time index is the first sample of a batch.

    Args:
        params: TimeParams containing timing parameters and mode configuration

    Returns:
        bool: True if the current time index is the first sample of a batch
    """
    num_samples_per_batch = calculate_timesteps_per_batch(params)
    if num_samples_per_batch == 0:
        return False
    return params.time_idx % num_samples_per_batch == 0


def is_last_sample_of_batch(params: TimeParams) -> bool:
    """
    Determine if the current time index is the last sample of a batch.

    Args:
        params: TimeParams containing timing parameters and mode configuration

    Returns:
        bool: True if the current time index is the last sample of a batch
    """
    num_samples_per_batch = calculate_timesteps_per_batch(params)
    if num_samples_per_batch == 0:
        return False
    return (params.time_idx + 1) % num_samples_per_batch == 0


def calculate_time_idx_in_batch(params: TimeParams) -> int:
    """
    Calculate the time index within the current batch.

    Args:
        params: TimeParams containing timing parameters and mode configuration

    Returns:
        int: Time index within the current batch (0-based)
    """
    num_samples_per_batch = calculate_timesteps_per_batch(params)
    if num_samples_per_batch == 0:
        return params.time_idx
    return params.time_idx % num_samples_per_batch


def get_batch_time_range(params: TimeParams, batch_idx: int) -> Tuple[int, int]:
    """
    Get the time index range for a specific batch.

    Args:
        params: TimeParams containing timing parameters and mode configuration
        batch_idx: The batch index

    Returns:
        Tuple of (start_time_idx, end_time_idx) where end is exclusive
    """
    num_samples_per_batch = calculate_timesteps_per_batch(params)

    start_time = batch_idx * num_samples_per_batch
    end_time = min((batch_idx + 1) * num_samples_per_batch, params.num_time_steps)

    return start_time, end_time


def calculate_batch(params: TimeParams) -> int:
    """Convert a time index to its corresponding batch number."""
    if check_invalid_slot_mode(params):
        return 0

    if params.slot_symbol_mode:
        return params.time_idx // (params.slots_per_batch * params.samples_per_slot)
    return params.time_idx // (params.num_time_steps // params.batches)


def calculate_slot_within_batch(params: TimeParams) -> int:
    """Convert a time index to its slot position within its batch."""
    if check_invalid_slot_mode(params):
        return 0

    batch = calculate_batch(params)
    return (
        params.time_idx - batch * params.slots_per_batch * params.samples_per_slot
    ) // params.samples_per_slot


def calculate_sample_within_slot(params: TimeParams) -> int:
    """Convert a time index to its sample position within its slot."""
    if check_invalid_slot_mode(params):
        return 0

    batch = calculate_batch(params)
    slot = calculate_slot_within_batch(params)
    return (
        params.time_idx
        - batch * params.slots_per_batch * params.samples_per_slot
        - slot * params.samples_per_slot
    )


def calculate_time_idx(
    params: TimeParams,
    batch: int,
    slot: int = -1,
    symbol: int = -1,
    time_step: int = -1,
) -> int:
    """Calculate the time index from batch, slot, symbol, and time step."""
    if params.slot_symbol_mode:
        if slot == -1 or symbol == -1:
            logging.error("Slot and symbol must be provided for slot/symbol mode")
            return -1
        time_idx = (
            batch * params.slots_per_batch * params.samples_per_slot
            + slot * params.samples_per_slot
            + symbol
        )
    else:
        if time_step == -1:
            logging.error("Time step must be provided for duration/interval mode")
            return -1
        time_idx = batch * (params.num_time_steps // params.batches) + time_step

    return time_idx


def add_time_info_to_db(db_settings: DBSettings, time_params: TimeParams) -> int:
    """
    Add time information to the database based on time parameters.

    Args:
        db_settings: Database connection settings
        time_params: Configuration parameters for time param sampling

    Returns:
        int: 0 on success, < 0 on error
    """
    if time_params.num_time_steps == 0:
        return 0

    time_infos: List[TimeInfo] = [None] * time_params.num_time_steps

    for t in range(time_params.num_time_steps):
        params = TimeParams(
            time_idx=t,
            slot_symbol_mode=time_params.slot_symbol_mode,
            slots_per_batch=time_params.slots_per_batch,
            samples_per_slot=time_params.samples_per_slot,
            num_time_steps=time_params.num_time_steps,
            batches=time_params.batches,
        )

        batch = calculate_batch(params)
        slot = calculate_slot_within_batch(params)
        symbol = calculate_sample_within_slot(params)

        time_infos[t] = TimeInfo(time=t, batch=batch, slot=slot, symbol=symbol)

    ret: int = insert_time_info(db_settings, TimeInfoVec(time_infos))
    return ret


def calculate_time_steps_and_params(
    users: ReadOnlyUserVec,
    scatterers: ReadOnlyScattererVec,
    mobility_config: MobilityConfig,
) -> Tuple[int, TimeParams]:
    """
    Calculate time steps and create TimeParams object from users and scatterers.

    Args:
        users: Vector of users
        scatterers: Vector of scatterers
        mobility_config: Mobility configuration

    Returns:
        Tuple containing:
            - int: Number of time steps
            - TimeParams: Time parameters object
    """
    # Determine total number of time steps based on available mobility data
    scatterers_flattened_length = (
        len(scatterers[0].batch_samples[0]) * len(scatterers[0].batch_samples)
        if scatterers and scatterers[0].batch_samples and scatterers[0].batch_samples[0]
        else 0
    )

    time_steps = (
        len(users[0].flattened_samples)
        if users and users[0].flattened_samples
        else scatterers_flattened_length
    )
    tp = TimeParams(
        time_idx=0,
        num_time_steps=time_steps,
        slots_per_batch=mobility_config.slots_per_batch,
        samples_per_slot=mobility_config.samples_per_slot,
        batches=mobility_config.batches,
        slot_symbol_mode=mobility_config.slot_symbol_mode,
    )
    return time_steps, tp
