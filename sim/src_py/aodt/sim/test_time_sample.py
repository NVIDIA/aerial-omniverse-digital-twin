# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test time sample functions."""

from unittest import mock
import pytest
from aodt.sim.time_sample import (
    TimeParams,
    calculate_batch,
    calculate_sample_within_slot,
    calculate_slot_within_batch,
)
from aodt.sim.time_sample import add_time_info_to_db, is_first_sample_of_batch
from aodt.database import TimeInfo, TimeInfoVec, DBSettings  # type: ignore[attr-defined]


def make_params(
    time_idx: int,
    slot_symbol_mode: bool,
    slots_per_batch: int,
    samples_per_slot: int,
    num_time_steps: int,
    batches: int,
) -> TimeParams:
    """Create TimeParams instance for testing."""
    return TimeParams(
        time_idx,
        slot_symbol_mode,
        slots_per_batch,
        samples_per_slot,
        num_time_steps,
        batches,
    )


@pytest.mark.parametrize(
    "params,expected",
    [
        # Case 1: Normal slot_symbol_mode=True case
        (make_params(16, True, 4, 2, 32, 4), 2),  # time_idx=16, should be batch 2
        # Case 2: Zero slots_per_batch in slot_symbol_mode
        (make_params(16, True, 0, 2, 32, 4), 0),
        # Case 3: Zero samples_per_slot in slot_symbol_mode
        (make_params(16, True, 4, 0, 32, 4), 0),
        # Case 4: slot_symbol_mode=False case
        (make_params(16, False, 4, 2, 32, 4), 2),  # 32/4 = 8 timesteps per batch
    ],
)
def test_calculate_batch(params: TimeParams, expected: int) -> None:
    """Test calculate batch."""
    assert calculate_batch(params) == expected


@pytest.mark.parametrize(
    "params,expected",
    [
        # Case 1: Normal slot_symbol_mode=True case
        (
            make_params(9, True, 4, 2, 32, 4),
            0,
        ),  # time_idx=9, should be slot 0 in batch 1
        # Case 2: Case with slot_symbol_mode=True
        (
            make_params(7, True, 4, 2, 32, 4),
            3,
        ),  # time_idx=7, should be slot 3 in batch 0
        # Case 3: Zero slots_per_batch or samples_per_slot
        (make_params(16, True, 0, 2, 32, 4), 0),
        # Case 4: slot_symbol_mode=False
        (make_params(16, False, 4, 2, 32, 4), 0),
    ],
)
def test_calculate_slot_within_batch(params: TimeParams, expected: int) -> None:
    """Test time index to slot within batch."""
    assert calculate_slot_within_batch(params) == expected


@pytest.mark.parametrize(
    "params,expected",
    [
        # Case 1: Normal slot_symbol_mode=True case
        (
            make_params(9, True, 4, 2, 32, 4),
            1,
        ),  # time_idx=9, should be sample 1 in its slot
        # Case 2:
        (
            make_params(8, True, 4, 2, 32, 4),
            0,
        ),  # time_idx=8, should be sample 0 in its slot
        # Case 3: Zero slots_per_batch or samples_per_slot
        (make_params(16, True, 0, 2, 32, 4), 0),
        # Case 4: slot_symbol_mode=False
        (make_params(16, False, 4, 2, 32, 4), 0),
    ],
)
def test_calculate_sample_within_slot(params: TimeParams, expected: int) -> None:
    """Test calculate sample within a slot."""
    assert calculate_sample_within_slot(params) == expected


def test_specific_time_index() -> None:
    """Test that all time sample calculations for a specific time index."""
    params = make_params(
        time_idx=11,
        slot_symbol_mode=True,
        slots_per_batch=4,
        samples_per_slot=2,
        num_time_steps=32,
        batches=4,
    )

    # For time_idx = 11:
    # With slots_per_batch = 4 and samples_per_slot = 2:
    # - Each batch contains 8 samples (4 slots × 2 samples)
    # - Batch number should be 1 (11 // 8 = 1)
    # - Within batch 1, the time sample is 3 (11 - 8 = 3)
    # - Slot within batch should be 1 (3 // 2 = 1)
    # - Sample within slot should be 1 (3 % 2 = 1)
    assert calculate_batch(params) == 1
    assert calculate_slot_within_batch(params) == 1
    assert calculate_sample_within_slot(params) == 1


def test_add_time_info_to_db() -> None:
    """Test the add_time_info_to_db function with mocked insert_time_info."""
    config = TimeParams(
        time_idx=0,
        num_time_steps=12,
        slots_per_batch=2,
        samples_per_slot=3,
        batches=2,
        slot_symbol_mode=True,
    )

    with mock.patch("aodt.sim.time_sample.insert_time_info") as mock_insert:
        mock_insert.return_value = 0

        db_settings = DBSettings(address="fake_hostname", name="test_db", port=9000)
        result = add_time_info_to_db(
            db_settings=db_settings,
            time_params=config,
        )

        assert result == 0
        mock_insert.assert_called_once()
        args = mock_insert.call_args[0]

        assert isinstance(args[0], DBSettings)
        assert args[0].address == "fake_hostname"
        assert args[0].name == "test_db"
        assert args[0].port == 9000
        assert isinstance(args[1], TimeInfoVec)
        assert len(args[1]) == 12

        first_time_info = args[1][0]
        assert isinstance(first_time_info, TimeInfo)
        assert first_time_info.time == 0
        assert first_time_info.batch == 0
        assert first_time_info.slot == 0
        assert first_time_info.symbol == 0

        last_time_info = args[1][-1]
        assert isinstance(last_time_info, TimeInfo)
        assert last_time_info.time == 11
        assert last_time_info.batch == 1
        assert last_time_info.slot == 1
        assert last_time_info.symbol == 2


def test_add_time_info_to_db_empty() -> None:
    """Test the add_time_info_to_db function with zero time steps."""
    config = TimeParams(
        time_idx=0,
        num_time_steps=0,
        slots_per_batch=2,
        samples_per_slot=3,
        batches=2,
        slot_symbol_mode=True,
    )

    with mock.patch("aodt.database.insert_time_info") as mock_insert:
        result = add_time_info_to_db(
            db_settings=DBSettings("fake_hostname", "test_db", 9000),
            time_params=config,
        )

        assert result == 0
        mock_insert.assert_not_called()


@pytest.mark.parametrize(
    "params,expected",
    [
        (
            TimeParams(
                time_idx=0,
                slot_symbol_mode=True,
                slots_per_batch=4,
                samples_per_slot=10,
                num_time_steps=100,
                batches=5,
            ),
            True,
        ),
        (
            TimeParams(
                time_idx=5,
                slot_symbol_mode=True,
                slots_per_batch=4,
                samples_per_slot=10,
                num_time_steps=100,
                batches=5,
            ),
            False,
        ),
        (
            TimeParams(
                time_idx=0,
                slot_symbol_mode=False,
                slots_per_batch=4,
                samples_per_slot=10,
                num_time_steps=100,
                batches=5,
            ),
            True,
        ),
        (
            TimeParams(
                time_idx=25,
                slot_symbol_mode=False,
                slots_per_batch=4,
                samples_per_slot=10,
                num_time_steps=100,
                batches=5,
            ),
            False,
        ),
        (
            TimeParams(
                time_idx=99,
                slot_symbol_mode=True,
                slots_per_batch=4,
                samples_per_slot=10,
                num_time_steps=100,
                batches=5,
            ),
            False,
        ),
        (
            TimeParams(
                time_idx=100,
                slot_symbol_mode=True,
                slots_per_batch=4,
                samples_per_slot=25,
                num_time_steps=100,
                batches=5,
            ),
            True,
        ),
    ],
    ids=[
        "first sample in slot/symbol mode",
        "non-first sample in slot/symbol mode",
        "first sample in batch mode",
        "non-first sample in batch mode",
        "last time step before wrap",
        "time_idx at wrap point",
    ],
)
def test_is_first_sample_of_batch(params: TimeParams, expected: bool) -> None:
    """Test is first sample of batch helper function."""
    assert is_first_sample_of_batch(params) == expected
