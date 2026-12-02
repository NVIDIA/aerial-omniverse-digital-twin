# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Database serialization tests."""

import pickle
from typing import Union
import pytest
from aodt.database import (  # type: ignore[attr-defined]
    RUDUInfo,
    DUInfo,
    DUInfoVec,
    RUDUInfoMap,
    DUInfoMap,
)
from aodt.utils import Float3, U16Vec  # type: ignore[attr-defined]


def create_ru_du_info() -> RUDUInfo:
    """Create a RUDUInfo instance."""
    return RUDUInfo(du_id=42, du_manual_assign=True)


def create_du_info() -> DUInfo:
    """Create a DUInfo instance."""
    return DUInfo(
        id=1,
        subcarrier_spacing_hz=30000.0,
        fft_size=2048,
        num_antennas=64,
        reference_freq=3600.0,
        max_channel_bandwidth=100e6,
        center=Float3(100.0, 200.0, 300.0),
        ru_info_indices=U16Vec([1, 2, 3]),
    )


def create_duinfo_vec() -> DUInfoVec:
    """Create a vector of DUInfo instances."""
    return DUInfoVec([create_du_info(), create_du_info()])


def create_ruduinfo_map() -> RUDUInfoMap:
    """Create a map of RUDUInfo instances."""
    m = RUDUInfoMap()
    m[1] = create_ru_du_info()
    m[2] = create_ru_du_info()
    return m


def create_duinfo_map() -> DUInfoMap:
    """Create a map of DUInfo instances."""
    m = DUInfoMap()
    m[1] = create_du_info()
    m[2] = create_du_info()
    return m


@pytest.mark.parametrize(
    "create_obj",
    [
        create_ru_du_info,
        create_du_info,
    ],
    ids=[
        "RUDUInfo",
        "DUInfo",
    ],
)
def test_em_pickle_roundtrip(create_obj: Union[RUDUInfo, DUInfo]) -> None:  # type: ignore[misc]
    """Parameterized test for pickle roundtrip of database classes."""
    obj = create_obj()
    pickled = pickle.dumps(obj)
    unpickled = pickle.loads(pickled)
    assert type(obj) is type(unpickled)
    assert obj == unpickled


@pytest.mark.parametrize(
    "create_vector",
    [
        create_duinfo_vec,
    ],
    ids=["DUInfoVec"],
)
def test_em_vector_pickle_roundtrip(create_vector: DUInfoVec) -> None:  # type: ignore[misc]
    """Test pickle roundtrip for vector types."""
    vector = create_vector()
    pickled = pickle.dumps(vector)
    unpickled = pickle.loads(pickled)
    assert len(vector) == len(unpickled)
    for orig, new in zip(vector, unpickled):
        assert orig == new


@pytest.mark.parametrize(
    "create_map",
    [create_ruduinfo_map, create_duinfo_map],
    ids=["RUDUInfoMap", "DUInfoMap"],
)
def test_map_pickle_roundtrip(  # type: ignore[misc]
    create_map: Union[RUDUInfoMap, DUInfoMap],
) -> None:
    """Test pickle roundtrip for maps."""
    map_obj = create_map()
    pickled = pickle.dumps(map_obj)
    unpickled = pickle.loads(pickled)
    assert len(map_obj) == len(unpickled)
    for key in map_obj:
        assert key in unpickled
        assert map_obj[key] == unpickled[key]
