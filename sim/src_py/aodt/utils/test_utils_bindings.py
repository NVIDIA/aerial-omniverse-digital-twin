# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test common bindings."""

from typing import List, Tuple, Type, Any, Union
import pickle
import pytest
import numpy as np
from aodt.utils import (  # type: ignore[attr-defined]
    device_cf_vec_to_numpy,
    device_cf_vec_from_numpy,
    numpy_to_float3_vec,
    float3_vec_to_numpy,
    int3_vec_to_numpy,
    numpy_to_int3_vec,
    dict_to_string_pair_vec,
    DeviceComplexVec,
    DeviceComplex,
    Float3,
    Float2,
    Int3,
    Int2,
    Float3Vec,
    Int3Vec,
    DeviceComplex2DVec,
    StringVec,
    I32Vec,
    U32Vec,
    IPtrVec,
    FloatVec,
    IntPairVec,
    U16Vec,
)


def test_device_cf_vec_to_from_numpy() -> None:
    """Test device complex vectors conversions to/from numpy arrays."""
    device_vec = DeviceComplexVec([DeviceComplex(1.0, 2.0), DeviceComplex(3.0, 4.0)])
    np_arr = device_cf_vec_to_numpy(device_vec)
    exp_np = np.array([complex(1.0, 2.0), complex(3.0, 4.0)], dtype=np.complex64)
    np.allclose(np_arr, exp_np)

    dvec = device_cf_vec_from_numpy(exp_np)
    assert len(dvec) == len(device_vec)
    assert dvec == device_vec


def test_int3_conversion() -> None:
    """Test int3 conversions to/from numpy arrays."""
    original = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    int3_vec = numpy_to_int3_vec(original)
    result = int3_vec_to_numpy(int3_vec)
    np.testing.assert_array_equal(original, result)


def test_float3_conversion() -> None:
    """Test float3 conversions to/from numpy arrays."""
    original = np.array(
        [[1.5, 2.5, 3.5], [4.5, 5.5, 6.5], [7.5, 8.5, 9.5]], dtype=np.float32
    )
    float3_vec = numpy_to_float3_vec(original)
    result = float3_vec_to_numpy(float3_vec)
    np.testing.assert_array_almost_equal(original, result)


VectorType = Union[
    Float3Vec,
    Int3Vec,
    DeviceComplexVec,
    DeviceComplex2DVec,
    StringVec,
    I32Vec,
    U32Vec,
    IPtrVec,
    FloatVec,
    IntPairVec,
    U16Vec,
]
SimpleType = Union[Float3, Float2, Int3, Int2, DeviceComplex]

test_data: List[Tuple[Type[SimpleType], Tuple[Union[float, int], ...]]] = [
    (Float3, (1.0, 2.0, 3.0)),
    (Float2, (1.0, 2.0)),
    (Int3, (1, 2, 3)),
    (Int2, (1, 2)),
    (DeviceComplex, (1.0, 2.0)),  # real, imag
]

vector_test_data: List[Tuple[Type[VectorType], List[Any]]] = [  # type: ignore[explicit-any]
    (Float3Vec, [Float3(1.0, 2.0, 3.0), Float3(4.0, 5.0, 6.0)]),
    (Int3Vec, [Int3(1, 2, 3), Int3(4, 5, 6)]),
    (DeviceComplexVec, [DeviceComplex(1.0, 2.0), DeviceComplex(3.0, 4.0)]),
    (
        DeviceComplex2DVec,
        [
            DeviceComplexVec([DeviceComplex(1.0, 2.0)]),
            DeviceComplexVec([DeviceComplex(3.0, 4.0)]),
        ],
    ),
    (StringVec, ["test1", "test2"]),
    (I32Vec, [1, 2, 3]),
    (U32Vec, [1, 2, 3]),
    (IPtrVec, [1, 2, 3]),
    (FloatVec, [1.0, 2.0, 3.0]),
    (IntPairVec, [(1, 2), (3, 4)]),
    (U16Vec, [1, 2, 3]),
]


@pytest.mark.parametrize("cls,args", test_data)
def test_simple_pickle(  # type: ignore[misc]
    cls: Type[SimpleType], args: Tuple[Union[float, int], ...]
) -> None:
    """Test pickle support for simple types."""
    obj = cls(*args)
    pickled = pickle.dumps(obj)
    unpickled = pickle.loads(pickled)
    assert obj == unpickled


@pytest.mark.parametrize("cls,data", vector_test_data)
def test_vector_pickle(  # type: ignore[explicit-any, misc]
    cls: Type[VectorType], data: List[Any]
) -> None:
    """Test pickle support for vector types."""
    vec = cls(data)
    pickled = pickle.dumps(vec)
    unpickled = pickle.loads(pickled)
    assert len(vec) == len(unpickled)
    assert all(a == b for a, b in zip(vec, unpickled))


def test_dict_to_string_pair_vec() -> None:
    """Test dict_to_string_pair_vec function."""
    py_dict = {"a": "b", "c": "d"}
    vec = dict_to_string_pair_vec(py_dict)
    assert len(vec) == len(py_dict)
    assert all(a == b for a, b in zip(vec, py_dict.items()))
