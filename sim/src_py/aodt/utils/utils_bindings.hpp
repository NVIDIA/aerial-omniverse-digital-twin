/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include <cuda/std/complex>
#include <cuda_runtime.h>

// The following types are member variables of the common structs.
// PYBIND11_MAKE_OPAQUE allows for bindings to references of these types,
// rather than making a copy each time when converting from Python to C++.
PYBIND11_MAKE_OPAQUE(std::vector<std::vector<cuda::std::complex<float>>>);
PYBIND11_MAKE_OPAQUE(std::vector<cuda::std::complex<float>>);
PYBIND11_MAKE_OPAQUE(std::vector<std::string>);
PYBIND11_MAKE_OPAQUE(std::vector<int32_t>);
PYBIND11_MAKE_OPAQUE(std::vector<uint32_t>);
PYBIND11_MAKE_OPAQUE(std::vector<intptr_t>);
PYBIND11_MAKE_OPAQUE(std::vector<float>);
PYBIND11_MAKE_OPAQUE(std::vector<int3>);
PYBIND11_MAKE_OPAQUE(std::vector<float3>);
PYBIND11_MAKE_OPAQUE(std::vector<std::pair<int, int>>);
PYBIND11_MAKE_OPAQUE(std::vector<uint16_t>);
PYBIND11_MAKE_OPAQUE(std::vector<std::vector<uint16_t>>);
PYBIND11_MAKE_OPAQUE(std::vector<std::pair<std::string, std::string>>);

// Jagged vector wrappers for Python bindings
// These are used by U32VecVec, I32VecVec, U32Vec3D, etc.
template <typename T> struct Jagged2D {
  std::vector<std::vector<T>> data;
};

template <typename T> struct Jagged3D {
  std::vector<std::vector<std::vector<T>>> data;
};
