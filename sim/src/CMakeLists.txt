# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

 # clickhouse lib
add_subdirectory(database)

# logging lib
add_subdirectory(logger)

 # mobility lib
add_subdirectory(mobility)

# header only targets used by multiple modules, e.g. shared_types.hpp and aerial_export.hpp
add_subdirectory(shared_headers)

# material calibration C++ core (PyTorch + pybind11) lives in
# external/asim_emsolver/src/calibration and is added by that repo's own
# CMakeLists after the aerial_emsolver target it links. The pybind11 wrapper
# stays at src_py/aodt/calibration/.
