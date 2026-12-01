# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# GPU architectures built when the caller does not pass CMAKE_CUDA_ARCHITECTURES:
# Ampere (86), Ada (89), Hopper (90), Blackwell datacenter (100), Blackwell RTX
# (120) and 121. This is the only place the list is defined; the emsolver
# directory includes this file too, and bench/build_gen_test_vectors.sh reads
# the set() line below.
set(AODT_DEFAULT_CUDA_ARCHITECTURES 86 89 90 100 120 121)

# A development build keeps CMake's default code generation for the list:
# SASS for each architecture and the PTX of each, which a GPU outside the list
# can still JIT. A build packaged for shipping turns this option on: each
# entry becomes real code only (the -real suffix), so the fat binary carries
# SASS and no intermediate code, and no kernel is JIT-compiled for a GPU
# outside the list (the solver picks its OptiX device program from the same
# list at run time and refuses such a GPU before any kernel runs). The option
# applies to the default list and to the list already in effect, from the
# cache of a build directory configured before it or from the command line;
# an entry that carries a codegen suffix of its own, or "native", is left as
# it is.
option(AODT_CUDA_ARCHITECTURES_SASS_ONLY
       "Build the CUDA architectures as real code only (SASS, no PTX)" OFF)
if(AODT_CUDA_ARCHITECTURES_SASS_ONLY)
  list(TRANSFORM AODT_DEFAULT_CUDA_ARCHITECTURES APPEND "-real")
  if(DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(_aodt_cuda_architectures ${CMAKE_CUDA_ARCHITECTURES})
    list(TRANSFORM _aodt_cuda_architectures APPEND "-real" REGEX "^[0-9]+[af]?$")
    set(CMAKE_CUDA_ARCHITECTURES ${_aodt_cuda_architectures})
    unset(_aodt_cuda_architectures)
  endif()
endif()
