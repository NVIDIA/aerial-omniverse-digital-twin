/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef MATH_UTILS_HPP
#define MATH_UTILS_HPP

#include <ostream>
#include <tuple>

#include <cuda_runtime.h>

[[nodiscard]] inline bool operator==(const float3 &l,
                                     const float3 &r) noexcept {
  return std::tie(l.x, l.y, l.z) == std::tie(r.x, r.y, r.z);
}

inline std::ostream &operator<<(std::ostream &os, const float3 &p) noexcept {
  os << "(" << p.x << ", " << p.y << ", " << p.z << ")";
  return os;
}

[[nodiscard]] inline bool operator==(const int3 &l, const int3 &r) noexcept {
  return std::tie(l.x, l.y, l.z) == std::tie(r.x, r.y, r.z);
}

inline std::ostream &operator<<(std::ostream &os, const int3 &p) noexcept {
  os << "(" << p.x << ", " << p.y << ", " << p.z << ")";
  return os;
}

#endif // ASIM_MATH_UTILS_HPP
