# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cuda import cudart
print(f"cuda devices: {cudart.cudaGetDeviceCount()}")
