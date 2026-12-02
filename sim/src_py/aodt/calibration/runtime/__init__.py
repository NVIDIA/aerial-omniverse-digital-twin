# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seam-owned bootstrap the calibration core needs before it starts.

GPU/device validation and post-run recap logging — infrastructure concerns
that don't belong in the adapters (data translation) or export (output
assembly) packages.
"""
