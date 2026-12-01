# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapters between mobility_model and specific consumers.

The core library speaks plain numpy and knows nothing about its consumers.
Each adapter in this package owns the conversion to and from ONE consumer's
native types, so that no mobility logic has to live in the consumer. Importing
``mobility_model`` (or this package) never imports a consumer; only using an
adapter does.
"""
