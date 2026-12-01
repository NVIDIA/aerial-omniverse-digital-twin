# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Utility functions for type-safe return value."""

from dataclasses import dataclass
from typing import TypeVar, Generic, Union

T = TypeVar("T")


@dataclass
class Failure:
    """Represents a failed operation with an error code."""

    code: int = -1  # by default as -1 for general error


@dataclass
class Success(Generic[T]):
    """Represents a successful operation containing a result value."""

    value: T


# Result type is a union of Success and Failure
Result = Union[Success[T], Failure]


def is_success(result: Result[T]) -> bool:
    """Check if the result is a success."""
    return isinstance(result, Success)


def is_failure(result: Result[T]) -> bool:
    """Check if the result is a failure."""
    return isinstance(result, Failure)
