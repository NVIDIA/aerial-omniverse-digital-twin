# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test CUDA compute capability support."""

from typing import List
import pytest
import cupy as cp
from aodt.utils.cuda_checks import (
    cuda_compute_capability_is_supported,
    log_gpu_mem_usage,
    setup_cuda_device,
    GPUMemoryInfo,
)


def test_cuda_compute_capability_is_supported() -> None:
    """Test compute compute capability is supported."""
    # valid
    valid: List[int] = [80, 86, 89, 90, 100, 120, 121]
    assert cuda_compute_capability_is_supported(supported=valid, device=0)
    # none supported
    assert not cuda_compute_capability_is_supported(supported=[], device=0)
    # cuda arch too high
    assert not cuda_compute_capability_is_supported(supported=[1000], device=0)
    # invalid device
    assert not cuda_compute_capability_is_supported(supported=valid, device=5000)


def test_log_gpu_mem_usage() -> None:
    """Test log gpu memory usage."""
    num_gpus = cp.cuda.runtime.getDeviceCount()
    assert num_gpus > 0, "No GPU devices available for testing"

    devices_to_log = []
    device_names = []
    for device_id in range(num_gpus):
        devices_to_log.append(device_id)
        device_names.append(f"GPU {device_id}")

    # The allocator keeps freed blocks and serves small arrays from them, so a
    # later allocation need not reach the driver; measure from an empty pool.
    for device_id in devices_to_log:
        with cp.cuda.Device(device_id):
            cp.get_default_memory_pool().free_all_blocks()

    info = log_gpu_mem_usage(
        f"device={device_id} before allocation", devices_to_log, device_names
    )

    assert info is not None

    for device_id in range(num_gpus):

        assert isinstance(info[device_id], GPUMemoryInfo)
        assert info[device_id].device_id == device_id
        assert info[device_id].total_bytes > 0
        assert info[device_id].free_bytes > 0
        assert info[device_id].free_bytes <= info[device_id].total_bytes
        assert info[device_id].used_bytes >= 0
        assert 0 <= info[device_id].usage_percent <= 100.0

        # allocate some memory and check if usage increases
        try:
            with cp.cuda.Device(device_id):
                # Large enough that the pool must ask the driver for it, so
                # the device counters have to move.
                arr = cp.zeros((64 * 1024 * 1024,), dtype=cp.uint8)
                new_info = log_gpu_mem_usage(
                    f"device={device_id} after allocation",
                    device_ids=[device_id],
                    device_names=[""],
                )
                assert new_info is not None

                assert new_info[0].used_bytes > info[device_id].used_bytes
                assert new_info[0].free_bytes < info[device_id].free_bytes

                del arr
                cp.get_default_memory_pool().free_all_blocks()

        except cp.cuda.runtime.CUDARuntimeError as e:
            pytest.skip(f"Failed to allocate memory on device {device_id}: {e}")


def test_log_gpu_mem_usage_invalid_device() -> None:
    """Test log gpu memory usage with an invalid device id."""
    num_gpus = cp.cuda.runtime.getDeviceCount()
    invalid_device = num_gpus
    info = log_gpu_mem_usage(
        "invalid_device_id",
        device_ids=[invalid_device],
        device_names=["invalid_device_id"],
    )
    assert info is None


def test_setup_cuda_device() -> None:
    """Test CUDA device setup functionality."""
    if cp.cuda.is_available():
        result = setup_cuda_device(device_id=0)
        assert result == 0, "Should successfully set device 0"

    result = setup_cuda_device(device_id=999)
    assert result == 1, "Should fail with invalid device"
