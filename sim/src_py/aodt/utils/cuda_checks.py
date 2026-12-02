# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA compute capability checks."""

from dataclasses import dataclass
import logging
from typing import Optional, List
import cupy as cp
import pynvml as nvml


@dataclass
class GPUMemoryInfo:
    """Container for GPU memory information."""

    device_id: int = 0
    free_bytes: int = 0
    total_bytes: int = 0
    used_bytes: int = 0
    usage_percent: float = 0.0


def get_os_mem_available_bytes() -> Optional[int]:
    """Return OS MemAvailable from /proc/meminfo, in bytes."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    fields = line.split()
                    if len(fields) >= 2:
                        return int(fields[1]) * 1024
                    return None
    except OSError as e:
        logging.debug(f"Failed to read /proc/meminfo for MemAvailable: {str(e)}")

    return None


def _is_integrated_cuda_device(device_id: int) -> bool:
    """Return true for integrated CUDA devices that share system memory."""
    try:
        device_props = cp.cuda.runtime.getDeviceProperties(device_id)
        return bool(device_props.get("integrated", 0))
    except cp.cuda.runtime.CUDARuntimeError as e:
        logging.debug(
            f"cudaGetDeviceProperties() for device {device_id} failed: {str(e)}"
        )
        return False


def check_nvml_health(function_name: str, device_id: Optional[int] = None) -> int:
    """Check if the GPU devices are available and healthy using NVML.

    Args:
        function_name: Name of the calling function, used in log messages.
        device_id: If provided, check only this specific NVML device index.
                   If None, check all visible devices.
    """
    try:
        nvml.nvmlInit()
        device_count = nvml.nvmlDeviceGetCount()
        indices = [device_id] if device_id is not None else range(device_count)
        for i in indices:
            handle = nvml.nvmlDeviceGetHandleByIndex(i)
            logging.debug(
                f"Monitoring GPU connectivity: NVML reports device {i} - "
                f"{nvml.nvmlDeviceGetName(handle)}"
            )
    except nvml.NVMLError as e:
        logging.error(
            f"Failed to query NVML in {function_name}: {str(e)}.\n"
            "Recommend to restart the backend container."
        )
        return -1
    finally:
        try:
            nvml.nvmlShutdown()
        except nvml.NVMLError:
            pass  # NVML might not have initialized

    if device_count < 1:
        logging.error(
            f"Docker container does not have access to any GPU devices in {function_name}.\n"
            "Recommend to restart the backend container."
        )
        return -1

    return 0


def check_gpu_device_availability(function_name: str) -> int:
    """
    Check if GPU device is still available and get device count.

    An unknown cause can lead to loss of GPU device access intermittently,
    particularly when the container is idle for a long time.

    Args:
        function_name: Name of the function that requires GPU device

    Returns:
        int: 0 on success, negative value on error
    """
    try:
        n_devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as e:
        logging.error(
            f"Failed to get GPU device count: {str(e)} in {function_name}.\n"
            "Recommend to restart the backend container."
        )
        return -1

    if n_devices < 1:
        logging.error(
            "Docker container does not have access to any GPU devices.\n"
            "Recommend to restart the backend container."
        )
        return -1

    # current_device = cp.cuda.runtime.getDevice()
    # logging.debug(
    #     f"{n_devices} GPU device(s) found. "
    #     f"Using device {current_device} in {function_name}."
    # )

    return 0


def log_gpu_mem_usage(
    log_prefix: str,
    device_ids: List[int],
    device_names: List[str],
) -> Optional[List[GPUMemoryInfo]]:
    """
    Log the current GPU memory usage with the given prefix for a specific device.

    Args:
        log_prefix: A string prefix to prepend to the log message
        device_ids: List of integer IDs of the GPU devices to query
        device_names: List of names of the GPU devices to query

    Returns:
        GPUMemoryInfo object containing memory statistics if successful,
        None if there was an error getting memory info
    """
    gpu_mem_info = []
    for device_id, device_name in zip(device_ids, device_names):
        try:
            with cp.cuda.Device(device_id):
                mem_info = cp.cuda.runtime.memGetInfo()
                free_byte, total_byte = mem_info[0], mem_info[1]

        except cp.cuda.runtime.CUDARuntimeError as e:
            logging.error(
                f"Failed to get GPU memory info for device {device_id}: {str(e)}"
            )
            return None

        free_db = float(free_byte)
        total_db = float(total_byte)
        used_db = total_db - free_db

        percentage = (100.0 * used_db / total_db) if total_db > 0 else 0.0

        gb_factor = 1024.0 * 1024.0 * 1024.0
        used_gb = used_db / gb_factor
        total_gb = total_db / gb_factor

        logging.debug(
            f"{log_prefix} Device {device_id} {device_name} GPU memory (in GB): "
            f"{used_gb:.2f}/{total_gb:.2f} ({percentage:.1f}%)"
        )
        if _is_integrated_cuda_device(device_id):
            mem_available = get_os_mem_available_bytes()
            if mem_available is not None:
                logging.debug(
                    f"{log_prefix} Linux MemAvailable for integrated CUDA memory "
                    f"(in GB): {mem_available / gb_factor:.2f}"
                )
        gpu_mem_info.append(
            GPUMemoryInfo(
                device_id=device_id,
                free_bytes=free_byte,
                total_bytes=total_byte,
                used_bytes=int(used_db),
                usage_percent=percentage,
            )
        )

    return gpu_mem_info


def get_cuda_compute_capability(device: int) -> Optional[int]:
    """
    Get the CUDA compute capability of the current device.

    Returns:
        Compute capability as major*10 + minor (e.g. 86 for compute capability 8.6),
        or None if device properties cannot be obtained
    """
    try:
        device_props = cp.cuda.runtime.getDeviceProperties(device)
        version: int = device_props["major"] * 10 + device_props["minor"]
        return version

    except cp.cuda.runtime.CUDARuntimeError as e:
        logging.error(f"cudaGetDeviceProperties() for device {device} failed: {str(e)}")
        return None


def cuda_compute_capability_is_supported(supported: List[int], device: int) -> bool:
    """
    Check the CUDA compute capability of the current device.

    Args:
        supported: List of cuda compute capabilities in compiled binary.
        device: GPU device index.

    Returns:
        True or False if the cuda compute capability is in the list.
    """
    cc = get_cuda_compute_capability(device)
    if cc is None:
        return False

    return cc in supported


def setup_cuda_device(device_id: int) -> int:
    """
    Set up the CUDA device for GPU operations.

    This function attempts to set the active CUDA device using the provided device index.

    Args:
        device_id (int): The index of the CUDA device to be used.
    """
    try:
        cp.cuda.Device(device_id).use()
    except cp.cuda.runtime.CUDARuntimeError as e:
        logging.error(f"Failed to set device index {device_id}: {str(e)}")
        return 1

    return 0
