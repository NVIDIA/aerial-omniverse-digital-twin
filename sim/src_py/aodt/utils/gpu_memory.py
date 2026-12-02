# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Return allocator-cached device memory to the driver at phase boundaries.

The DT server is a single long-lived process in which a simulation and a
calibration take turns owning the GPU. Both PyTorch and CuPy keep freed blocks
in a process-local cache instead of handing them back to the driver, so a phase
that has released everything it owns still looks fully resident to
``cudaMemGetInfo`` -- which is the only thing the C++ side can read. The C++
side guards its memory estimate against ``used = total - free`` and sizes its
pools from the measured free memory, so a phantom ``used`` either refuses the
next phase or silently gives it undersized pools.

Calling :func:`release_torch_cupy_cached_device_memory` when ownership of the GPU passes
between phases makes the driver's view match reality again. The CUDA async
mempool (``cudaMallocAsync``/``cudaFreeAsync``, what the EM solver uses) already
returns memory on a stream sync and needs nothing here.
"""

import gc
import logging
import sys
from typing import Optional

_BYTES_IN_GIB = 1024.0**3


def _free_device_bytes() -> Optional[int]:
    """Free device bytes as ``cudaMemGetInfo`` reports them, or None.

    Deliberately reuses whichever CUDA binding is already imported: this must
    never be the call that creates a CUDA context.
    """
    cupy = sys.modules.get("cupy")
    if cupy is not None:
        try:
            return int(cupy.cuda.runtime.memGetInfo()[0])
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logging.debug(f"free device bytes via cupy unavailable: {exc}")

    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            return int(torch.cuda.mem_get_info()[0])
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logging.debug(f"free device bytes via torch unavailable: {exc}")

    return None


def _release_torch_cache() -> bool:
    """Empty the PyTorch caching allocator. Returns True if it ran."""
    # sys.modules, not `import torch`: if this process never imported torch
    # there is no cache to trim, and importing it here would pull in a heavy
    # dependency (and a CUDA context) for nothing.
    torch = sys.modules.get("torch")
    if torch is None:
        return False

    try:
        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return False
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        return True
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logging.warning(f"Failed to empty the torch CUDA cache: {exc}")
        return False


def _release_cupy_cache() -> bool:
    """Free the CuPy device and pinned pools. Returns True if it ran."""
    cupy = sys.modules.get("cupy")
    if cupy is None:
        return False

    try:
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()
        return True
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logging.warning(f"Failed to free the CuPy memory pools: {exc}")
        return False


def release_torch_cupy_cached_device_memory(label: str) -> int:
    """Hand allocator-cached device memory back to the driver.

    Safe to call unconditionally: it is a no-op on a process that never touched
    the GPU, and it never creates a CUDA context of its own.

    Args:
        label: Phase name for the log line, e.g. ``"after calibration"``.

    Returns:
        Bytes returned to the driver, or 0 when nothing could be measured or
        nothing was cached.
    """
    # Tensors trapped in reference cycles are still live as far as the caching
    # allocator is concerned; collect before asking it to release.
    gc.collect()

    free_before = _free_device_bytes()
    released_torch = _release_torch_cache()
    released_cupy = _release_cupy_cache()

    if not (released_torch or released_cupy):
        return 0

    free_after = _free_device_bytes()
    if free_before is None or free_after is None:
        logging.info(f"{label}: released cached device memory (size unknown)")
        return 0

    reclaimed = max(0, free_after - free_before)
    logging.info(
        f"{label}: released {reclaimed / _BYTES_IN_GIB:.2f} GiB of cached device "
        f"memory (free {free_before / _BYTES_IN_GIB:.2f} -> "
        f"{free_after / _BYTES_IN_GIB:.2f} GiB)"
    )
    return reclaimed
