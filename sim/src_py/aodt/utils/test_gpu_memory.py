# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test that allocator caches are actually handed back to the driver.

The regression these guard: a Python-level free drops ``memory_allocated`` to
zero while ``cudaMemGetInfo`` -- the only thing the C++ DT/RAN/EM-solver guards
can read -- still counts the bytes as in use.

Run:
    pytest src_py/aodt/utils/test_gpu_memory.py -v
"""

# pylint: disable=too-few-public-methods

import sys

import pytest
import cupy as cp

from aodt.utils.gpu_memory import release_torch_cupy_cached_device_memory

_MIB = 1024**2
_TEST_ALLOC_BYTES = 256 * _MIB
# cudaMemGetInfo is process-global: anything else sharing the device moves it
# under us. Require most of the block back rather than an exact match.
_RECLAIM_FRACTION = 0.75


def _free_bytes() -> int:
    """Free device bytes as cudaMemGetInfo reports them."""
    return int(cp.cuda.runtime.memGetInfo()[0])


def test_release_is_noop_without_gpu_libraries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No torch/cupy in the process means no cache and no CUDA context."""
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "cupy", None)

    assert release_torch_cupy_cached_device_memory("no gpu libraries") == 0


def test_release_survives_a_broken_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    """A binding that raises must be logged, not propagated to the caller.

    This runs in every teardown path, including the one handling an exception;
    it may never be the reason a cleanup fails.
    """

    class _Exploding:
        def __getattr__(self, name: str) -> object:
            raise RuntimeError(f"binding is broken: {name}")

    monkeypatch.setitem(sys.modules, "torch", _Exploding())
    monkeypatch.setitem(sys.modules, "cupy", _Exploding())

    assert release_torch_cupy_cached_device_memory("broken binding") == 0


def test_cupy_pool_is_returned_to_the_driver() -> None:
    """Cached CuPy blocks return to the driver via free_all_blocks(); the helper calls it."""
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device available")

    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()

    baseline = _free_bytes()
    arr = cp.empty(_TEST_ALLOC_BYTES, dtype=cp.uint8)
    assert _free_bytes() < baseline

    del arr
    cp.cuda.Stream.null.synchronize()

    # The bug: the block is free as far as CuPy is concerned, and still gone as
    # far as cudaMemGetInfo (and therefore the whole C++ side) is concerned.
    assert pool.used_bytes() == 0
    assert pool.total_bytes() >= _TEST_ALLOC_BYTES
    assert baseline - _free_bytes() >= _TEST_ALLOC_BYTES * _RECLAIM_FRACTION

    release_torch_cupy_cached_device_memory("cupy pool test")

    assert pool.total_bytes() == 0
    assert _free_bytes() >= baseline - (_TEST_ALLOC_BYTES * (1 - _RECLAIM_FRACTION))


def test_torch_cache_is_returned_to_the_driver() -> None:
    """Reserved PyTorch segments return to the driver via empty_cache(); the helper calls it."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available to torch")

    torch.cuda.init()
    torch.cuda.empty_cache()

    baseline = _free_bytes()
    buf = torch.empty(_TEST_ALLOC_BYTES, dtype=torch.uint8, device="cuda")
    assert _free_bytes() < baseline

    del buf
    torch.cuda.synchronize()

    # The bug, stated as an assertion: torch says it released everything...
    assert torch.cuda.memory_allocated() == 0
    # ...while the driver still counts the segment as in use.
    assert torch.cuda.memory_reserved() >= _TEST_ALLOC_BYTES
    assert baseline - _free_bytes() >= _TEST_ALLOC_BYTES * _RECLAIM_FRACTION

    reclaimed = release_torch_cupy_cached_device_memory("torch cache test")

    assert torch.cuda.memory_reserved() == 0
    assert reclaimed >= _TEST_ALLOC_BYTES * _RECLAIM_FRACTION
    assert _free_bytes() >= baseline - (_TEST_ALLOC_BYTES * (1 - _RECLAIM_FRACTION))
