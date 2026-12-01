# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime setup the seam performs before entering the calibration core.

Choosing a computation device and seeding process-global RNGs touch the
process and the environment, so they stay on the Python side. ``cal_runner``
calls them directly, after measurement parsing and before
``run_calibration_pipeline``; the pipeline receives the resolved device as a
string argument and performs no runtime setup of its own.
"""

import logging
import os
import random
from typing import Optional

import numpy as np
import torch

from aodt.calibration import CalTargets  # type: ignore[attr-defined]
from aodt.calibration.cal_records import DEFAULT_NUM_GPUS

#: Seed for every process-global RNG, so two runs of the same config produce
#: the same result.
GLOBAL_RNG_SEED = 42


class CalibrationLaunchError(RuntimeError):
    """The GPU launch context was refused before the native pipeline."""


def device_selection(device_id: Optional[int]) -> torch.device:
    """Select computation device (CUDA GPU or CPU).

    ``cuda:<device_id>`` when the id is an ordinal this host actually has,
    else ``cuda:0`` with a warning; CPU fallback when CUDA is unavailable.
    An id valid on one container is out of range on another, so the bound
    is checked here rather than at first use.
    """
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        # type(...) is int, not isinstance: bool subclasses int, so
        # isinstance(True, int) passes and True would select cuda:1.
        # pylint: disable-next=unidiomatic-typecheck
        if type(device_id) is int and 0 <= device_id < device_count:
            device = torch.device(f"cuda:{device_id}")
        else:
            if device_id is not None:
                logging.warning(
                    f"Requested device_id={device_id!r} is not a valid GPU "
                    f"ordinal on this host ({device_count} GPU(s) visible); "
                    f"falling back to cuda:0"
                )
            device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    return device


def set_deterministic_seeds(seed: int) -> None:
    """Seed random/numpy/torch (CPU + CUDA) for reproducibility in one call.

    Every RNG the run touches, plus the cudnn deterministic/benchmark flags
    and the CUBLAS workspace env knob (set before any CUDA context exists,
    since cuBLAS only reads it at context init). ``PYTHONHASHSEED`` is also
    set here for any subprocess that inherits this environment, but it
    cannot make *this* process's own hashing deterministic -- that seed is
    fixed at interpreter startup, before any Python code (including this
    function) runs. A caller needing this process's own hashing pinned has
    to set it before the interpreter starts (launcher-level), which no
    in-process call can do.
    """
    # cuBLAS reads this at CUDA context creation, so it must be set before
    # any CUDA touch in this function -- torch.cuda.init() below, and
    # possibly torch.manual_seed/torch.cuda.is_available() themselves.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        # torch.cuda.manual_seed* only QUEUES the seed while torch's own CUDA
        # state is uninitialised, and the queued call would fire on the first
        # python-side CUDA touch. Initialise torch.cuda here so the seed lands
        # now.
        torch.cuda.init()  # type: ignore[no-untyped-call]
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_requested_num_gpus(requested_num_gpus: Optional[int]) -> int:
    """Return the requested num_gpus, defaulting a missing request.

    The request is resolved at the launch-validation stage of the entry, so
    the default lands here.
    """
    if requested_num_gpus is None:
        return DEFAULT_NUM_GPUS
    return int(requested_num_gpus)


def validate_gpu_launch(requested_num_gpus: Optional[int]) -> bool:
    """Return whether this process can launch single-device calibration."""
    req = ensure_requested_num_gpus(requested_num_gpus)

    has_distributed_env = any(
        name in os.environ for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    )

    if req is not None and req <= 0:
        logging.error(f"num_gpus must be > 0, got {req}")
        return False

    if req > 1:
        logging.error(
            f"Multi-GPU calibration is disabled; requested num_gpus={req}. "
            "Set num_gpus=1 to run calibration."
        )
        return False

    if has_distributed_env:
        logging.error(
            "Distributed torchrun/DDP environment variables are unsupported "
            "for calibration. Unset RANK, WORLD_SIZE, and LOCAL_RANK, then "
            "run with num_gpus=1."
        )
        return False

    if not torch.cuda.is_available():
        logging.error(
            f"CUDA is unavailable: requested num_gpus={req} "
            f"(requested_num_gpus={requested_num_gpus})"
        )
        return False

    available_devices = torch.cuda.device_count()
    if available_devices < req:
        logging.error(
            f"Insufficient CUDA devices: requested num_gpus={req} "
            f"(requested_num_gpus={requested_num_gpus}), "
            f"available={available_devices}"
        )
        return False

    return True


def log_calibration_recap(
    num_measured_links: int,
    targets: Optional[CalTargets],
    local_staging_dir: Optional[str],
) -> None:
    """Log the calibration config summary before entering the core.

    Covers targets, measurements, and the staging dir.
    """
    logging.info("Calibration Configuration:")
    logging.info(f"  - Targets: {targets}")
    logging.info(f"  - Measurements: {num_measured_links} link(s)")

    logging.debug(f"Calibration local staging dir: {local_staging_dir}")
