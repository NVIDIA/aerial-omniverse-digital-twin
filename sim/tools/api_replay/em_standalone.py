# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import cupy as cp
import sys
import pickle
import nvtx
import logging

from aodt.utils import (  # type: ignore[attr-defined]
    I32Vec,
    U32Vec,
    StringVec,
    DeviceComplexVec,
    DeviceComplex2DVec,
    FloatVec,
    Float3Vec,
    IntPairVec,
    Float3,
    IPtrVec,
    U32VecVec,
)

from aodt.emsolver import (  # type: ignore[attr-defined]
    supported_cuda_architectures,
    TXInfo,
    RXInfo,
    TXInfoVec,
    RXInfoVec,
    AntennaInfo,
    GeometryInfo,
    RTConfig,
    AerialEMSolver,
    EMDiffuseType,
    AntennaType,
    AntennaPanel,
    AntennaPattern,
    PatternVec,
    RayPathVec,
    Matrix4x4,
    PanelVec,
    CIRResultVec,
)




def slot_dump_type(path : str):
    """
    Determine the dump type based on the presence of specific files.

    Args:
        path (str): The directory to check.

    Returns:
        str: The dump type, one of 'RUN', 'ALLOCATE', or 'CONSTRUCTOR'.
    """

    # Define the possible dump types and corresponding file names
    dump_types = {
        "RUN": "symbol_idx",
        "ALLOCATE": "samples_per_slot",
        "CONSTRUCTOR": None,  # Default to CONSTRUCTOR if none match
    }

    # Check for the existence of each file and return the corresponding dump type
    for dump_type, file_name in dump_types.items():
        if file_name:
            if os.path.exists(os.path.join(path, file_name)):
                return dump_type

    # If no specific file is found, default to CONSTRUCTOR
    return "CONSTRUCTOR"


def load(path : str):
    return pickle.load(open(path, "rb"))


if __name__ == "__main__":
    last_slot = sys.argv[1]

    stream = cp.cuda.Stream()
    logging.basicConfig(level=logging.DEBUG)

    for slot in range(int(last_slot) + 1):
        call_type = slot_dump_type(f"{slot}")

        if call_type == "CONSTRUCTOR":
            # slot
            print(f"Slot {slot} calling constructor")

            # load data
            # tx_info = load(f"{slot}/tx_info")
            tx_info = pickle.load(open(f"{slot}/tx_info", "rb"))
            rx_info = load(f"{slot}/rx_info")
            antenna_info = load(f"{slot}/antenna_info")
            geometry_info = load(f"{slot}/geometry_info")
            rt_cfg = load(f"{slot}/rt_cfg")

            with nvtx.annotate(f"Slot Constructor:{slot}"):
                solver = AerialEMSolver(
                    TXInfoVec(tx_info), RXInfoVec(rx_info), antenna_info, geometry_info, rt_cfg, stream.ptr
                )
                solver.register_py_logger()
        elif call_type == "ALLOCATE":
            print(f"Slot {slot} calling allocate")

            # deallocate cfrs if already defined previously
            try:
                if d_cfrs:
                    solver.deallocate_device_mem_for_results(rt_cfg, d_cfrs, d_tau_mins)
            except:
                pass

            # load data
            tx_info = load(f"{slot}/tx_info")
            rx_info = load(f"{slot}/rx_info")
            tx_indices = load(f"{slot}/tx_indices")
            rx_indices = load(f"{slot}/rx_indices")
            rt_cfg = load(f"{slot}/rt_cfg")
            samples_per_slot = load(f"{slot}/samples_per_slot")

            d_cfrs = IPtrVec([0 for _ in tx_indices])
            d_tau_mins = IPtrVec([0 for _ in tx_indices])
            d_cir_results = CIRResultVec([])

            with nvtx.annotate(f"Slot allocate:{slot}"):
                solver.allocate_device_mem_for_results(
                    TXInfoVec(tx_info),
                    RXInfoVec(rx_info),
                    U32Vec(tx_indices),
                    U32VecVec(rx_indices),
                    rt_cfg,
                    samples_per_slot,
                    d_cfrs,
                    d_tau_mins,
                    d_cir_results,
                )
        elif call_type == "RUN":
            print(f"Slot {slot} calling runEMSolver")
            ray_paths = RayPathVec([])

            # load data
            tx_info = load(f"{slot}/tx_info")
            rx_info = load(f"{slot}/rx_info")
            antenna_info = load(f"{slot}/antenna_info")
            geometry_info = load(f"{slot}/geometry_info")
            tx_indices = load(f"{slot}/tx_indices")
            rx_indices = load(f"{slot}/rx_indices")
            rt_cfg = load(f"{slot}/rt_cfg")
            symbol_idx = load(f"{slot}/symbol_idx")
            samples_per_slot = load(f"{slot}/samples_per_slot")

            with nvtx.annotate(f"Slot RunEMSolver:{slot}"):
                solver.run_em_solver(
                    0,
                    TXInfoVec(tx_info),
                    RXInfoVec(rx_info),
                    antenna_info,
                    geometry_info,
                    U32Vec(tx_indices),
                    U32VecVec(rx_indices),
                    rt_cfg,
                    symbol_idx,
                    samples_per_slot,
                    ray_paths,
                    d_cfrs,
                    d_tau_mins,
                    d_cir_results,
                )
