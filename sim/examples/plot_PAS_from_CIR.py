# SPDX-FileCopyrightText: Copyright (c) 2023-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import argparse
import pickle
import matplotlib.pyplot as plt
from clickhouse_driver import Client
from utils import get_database_schema

# This is an exemplary script that demonstrates the usage of 'raypaths' database for calculating and
# plotting the Power Angular Spectrum. PAS is calculated for for one tx-rx link, for one instance in time.

def parse_int_triple(value):
    """
    Parse a string representation of a triple (length-3 tuple) of integers.
    
    Args:
        value (str): String in format "1,2,3" or "(1,2,3)"
    
    Returns:
        tuple: Tuple of exactly three integers
    """
    # Remove parentheses and whitespace if present
    value = value.strip('()')
    # Split by comma and convert to integers
    try:
        parts = [int(x.strip()) for x in value.split(',')]
        if len(parts) != 3:
            raise argparse.ArgumentTypeError(f"Expected exactly 3 integers, got {len(parts)}: {value}")
        return tuple(parts)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid triple format: {value}. Expected format: '1,2,3' or '(1,2,3)'")

if __name__ == "__main__":
    
    base = argparse.ArgumentParser()

    base.add_argument(
        "--hostname",
        type=str,
        dest="hostname",
        help="Specifies the cliockhouse host",
        required=True,
    )

    base.add_argument(
        "--database",
        type=str,
        dest="database",
        help="Specifies the database",
        required=True,
    )

    base.add_argument(
        "--sample",
        type=int,
        dest="sample_idx",
        help="Specifies the sample",
        required=True,
    )

    base.add_argument(
        "--angle",
        type=str,
        dest="angle",
        choices=["azimuth", "zenith"],
        default="azimuth",
        help="Specifies whether to focus on azimuth or zenith",
        required=True,
    )

    base.add_argument(
        "--RU",
        type=int,
        dest="ru",
        help="Specifies the RU ID",
        required=True,
    )

    base.add_argument(
        "--UE",
        type=int,
        dest="ue",
        help="Specifies the UE ID",
        required=True,
    )

    base.add_argument(
        "--suppress",
        action="store_true",
        dest="is_suppress",
        default=False,
    )

    base.add_argument(
        "--ru-ant-el",
        type=parse_int_triple,
        dest="ru_ant_el",
        help="RU antenna elements triple in format '1,2,3' or '(1,2,3)' , where format is (h,v,p) for horizontal, vertical and polarization respectively",
        required=False,
        default=(0,0,0)
    )

    base.add_argument(
        "--ue-ant-el",
        type=parse_int_triple,
        dest="ue_ant_el",
        help="UE antenna elements triple in format '1,2,3' or '(1,2,3)' , where format is (h,v,p) for horizontal, vertical and polarization respectively",
        required=False,
        default=(0,0,0)
    )
    
    args = base.parse_args()
    client = Client(host=args.hostname,database=args.database)

    # Use first two elements of tuples for database indexing
    ru_ant_idx = args.ru_ant_el[:2] if args.ru_ant_el else None
    ue_ant_idx = args.ue_ant_el[:2] if args.ue_ant_el else None
    
    # Use last elements for polarization indexing
    ru_pol_idx = args.ru_ant_el[-1] if args.ru_ant_el else None
    ue_pol_idx = args.ue_ant_el[-1] if args.ue_ant_el else None
    
    # Create combined polarization index with ru_pol_idx as MSB and ue_pol_idx as LSB
    pol_index = (ru_pol_idx << 1) | ue_pol_idx if (ru_pol_idx is not None and ue_pol_idx is not None) else None
    
    paths=client.execute(f"select * from {args.database}.raypaths where time_idx={args.sample_idx} and ru_id={args.ru} and ue_id={args.ue} and ru_ant_el={ru_ant_idx} and ue_ant_el={ue_ant_idx}")

    # Check if any paths were found
    if not paths:
        print("No raypaths found for the given parameters. Please check your arguments. If antenna elements are specified, ensure that all antenaa pairs are opt-in in raypaths table")
        exit(1)

    fig = plt.figure(figsize=(2 * 6.5, 2 * 4.8))

    plt.xlim([-180, 180])
    plt.ylim([-170, -70])

    db_ind = get_database_schema(client=client)['col_index'] # read index of each column in each table


    raypaths_point_idx=db_ind['raypaths']['points']
    raypaths_normals_idx=db_ind['raypaths']['normals']
    raypaths_tap_real_idx=db_ind['raypaths']['ampl_re']
    raypaths_tap_imag_idx=db_ind['raypaths']['ampl_im']

    for ray_idx in np.arange(0,len(paths)):
        ray =paths[ray_idx]
        ru_boresight = np.array(ray[raypaths_normals_idx][0]) #normals for tx0-rx0

        doa = (
            np.array(ray[raypaths_point_idx][1]) - np.array(ray[raypaths_point_idx][0]) #points for tx0-rx0
        ) / np.linalg.norm(
            np.array(ray[raypaths_point_idx][1]) - np.array(ray[raypaths_point_idx][0]), 2
        )
        as_theta = np.arccos(ru_boresight[2])
        as_phi = np.arctan2(ru_boresight[1], ru_boresight[0])

        as_theta_doa = np.arccos(doa[2])
        as_phi_doa = np.arctan2(doa[1], doa[0])

        as_theta = as_theta_doa - as_theta
        as_phi = as_phi_doa - as_phi

        if as_phi > np.pi:
            as_phi = as_phi - 2 * np.pi
        elif as_phi < -np.pi:
            as_phi = as_phi + 2 * np.pi

        if args.angle == "azimuth":
            as_angle = as_phi
        else:
            as_angle = as_theta

        if ray[raypaths_tap_real_idx][pol_index] != 0 or ray[raypaths_tap_imag_idx][pol_index] != 0:
            power = 10 * np.log10(ray[raypaths_tap_real_idx][pol_index]**2 + ray[raypaths_tap_imag_idx][pol_index]**2) + 30 #Power in dBm

            color = "C0"

            plt.plot(
                180 * as_angle / np.pi,
                power,
                marker="o",
                linestyle="None",
                color=color,
            )

            if not args.is_suppress:
                plt.text(180 * as_angle / np.pi, power, str(ray_idx))

            plt.title("Azimuth of Departure PAS")
            plt.gca().invert_xaxis()
            plt.grid(True)
            if args.angle == "azimuth":
                plt.xlabel(r"$\phi$ [deg]")
            else:
                plt.xlabel(r"$\theta$ [deg]")
            plt.ylabel("Power [dBm]")

    plt.savefig(f"pas-{args.angle}-{str(args.sample_idx).zfill(6)}.png", dpi=300)
    plt.show()
