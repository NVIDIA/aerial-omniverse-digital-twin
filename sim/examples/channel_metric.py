# SPDX-FileCopyrightText: Copyright (c) 2023-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import sys
import numpy as np
from clickhouse_driver import Client
import matplotlib.pyplot as plt
from extract_CFR_sample import import_data

def calc_power(cfr, start_rb=None, num_rbs=None,fft_size=4096):
    """
    Calculate power from CFR data over a specified range of Resource Blocks (RBs).
    Each RB contains 12 subcarriers. For each subcarrier, calculates the Frobenius norm
    of the matrix formed by rx and tx elements.
    
    Args:
        cfr (numpy.ndarray): Channel Frequency Response data
        start_rb (int, optional): Starting Resource Block index. If None, starts from RB 0
        num_rbs (int, optional): Number of Resource Blocks to process. If None, processes all RBs from start_rb
    Returns:
        float: Signal power
    """
    # Calculate matrix norm for each subcarrier
    cfr_scaled = cfr * np.sqrt( fft_size)  # Apply scaling factor
    matrix_norms = np.array([np.linalg.norm(cfr_scaled[i]) for i in range(cfr.shape[0])])/np.sqrt(cfr_scaled[0].size)

    total_rbs = int(len(matrix_norms) /12)
    
    # Handle default indices
    if start_rb is None:
        start_rb = 0
    if num_rbs is None:
        num_rbs = total_rbs - start_rb
    
    # Calculate end RB and convert to subcarrier indices
    end_rb = start_rb + num_rbs
    start_sc = start_rb * 12
    end_sc = min(end_rb * 12, len(matrix_norms))
    
    # Ensure indices are within bounds
    start_sc = max(0, start_sc)
    
    # Calculate power over the specified range using the matrix norms
    signal_power = np.mean(matrix_norms[start_sc:end_sc]**2)
    
    return signal_power

def extract_ue_cfrs_and_positions(host, database, ru_id, ue_id):
    """
    Extract CFRs and route positions for a given UE and RU across all slots.
    
    Args:
        host (str): Clickhouse host address
        database (str): Database name
        ru_id (int): RU ID
        ue_id (int): UE ID
    Returns:
        tuple: (cfrs, route_positions)
            cfrs: Dictionary containing CFRs for each slot
            route_positions: Array of route positions for the UE
    """
    client = Client(host=host, database=database)

    # Get route positions for the UE
    route_positions = client.execute(f"select route_positions from ues where ID=%(ue)s",{"ue": ue_id},)[0][0]
    

    # Get all simulation time indices with CFR output.
    slots_query = f"""
        SELECT DISTINCT time_idx
        FROM {database}.cfrs
        WHERE ru_id = {ru_id} AND ue_id = {ue_id}
        ORDER BY time_idx
    """

    slots = [row[0] for row in client.execute(slots_query)]
    
    # Initialize dictionary to store CFRs for each slot
    cfrs = {}
    
    # Extract CFRs for each slot
    for slot_id in slots:
        fft_size, scs, ue_fc, ru_fc, slot_cfrs = import_data(host, database, slot_id, ru_id, ue_id)
        if slot_id in slot_cfrs and ru_id in slot_cfrs[slot_id] and ue_id in slot_cfrs[slot_id][ru_id]:
            cfrs[slot_id] = slot_cfrs[slot_id][ru_id][ue_id]
    
    if len(cfrs) == 0:
        print(
            f"No CFRs found for RU {ru_id} and UE {ue_id}. "
            "Make sure wideband CFR output is enabled."
        )
        return None, None
    else:
        return cfrs, route_positions

def calculate_power_for_all_slots(host, database, ru_id, ue_id,fft_size=4096):
    """
    Calculate power for all slots.
    
    Args:
        host (str): Clickhouse host address
        database (str): Database name
        ru_id (int): RU ID
        ue_id (int): UE ID
    Returns:
        dict: Dictionary where keys are slot IDs and values are tuples of (power, route_position)
    """
    client = Client(host=host, database=database)
    # Get CFRs and route positions
    cfrs, route_positions = extract_ue_cfrs_and_positions(host, database, ru_id, ue_id)
    
    # Initialize result dictionary
    slot_power_data = {}
    
    # Calculate EM CFR power for each simulation time index.
    for cfr_time_idx, cfr in cfrs.items():
        power = calc_power(cfr, fft_size=fft_size)
        batch_id, slot_id = client.execute(
            f"select batch_idx,slot_idx from time_info where time_idx={cfr_time_idx}"
        )[0]
        route_pos = (
            route_positions[batch_id][slot_id]
            if slot_id < len(route_positions[batch_id])
            else None
        )
        if batch_id not in slot_power_data:
            slot_power_data[batch_id] = {}
        slot_power_data[batch_id][slot_id] = (power, route_pos, None)
    
    return slot_power_data

def calculate_cdf(values):
    """
    Calculate the Cumulative Distribution Function (CDF) of the given values.
    
    Args:
        values (numpy.ndarray): Array of values to calculate CDF for
    Returns:
        tuple: (bin_edges, cdf_values)
            bin_edges: Array of bin edges
            cdf_values: Array of corresponding CDF values
    """
    # Remove NaN and infinity values before calculating histogram
    valid_values = values[np.isfinite(values)]
    
    if len(valid_values) == 0:
        return np.array([]), np.array([])
    
    hist, bin_edges = np.histogram(valid_values, bins='auto', density=True)
    cdf = np.cumsum(hist)
    cdf = cdf / cdf[-1]  # Normalize
    return bin_edges[:-1], cdf

def calculate_noise_power(noise_floor_dbm=-174, subcarrier_spacing_hz=30e3, fft_size=4096):
    """
    Calculate the noise power in linear scale.
    
    Args:
        noise_floor_dbm (float): Noise floor in dBm (default: -174 dBm)
        subcarrier_spacing_hz (float): Subcarrier spacing in Hz (default: 30 kHz)
        fft_size (int): FFT size (default: 4096)
    Returns:
        float: Noise power in linear scale
    """
    dbm_to_db=30
    noise_db = noise_floor_dbm + 10 * np.log10(subcarrier_spacing_hz * fft_size) - dbm_to_db

    # Convert to linear scale
    noise_power = np.power(10, (noise_db / 10.0))
    return noise_power

def calculate_snr(host, database, ru_id, ue_id):
    """
    Calculate the Signal-to-Noise Ratio (SNR) across all slots.
    
    Args:
        host (str): Clickhouse host address
        database (str): Database name
        ru_id (int): RU ID
        ue_id (int): UE ID

    Returns:
        tuple: (cfrs_snr, preEqsnr_value,rsrp_effective )
            cfrs_snr: Array of SNR values calculated from CFRs
            preEqsnr_value: Array of pre-equalization SNR values
            rsrp_effective: Array of effective RSRP values
    """
    client = Client(host=host, database=database)
    ru=client.execute(f"select * from rus where ID={ru_id}")[0]
    fft_size=ru[2]
    scs = ru[1]
    # Get power data for all slots
    power_data = calculate_power_for_all_slots(host, database, ru_id, ue_id,fft_size=fft_size)
    power_values = {}
    preEqsnr_value = {}
    for batch_id, slots in power_data.items():
        power_values[batch_id] = []
        preEqsnr_value[batch_id] = []
        for _, (power, _, preEqSinr) in slots.items():
            if power is not None:
                power_values[batch_id].append(power)
            if preEqSinr is not None:
                preEqsnr_value[batch_id].append(preEqSinr)
            
    # Calculate noise power
    noise_power = calculate_noise_power(noise_floor_dbm=-174, subcarrier_spacing_hz=scs, fft_size=fft_size)

    # Calculate SNR
    cfrs_snr = {batch_id: np.array(powers) / noise_power for batch_id, powers in power_values.items()}

    #Calculate effective RSRP
    rsrp_effective = {batch_id: np.array(powers) + noise_power for batch_id, powers in power_values.items()}
    return cfrs_snr, preEqsnr_value, rsrp_effective

def parse_args():
    parser = argparse.ArgumentParser(description='Calculate RSRP and SNR')
    parser.add_argument('--host', default='localhost', help='clickhouse host address')
    parser.add_argument('--database', required=True, help='Target database name')
    parser.add_argument("--RU", type=int, dest="ru", help="Specifies the RU ID", required=True)
    parser.add_argument("--UE", type=int, dest="ue", help="Specifies the UE ID", required=True)    
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    ru_id = args.ru
    ue_id = args.ue
    database=args.database
    host=args.host

    client = Client(host=host, database=database)
    databases = client.execute("SHOW DATABASES")
    if database not in [db[0] for db in databases]:
        print(f"Error: Database '{database}' does not exist")
        sys.exit(1)
    
    # Check if UE and RU exist in the database
    ue_exists = client.execute(f"SELECT count(*) FROM {database}.ues WHERE ID = {ue_id}")[0][0]
    ru_exists = client.execute(f"SELECT count(*) FROM {database}.rus WHERE ID = {ru_id}")[0][0]
    
    if not ue_exists:
        print(f"Error: UE ID {ue_id} not found in the database")
        sys.exit(1)
    if not ru_exists:
        print(f"Error: RU ID {ru_id} not found in the database")
        sys.exit(1)

    
    # Calculate SNRs
    cfrs_snr, preEqsnr, rsrp_effective = calculate_snr(
        host=host,
        database=database,
        ru_id=ru_id,
        ue_id=ue_id
    )

    # Print comparison of SNR values

    for batch_id in preEqsnr:
        if  preEqsnr[batch_id]:
            print("Comparing preEqSinr and snr values:")
            print("preEqSinr,cfrssnr (dB)")
            for idx, (pre_eq, cfr_val) in enumerate(zip(preEqsnr[batch_id],cfrs_snr[batch_id])):
                print(f"{pre_eq},{10*np.log10(cfr_val)}")


    # Calculate CDFs for both SNR values
    # Flatten all batches into a single array for cfrs_snr_db
    all_cfrs_snr = np.concatenate([arr for arr in cfrs_snr.values()])
    cfrs_snr_db = 10 * np.log10(all_cfrs_snr)
    x_values_cfrs, cdf_values_cfrs = calculate_cdf(cfrs_snr_db)
    
    # Flatten all batches into a single array for preEqsnr
    all_preEqsnr = np.concatenate([np.array(vals) for vals in preEqsnr.values()])
    if all_preEqsnr.size and not np.any(all_preEqsnr == None):
        x_values_preEq, cdf_values_preEq = calculate_cdf(all_preEqsnr)
        # Plot both CDFs
        plt.figure()
        plt.plot(x_values_cfrs, cdf_values_cfrs, label='CFRs SNR')
        plt.plot(x_values_preEq, cdf_values_preEq, label='Pre-EQ SNR')
        plt.xlabel('SNR (dB)')
        plt.ylabel('CDF')
        plt.title('CDF of Signal-to-Noise Ratio')
        plt.grid(True)
        plt.legend()
    else:
        # Plot only CFRs SNR CDF        
        plt.plot(x_values_cfrs, cdf_values_cfrs, label='CFRs SNR')
        plt.xlabel('SNR (dB)')
        plt.ylabel('CDF')
        plt.title('CDF of Signal-to-Noise Ratio')
        plt.grid(True)
        plt.legend()
    
