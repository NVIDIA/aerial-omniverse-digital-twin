# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import matplotlib.pyplot as plt
import numpy as np


def print_status(associations, ueGrp, MCS, schedule, layers, SINR, CRC, rates, slot):

    for cid in associations.keys():
        print("-----------------------------------------------------------")
        print("cell id:", cid)
        print(f"    uid      MCS      PRBs         layers     SINR     CRC      rate")
        ue_idx = 0
        for ueg_idx, grp in enumerate(ueGrp[cid]):
            print(f"UEG {ueg_idx}:")

            for uid in grp:                

                avg_sinr = 0
                for k in range(schedule[uid][0], schedule[uid][1]):
                    avg_sinr += np.power(10, SINR[uid][k] / 10)
                sz_allocation = schedule[uid][1] - schedule[uid][0]
                avg_sinr = 10 * np.log10(avg_sinr / sz_allocation)

                # TODO: try a percentile of the SINRs in place of their mean
                # tmp_snrs = [np.power(10, x / 10) for x in SINR[uid].values()]
                # avg_sinr = 10 * np.log10(np.percentile(tmp_snrs, 25))

                print(f"   {uid}      {MCS[cid][uid]:2d}     {str(schedule[uid]):>10}    {str(layers[cid][uid]):>8}    {avg_sinr:5.2f}    {CRC[cid][ue_idx]:>8}    {rates[uid]['dataRate'][slot]/1e6:.1f} Mbps")
                ue_idx += 1
                
def plot_rx(cfg, associations, rx_signals):

    for cid in associations.keys():
        
        plt.subplots(2, cfg.ue_panel_el // 2)
        
        for layer in range(cfg.ue_panel_el):
            ax = plt.subplot(2, cfg.ue_panel_el // 2, layer+1)
            
            for arti_cell_idx in range(len(rx_signals[cid])):
                plt.scatter(
                    rx_signals[cid][arti_cell_idx][:, 5, layer].real, rx_signals[cid][arti_cell_idx][:, 5, layer].imag, color="C1"
                )
        
            ax.set_title(f"layer {layer}")

        plt.savefig(f"debug_rx_signal_{cid}.png")