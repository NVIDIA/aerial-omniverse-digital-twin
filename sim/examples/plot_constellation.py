# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import matplotlib.pyplot as plt

def plot(cfg, cid, tx_signal, full_rx_signal, layers):

    rx_signal = np.zeros(tx_signal.shape, dtype=complex)

    layer_count = 0

    for idx, rnti in enumerate(cfg.rntis):

        rnti_layers = len(layers[cid][rnti])

        rx_signal[:, :, layer_count : layer_count + rnti_layers] = full_rx_signal[
            :, :,idx * cfg.ue_panel_el + np.array(layers[cid][rnti])
        ]

        layer_count += rnti_layers

    # plt.figure()
    plt.subplots(2, 2)

    # savemat('check.mat',mdict={'rx_signal': rx_signal, 'tx_signal': tx_signal
    # })

    # sys.exit()

    ch_signal = np.divide(rx_signal, tx_signal)

    total = ch_signal.shape[0]
    # print(total)

    layer_count = 0
    for idx, rnti in enumerate(layers[cid].keys()):
        plt.subplot(2, 2, idx + 1)

        plt.scatter(
            rx_signal[:, 5, layer_count + layers[cid][rnti][0]].real,
            rx_signal[:, 5, layer_count + layers[cid][rnti][0]].imag,
        )

        layer_count += len(layers[cid][rnti])

    plt.savefig("mod_temp.png") 