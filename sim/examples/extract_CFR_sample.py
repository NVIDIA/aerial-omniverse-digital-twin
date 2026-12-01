# SPDX-FileCopyrightText: Copyright (c) 2023-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


#Output of the scripts is a nested dictionary: e.g.
# data[sample_idx]: dictionary with, sample index(integer) as the  label
# data[sample_idx][ru_id]: dictionary at sample 'sample_idx' with, RU id (integer) as the  label
# data[sample_idx][ru_id][ue_id]: dictionary at sample 'sample_idx' and 'ru_id' with, UE id (integer) as the  label
# data[sample_idx][ru_id][ue_id][k,ue,ru]: 3D array indexed by the subcarrier, k, receive antenna index , transmit antenna index.
# The transmit and receive antenna index are flattened in the following order:  [(h0,v0_p0) (h0,v0_p1), ... (h0,vMax_p0), (h0,vMax_p1) ,(h1,v0_p0) (h1,v0_p1), ... (hMax,vMax_p0), (hMax,vMax_p1)]

import argparse
import pickle
import gc
import numpy as np
from clickhouse_driver import Client
from utils import get_database_schema
import logging

N_FFT=4096

def import_data(hostname, database, s_idx, ru_id, ue_id):
    try:
        with Client(host=hostname, database=database, port=9000) as client:
            
            sample = client.execute(f"select * from cfrs where time_idx={s_idx} and ru_id={ru_id} and ue_id={ue_id}")
            if len(sample) == 0:
                logging.error(f"The table {database}.cfrs does not contain the sample tuple <time_idx={s_idx}, ru_id={ru_id}, ue_id={ue_id}>")
                time_ru_ue_tuples = client.execute(f"SELECT DISTINCT time_idx, ru_id, ue_id FROM cfrs where time_idx={s_idx}")
                logging.warning(f"Available choices for time_idx={s_idx}: {(', '.join([f'(ru_id={t[1]}, ue_id={t[2]})' for t in time_ru_ue_tuples]))}")
                return 0, 0, [], [], {}
            
            db_ind = get_database_schema(client=client)['col_index'] # read index of each column in each table
            db_cfr_ind = db_ind['cfrs'] # index of each entry in DB for cfrs

            ue=client.execute(f"select * from ues where ID={ue_id}")[0]
            ru=client.execute(f"select * from rus where ID={ru_id}")[0]
            fft_size=ru[db_ind['rus']['fft_size']]
            scs = ru[db_ind['rus']['subcarrier_spacing']]

            #UE/RU ID are at  element 6/8 in UE/RU schemea respectively
            ue_panel_id = ue[db_ind['ues']['panel']][0] # ue[0]: entry. ue[0][db_ind['ues']['panel']]: a list of panel_id used by this ue
            ru_panel_id = ru[db_ind['rus']['panel']][0]
            ue_panel = client.execute(f"select * from panels where panel_id={ue_panel_id}")[0]
            ru_panel = client.execute(f"select * from panels where panel_id={ru_panel_id}")[0]
            ue_fc = ue_panel[db_ind['panels']['frequencies']] # a list
            ru_fc = ru_panel[db_ind['panels']['frequencies']]

            id_pol = db_ind['panels']['dual_polarized']
            id_nh = db_ind['panels']['num_loc_antenna_horz']
            id_nv = db_ind['panels']['num_loc_antenna_vert']

            n_ue_h=ue_panel[id_nh] # ue_panel[0] since ue_panel is a list with size = 1
            n_ue_v=ue_panel[id_nv]
            n_ue_p=ue_panel[id_pol]+1 #Boolean to int for Polarization
            n_ru_h=ru_panel[id_nh]
            n_ru_v=ru_panel[id_nv]
            n_ru_p=ru_panel[id_pol]+1
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to execute database query, Error: {e} ")
        return 0, 0, [], [], {}

    data = {}

    for idx in np.arange(0,len(sample)):
        sample_idx=sample[idx][db_cfr_ind['time_idx']]
        ru_id=sample[idx][db_cfr_ind['ru_id']]
        ue_id=sample[idx][db_cfr_ind['ue_id']]
        ru_ant_el=sample[idx][db_cfr_ind['ru_ant_el']]
        ue_ant_el=sample[idx][db_cfr_ind['ue_ant_el']]
        cfr_re=sample[idx][db_cfr_ind['cfr_re']]
        cfr_im=sample[idx][db_cfr_ind['cfr_im']]

        ru_h=ru_ant_el[0] # tuple(hor, ver, pol). Hard-coded index required since it is not part of DB column
        ru_v=ru_ant_el[1]
        ru_pol_idx=ru_ant_el[2]

        ue_h=ue_ant_el[0] # tuple(hor, ver, pol). Hard-coded index required since it is not part of DB column
        ue_v=ue_ant_el[1]
        ue_pol_idx=ue_ant_el[2]

        if (not(sample_idx in data.keys())):
                data[sample_idx]={}

        ru_cm_idx = (n_ru_v * ru_h + ru_v) * n_ru_p + ru_pol_idx
        ue_cm_idx = (n_ue_v * ue_h + ue_v) * n_ue_p + ue_pol_idx

        buffer_ru = data[sample_idx].get(ru_id, {})
        buffer_ue = buffer_ru.get(ue_id, np.zeros((N_FFT, n_ue_h * n_ue_v * n_ue_p, n_ru_h * n_ru_v * n_ru_p), dtype=complex))
        for freq_idx in np.arange(0,len(cfr_re)):
            buffer_ue[freq_idx, ue_cm_idx, ru_cm_idx] = complex(cfr_re[freq_idx], cfr_im[freq_idx])

        buffer_ru[ue_id] = buffer_ue
        data[sample_idx][ru_id] = buffer_ru

    del sample
    gc.collect()
    return fft_size, scs, ue_fc, ru_fc, data


if __name__ == "__main__":
    base = argparse.ArgumentParser()

    base.add_argument(
        "--hostname",
        type=str,
        dest="hostname",
        help="Specifies the clickhouse host to use",
        required=True,
    )
    base.add_argument(
        "--database",
        type=str,
        dest="database",
        help="Specifies the database to use",
        required=True,
    )

    base.add_argument(
        "--sample",
        type=int,
        dest="sample",
        help="Specifies the sample to extract",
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

    args = base.parse_args()

    fft_size, scs, ue_fc,ru_fc, data= import_data(args.hostname,args.database, args.sample, args.ru, args.ue)

    if len(data.keys()) > 0:
        with open(f"sample-cfr-{str(args.sample).zfill(6)}.dat", "wb") as ofile:
            pickle.dump((fft_size, scs, ue_fc,ru_fc, data), ofile, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        print(f"No data found for <time_idx={args.sample}, ru_id={args.ru}, ue_id={args.ue}> in the {args.database}.cfrs!")
