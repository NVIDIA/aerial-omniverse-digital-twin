# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

'''This file, under pytest, tests four scripts in /examples:
(1) extract_CFR_sample.py
(2) extract_CIR_sample.py
(3) extract_CFR.py
(4) extract_CIR.py
Among them, (3) and (4) depend on chapi.cpp.
Usage: PYTHONPATH=$PYTHONPATH:path/to/chapi_bindings.so python3 -m pytest test_extract_CIR_CFR.py
'''

import os
import numpy as np
import numpy.testing as npt
import time
from clickhouse_driver import Client
from chapi_bindings import read_cfrs_db, read_cirs_db, create_clickhouse_db
import extract_CFR_sample
import extract_CIR_sample
import pytest
from helper_create_database import MetaInfo, setup_db_data, Panel, CIR, CFR

_ch_url = os.environ.get("CLICKHOUSE_URL", "localhost:9000").split(":")
_CH_HOST = _ch_url[0]
if len(_ch_url) > 1:
    try:
        _CH_PORT = int(_ch_url[1])
    except ValueError as e:
        raise ValueError(
            f"Invalid port in CLICKHOUSE_URL={os.environ.get('CLICKHOUSE_URL')!r}: {e}"
        ) from e
else:
    _CH_PORT = 9000

@pytest.fixture(scope="module", autouse=True)
def setup_tests():
    meta = MetaInfo(hostname=_CH_HOST, db_name = "test_examples")

    with Client(host=meta.hostname, port=_CH_PORT) as client:
        client.execute(f"DROP DATABASE IF EXISTS {meta.db_name}")

    port = _CH_PORT
    ret = create_clickhouse_db(meta.hostname, meta.db_name, port)
    assert ret == 0, f"create clickhouse DB failed for hostname={meta.hostname}, database={meta.db_name}, port={port}"

    meta.init_clickhouse_client()

    setup_db_data(meta)

    yield meta

    if meta.client:
        meta.client.disconnect()


def test_extract_cfrs(setup_tests:MetaInfo):
    '''compare the data extracted by read_cfrs_db to the one inserted by setup_db_data'''
    tic = time.perf_counter()
    port = _CH_PORT
    cfrs_chapi = read_cfrs_db(setup_tests.hostname, setup_tests.db_name, port) # C++ version
    toc1 = time.perf_counter()
    print(f'Import: {toc1-tic:04f} seconds for C++ version for CFRs')
    sample_idx = setup_tests.sample_idx

    for cfr in setup_tests.cfrs:
        ru_id = cfr.ru_id
        ue_id = cfr.ue_id
        validate_tap(data2test={'tap':cfrs_chapi[sample_idx][ru_id][ue_id]}, 
                     ru_panel=setup_tests.panels[setup_tests.rus[ru_id-1].panel[0]],
                     ue_panel=setup_tests.panels[setup_tests.ues[ue_id-1].panel[0]],
                     tap_gt=cfr)

def test_extract_cfr_example(setup_tests:MetaInfo):
    '''compare the data extracted by extract_CFR_sample.import_data to the one inserted by setup_db_data'''
    sample_idx = setup_tests.sample_idx

    for cfr in setup_tests.cfrs:
        ru_id = cfr.ru_id
        ue_id = cfr.ue_id
        fft_size, scs, ue_fc,ru_fc, cfrs_py= extract_CFR_sample.import_data(hostname=setup_tests.hostname,
                                                                            database=setup_tests.db_name,
                                                                            s_idx=sample_idx,
                                                                            ru_id=ru_id,
                                                                            ue_id=ue_id) # Python version
        validate_tap(data2test={'tap':cfrs_py[sample_idx][ru_id][ue_id]}, 
                     ru_panel=setup_tests.panels[setup_tests.rus[ru_id-1].panel[0]],
                     ue_panel=setup_tests.panels[setup_tests.ues[ue_id-1].panel[0]],
                     tap_gt=cfr)

def test_extract_cirs(setup_tests:MetaInfo):
    '''compare the data extracted by read_cirs_db to the one inserted by setup_db_data'''
    tic = time.perf_counter()
    port = _CH_PORT
    cirs_chapi, delays_chapi = read_cirs_db(setup_tests.hostname, setup_tests.db_name, port) # C++ version
    toc1 = time.perf_counter()
    print(f'Import: {toc1-tic:04f} seconds for C++ version for CIRs')
    sample_idx = setup_tests.sample_idx

    for cir in setup_tests.cirs:
        ru_id = cir.ru_id
        ue_id = cir.ue_id
        validate_tap(data2test={'tap':cirs_chapi[sample_idx][ru_id][ue_id], 'delay':delays_chapi[sample_idx][ru_id][ue_id]}, 
                     ru_panel=setup_tests.panels[setup_tests.rus[ru_id-1].panel[0]],
                     ue_panel=setup_tests.panels[setup_tests.ues[ue_id-1].panel[0]],
                     tap_gt=cir)

def test_extract_cir_example(setup_tests:MetaInfo):
    '''compare the data extracted by extract_CIR_sample.import_data to the one inserted by setup_db_data'''
    sample_idx = setup_tests.sample_idx

    for cir in setup_tests.cirs:
        ru_id = cir.ru_id
        ue_id = cir.ue_id
        cir_py, delays_py = extract_CIR_sample.import_data(hostname=setup_tests.hostname,
                                                        database=setup_tests.db_name,
                                                        s_idx=sample_idx,
                                                        ru_id=ru_id,
                                                        ue_id=ue_id) # Python version
        validate_tap(data2test={'tap':cir_py[sample_idx][ru_id][ue_id], 'delay':delays_py[sample_idx][ru_id][ue_id]}, 
                     ru_panel=setup_tests.panels[setup_tests.rus[ru_id-1].panel[0]],
                     ue_panel=setup_tests.panels[setup_tests.ues[ue_id-1].panel[0]],
                     tap_gt=cir)

def validate_tap(data2test:dict, tap_gt, ru_panel:Panel, ue_panel:Panel):
    '''tap_gt is either CIR or CFR, dataclass from helper_create_databae'''
    '''data2test is a dict, data2test['tap'] is CIR/CFR from setup_tests, data2test['delay'] is delay if data2test['tap'] is CIR'''
    n_taps = len(tap_gt.tap_re) ## In ground truth, each CIR/CFR has random length
    ru_cm_idx = convert_ant_el_to_idx(panel=ru_panel, ant_el=tap_gt.ru_ant_el)
    ue_cm_idx = convert_ant_el_to_idx(panel=ue_panel, ant_el=tap_gt.ue_ant_el)

    tap2test = data2test['tap']
    npt.assert_allclose(np.real(tap2test[:n_taps, ue_cm_idx, ru_cm_idx]), tap_gt.tap_re, rtol=1e-5) # non-zero elements
    npt.assert_allclose(np.imag(tap2test[:n_taps, ue_cm_idx, ru_cm_idx]), tap_gt.tap_im, rtol=1e-5)
    npt.assert_allclose(tap2test[n_taps:, ue_cm_idx, ru_cm_idx], 0, rtol=1e-5)  # make sure all the rest are zero

    if 'delay' in data2test:
        delay2test=data2test['delay']
        npt.assert_allclose(delay2test[:n_taps, ue_cm_idx, ru_cm_idx], tap_gt.cir_delay, rtol=1e-5) # non-zero elements
        npt.assert_allclose(delay2test[n_taps:, ue_cm_idx, ru_cm_idx], 0, rtol=1e-5)  # make sure all the rest are zero

def convert_ant_el_to_idx(panel:Panel, ant_el:tuple):
    cm_idx = (panel.num_loc_antenna_vert * ant_el[0] + ant_el[1]) * (panel.dual_polarized+1) + ant_el[2]
    return cm_idx