# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

'''This module is only for unit tests. It creates a clickhouse DB for unit tests for example scripts'''

import numpy as np
from clickhouse_driver import Client
from clickhouse_driver.errors import ServerException
from utils import get_database_schema
from dataclasses import dataclass

@dataclass
class RU:
    ID: int
    ss: float
    fft_size:int
    panel: np.array

@dataclass
class UE:
    ID: int
    panel: np.array

@dataclass
class Panel:
    panel_id: int
    panel_name: str
    antenna_names: np.array
    antenna_pattern_indices: np.array
    frequencies: np.array
    reference_freq: float
    dual_polarized:int
    num_loc_antenna_horz: int
    num_loc_antenna_vert: int 
    antenna_roll_angle_first_polz: float
    antenna_roll_angle_second_polz: float

@dataclass
class CIR:
    time_idx: int
    ru_id: int
    ue_id: int
    ru_ant_el: tuple
    ue_ant_el: tuple
    tap_re: np.array
    tap_im: np.array
    cir_delay:np.array

@dataclass
class CFR:
    time_idx: int
    ru_id: int
    ue_id: int
    ru_ant_el: tuple
    ue_ant_el: tuple
    tap_re: np.array
    tap_im: np.array

class MetaInfo:
    def __init__(self, hostname:str, db_name:str):
        rng = np.random.default_rng(0)
        
        self.hostname:str = hostname
        self.db_name: str = db_name
        self.sample_idx = 0
        self.MAX_FFT = 100
        self.MAX_PATHS = 1024
        self.cf = 3.6e9
        self.rus = [RU(ID=1, ss=30000, fft_size=rng.integers(10, self.MAX_FFT), panel=[0]), # SISO single polarized panel
                    RU(ID=2, ss=30000, fft_size=rng.integers(10, self.MAX_FFT), panel=[1])] # MIMO dual polarized panel
        self.ues = [UE(ID=1, panel=[0]),
                    UE(ID=2, panel=[1])]
        self.client = None
        self.db_ind = None
        self.panels = []
        self.cfrs= [] # two sets of cfrs. One for RU:1-UE:1 as SISO, one for RU:2-UE:2 as MIMO case
        self.cirs = []

    def init_clickhouse_client(self):
        self.client = Client(host=self.hostname, database=self.db_name)
        db_scheme = get_database_schema(client=self.client)

        '''clear tables'''
        print("clear all tables")
        tables = self.client.execute("SHOW TABLES") # Get all table names in the database
        for (table_name,) in tables:
            clear_table(self, table_name=table_name)

        self.db_ind = db_scheme['col_index']
        self.col_type = db_scheme['col_type']
        self.init_panels()
        self.init_cfrs()
        self.init_cirs()
    
    def init_panels(self):
        '''SISO single polarized panel'''
        panel = Panel(panel_id=0, 
                      panel_name="panel_siso", 
                      antenna_names=["isotropic"], 
                      antenna_pattern_indices=[0], 
                      frequencies=[self.cf], 
                      reference_freq=self.cf, 
                      dual_polarized=0, 
                      num_loc_antenna_horz=1, 
                      num_loc_antenna_vert=1,
                      antenna_roll_angle_first_polz=0, 
                      antenna_roll_angle_second_polz=0)
        self.panels.append(panel)
        '''MIMO dual polarized panel'''
        n_horz = 2
        n_vert = 2
        n_pol = 2
        n_ele = n_horz * n_vert * n_pol
        panel = Panel(panel_id=1, 
                      panel_name="panel_mimo", 
                      antenna_names=["infinitesimal_dipole" for i in range(n_ele)], 
                      antenna_pattern_indices=[0 for i in range(n_ele)], 
                      frequencies=[self.cf for i in range(n_ele)], 
                      reference_freq=self.cf, 
                      dual_polarized=1, 
                      num_loc_antenna_horz=n_horz, 
                      num_loc_antenna_vert=n_vert,
                      antenna_roll_angle_first_polz=0,
                      antenna_roll_angle_second_polz=np.pi/2)
        self.panels.append(panel)

    def init_cfrs(self):
        '''SISO case for RU:1 - UE: 1'''
        rng = np.random.default_rng(0)
        ru_id = 1
        ue_id = 1
        n_FFT = self.rus[ru_id-1].fft_size
        cfr = CFR(time_idx=self.sample_idx, 
                  ru_id=ru_id, 
                  ue_id=ue_id, 
                  ru_ant_el=(0, 0, 0), 
                  ue_ant_el=(0, 0, 0), 
                  tap_re=np.array([i for i in range(n_FFT)], dtype=float), 
                  tap_im=np.array([i + 0.1 for i in range(n_FFT)], dtype=float))
        self.cfrs.append(cfr)
        '''MIMO case for RU:2 - UE: 2'''
        ru_id = 2
        ue_id = 2
        panel:Panel = self.panels[1]
        n_horz = panel.num_loc_antenna_horz
        n_vert = panel.num_loc_antenna_vert
        n_pol = panel.dual_polarized + 1
        idx = 0
        for ru_v in range(n_vert):
            for ru_h in range(n_horz):
                for ru_pol_idx in range(n_pol):
                    for ue_v in range(n_vert):
                        for ue_h in range(n_horz):
                            for ue_pol_idx in range(n_pol):
                                n_FFT = self.rus[ru_id-1].fft_size
                                n_freq = rng.integers(10, n_FFT) # random number of taps for each antenna pair
                                cfr_cplx = np.array([1+0.2*k + 1j*0.3*k for k in range(n_freq)])
                                cfr = CFR(time_idx=self.sample_idx, 
                                          ru_id=ru_id, 
                                          ue_id=ue_id, 
                                          ru_ant_el=(ru_h, ru_v, ru_pol_idx), 
                                          ue_ant_el=(ue_h, ue_v, ue_pol_idx),
                                          tap_re=np.real(cfr_cplx), 
                                          tap_im=np.imag(cfr_cplx))
                                idx += 1
                                self.cfrs.append(cfr)
        return 0


    def init_cirs(self):
        '''SISO case for RU:1 - UE: 1'''
        rng = np.random.default_rng(0)
        ru_id = 1
        ue_id = 1
        n_paths = 5
        cir_cplx = np.array([1+0.1*k + 1j*0.2 for k in range(n_paths)])
        cir = CIR(time_idx=self.sample_idx, 
                  ru_id=ru_id, 
                  ue_id=ue_id, 
                  ru_ant_el=(0, 0, 0), 
                  ue_ant_el=(0, 0, 0), 
                  tap_re=np.real(cir_cplx), 
                  tap_im=np.imag(cir_cplx),
                  cir_delay=np.array([0.3 * k for k in range(n_paths)]))
        self.cirs.append(cir)
        '''MIMO case for RU:2 - UE: 2'''
        ru_id = 2
        ue_id = 2
        panel:Panel = self.panels[1]
        n_horz = panel.num_loc_antenna_horz
        n_vert = panel.num_loc_antenna_vert
        n_pol = panel.dual_polarized + 1
        idx = 0
        for ru_v in range(n_vert):
            for ru_h in range(n_horz):
                for ru_pol_idx in range(n_pol):
                    for ue_v in range(n_vert):
                        for ue_h in range(n_horz):
                            for ue_pol_idx in range(n_pol):
                                n_paths = rng.integers(5, self.MAX_PATHS) # random number of taps for each antenna pair
                                cir_cplx = np.array([1+0.2*k + 1j*0.3*k for k in range(n_paths)])
                                cir = CIR(time_idx=self.sample_idx, 
                                          ru_id=ru_id, ue_id=ue_id, 
                                          ru_ant_el=(ru_h, ru_v, ru_pol_idx), 
                                          ue_ant_el=(ue_h, ue_v, ue_pol_idx),
                                          tap_re=np.real(cir_cplx),  
                                          tap_im=np.imag(cir_cplx),
                                          cir_delay=np.array([0.3 * k for k in range(n_paths)]))
                                idx += 1
                                self.cirs.append(cir)
        return 0

def setup_db_data(meta: MetaInfo):
    '''Insert panels'''
    ret = insert_data2DB(meta=meta, table_name="panels")
    '''Insert RUs'''
    ret = insert_data2DB(meta=meta, table_name="rus")
    '''Insert UEs'''
    ret = insert_data2DB(meta=meta, table_name="ues")
    '''Insert CIRs'''
    ret = insert_data2DB(meta=meta, table_name="cirs")
    '''Insert CFRs'''
    ret = insert_data2DB(meta=meta, table_name="cfrs")

    return ret

def insert_data2DB(meta: MetaInfo, table_name:str):
    if table_name == "panels":
        tab = meta.panels
    elif table_name == "rus":
        tab = meta.rus
    elif table_name == "ues":
        tab = meta.ues
    elif table_name == "cirs":
        tab = meta.cirs
    elif table_name == "cfrs":
        tab = meta.cfrs
    else:
        print(f"ERROR: wrong table_name: {table_name}")
        raise

    rows = []
    for k, __ in enumerate(tab):
        row2insert = prepare_data2insert(meta=meta, table_name=table_name, idx2insert=k)
        rows.append(row2insert)
    insert_query(meta=meta, table_name=table_name, data2insert=rows)

    return 0

def prepare_data2insert(meta: MetaInfo, table_name:str, idx2insert:int):
    col_indices = meta.db_ind[table_name]
    n_col = len(col_indices)
    row2insert = [None for _ in range(n_col)]
    if table_name == 'panels':
        prepare_panels(col_type=meta.col_type, col_indices=col_indices, row2insert=row2insert, meta=meta, idx2insert=idx2insert)
    elif table_name == 'rus':
        prepare_RUs(col_type=meta.col_type, col_indices=col_indices, row2insert=row2insert, meta=meta, idx2insert=idx2insert)
    elif table_name == 'ues':
        prepare_UEs(col_type=meta.col_type, col_indices=col_indices, row2insert=row2insert, meta=meta, idx2insert=idx2insert)
    elif table_name == 'cirs':
        prepare_CIRs(col_type=meta.col_type, col_indices=col_indices, row2insert=row2insert, meta=meta, idx2insert=idx2insert)
    elif table_name == 'cfrs':
        prepare_CFRs(col_type=meta.col_type, col_indices=col_indices, row2insert=row2insert, meta=meta, idx2insert=idx2insert)

    return tuple(row2insert)

def prepare_CFRs(col_type: dict, col_indices:dict, row2insert:list, meta: MetaInfo, idx2insert):
    cfr:CFR = meta.cfrs[idx2insert]
    for col_name, col_id in col_indices.items():
        if col_name == "time_idx":
            row2insert[col_id] = cfr.time_idx
        elif col_name == "ru_id":
            row2insert[col_id] = cfr.ru_id
        elif col_name == "ue_id":
            row2insert[col_id] = cfr.ue_id
        elif col_name == "ru_ant_el":
            row2insert[col_id] = cfr.ru_ant_el
        elif col_name == "ue_ant_el":
            row2insert[col_id] = cfr.ue_ant_el
        elif col_name == "cfr_re":
            row2insert[col_id] = cfr.tap_re
        elif col_name == "cfr_im":
            row2insert[col_id] = cfr.tap_im
        else:
            row2insert[col_id] = gen_default_val(dict_col_type=col_type['cfrs'], col_name=col_name)

def prepare_CIRs(col_type: dict, col_indices:dict, row2insert:list, meta: MetaInfo, idx2insert):
    cir:CIR = meta.cirs[idx2insert]
    for col_name, col_id in col_indices.items():
        if col_name == "time_idx":
            row2insert[col_id] = cir.time_idx
        elif col_name == "ru_id":
            row2insert[col_id] = cir.ru_id
        elif col_name == "ue_id":
            row2insert[col_id] = cir.ue_id
        elif col_name == "ru_ant_el":
            row2insert[col_id] = cir.ru_ant_el
        elif col_name == "ue_ant_el":
            row2insert[col_id] = cir.ue_ant_el
        elif col_name == "cir_re":
            row2insert[col_id] = cir.tap_re
        elif col_name == "cir_im":
            row2insert[col_id] = cir.tap_im
        elif col_name == "cir_delay":
            row2insert[col_id] = cir.cir_delay
        else:
            row2insert[col_id] = gen_default_val(dict_col_type=col_type['cirs'], col_name=col_name)

def prepare_UEs(col_type: dict, col_indices:dict, row2insert:list, meta: MetaInfo, idx2insert):
    ue:UE = meta.ues[idx2insert]
    for col_name, col_id in col_indices.items():
        if col_name == "ID":
            row2insert[col_id] = ue.ID
        elif col_name == "panel":
            row2insert[col_id] = ue.panel
        else:
            row2insert[col_id] = gen_default_val(dict_col_type=col_type['ues'], col_name=col_name)

def prepare_RUs(col_type: dict, col_indices:dict, row2insert:list, meta: MetaInfo, idx2insert):
    ru:RU = meta.rus[idx2insert]
    for col_name, col_id in col_indices.items():
        if col_name == "ID":
            row2insert[col_id] = ru.ID
        elif col_name == "subcarrier_spacing":
            row2insert[col_id] = ru.ss
        elif col_name == "fft_size":
            row2insert[col_id] = ru.fft_size
        elif col_name == "panel":
            row2insert[col_id] = ru.panel
        else:
            row2insert[col_id] = gen_default_val(dict_col_type=col_type['rus'], col_name=col_name)

def prepare_panels(col_type: dict, col_indices:dict, row2insert:list, meta: MetaInfo, idx2insert):
    panel:Panel = meta.panels[idx2insert]
    for col_name, col_id in col_indices.items():
        if col_name == "panel_id":
            row2insert[col_id] = panel.panel_id
        elif col_name == "panel_name":
            row2insert[col_id] = panel.panel_name
        elif col_name == "antenna_names":
            row2insert[col_id] = panel.antenna_names
        elif col_name == "antenna_pattern_indices":
            row2insert[col_id] = panel.antenna_pattern_indices
        elif col_name == "frequencies":
            row2insert[col_id] = panel.frequencies
        elif col_name == "reference_freq":
            row2insert[col_id] = panel.reference_freq
        elif col_name == "dual_polarized":
            row2insert[col_id] = panel.dual_polarized
        elif col_name == "num_loc_antenna_horz":
            row2insert[col_id] = panel.num_loc_antenna_horz
        elif col_name == "num_loc_antenna_vert":
            row2insert[col_id] = panel.num_loc_antenna_vert
        else:
            row2insert[col_id] = gen_default_val(dict_col_type=col_type['panels'], col_name=col_name)

def insert_query(meta: MetaInfo, table_name: str, data2insert):
    columns = ", ".join( meta.db_ind[table_name].keys() )
    insert_query = f"INSERT INTO {table_name} ({columns}) VALUES"
    try:
        meta.client.execute(insert_query, data2insert)
    except ServerException as e:
        print(f"Failed to insert table {table_name}: {e}")
        raise

    return 0

def clear_table(meta: MetaInfo, table_name:str):
    try:
        meta.client.execute(f"truncate table IF EXISTS {table_name}")
    except ServerException as e:
        print(f"Failed to clear table: {e}")

def gen_default_val(dict_col_type: dict, col_name: str):
    '''redesign may be needed. We may write a parser in the future'''
    col_type = dict_col_type[col_name]
    if col_type in ['Float32', 'Float64', 'UInt32', 'UInt8', 'Bool']:
        return 0
    elif col_type == 'String':
        return ""
    elif col_type in ['Array(UInt32)', 'Array(String)', 'Array(Float32)', 'Array(Float64)']:
        return []
    elif col_type in ['Array(Array(Float32))', 'Array(Array(UInt32))', 'Array(Array(Float64))', 'Array(Array(UInt8))']:
        return [[]]
    elif col_type in ['Array(Array(Tuple(Float32, Float32, Float32)))']:
        return [[ (0.0, 0.0, 0.0) ]]
    elif col_type in ['Tuple(UInt32, UInt32, UInt32)', 'Tuple(Float32, Float32, Float32)']:
        return (0.0, 0.0, 0.0)
    else:
        print(f"unrecognizable type for col_name={col_name}, type={col_type}")
        raise