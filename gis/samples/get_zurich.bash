#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

wget https://www.ogd.stadt-zuerich.ch/geoportal_data_static/LoD2_CityGML.zip
unzip ./LoD2_CityGML.zip -d ./Zurich_Lod2_CityGML
mv ./LoD2_CityGML.zip ./Zurich_LoD2_CityGML.zip