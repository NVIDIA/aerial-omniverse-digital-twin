# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GeoJSON vegetation: the declared ``crs`` name is honoured or refused,
never silently replaced by EPSG:4326."""

from __future__ import annotations

import json

import numpy as np
import pyproj
import pytest

from aodt_py.importers.geojson_vegetation import GeoJsonVegetationImporter


def _write(tmp_path, crs_name, coords):
    data = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {},
             "geometry": {"type": "Point", "coordinates": list(c)}}
            for c in coords
        ],
    }
    if crs_name is not None:
        data["crs"] = {"type": "name", "properties": {"name": crs_name}}
    path = tmp_path / "veg.geojson"
    path.write_text(json.dumps(data))
    return str(path)


def test_unparseable_crs_name_is_an_error(tmp_path) -> None:
    f = _write(tmp_path, "my-local-grid", [(500000.0, 4000000.0)])
    with pytest.raises(ValueError, match="my-local-grid"):
        GeoJsonVegetationImporter().run(file=f)


def test_projected_crs_name_is_reprojected(tmp_path) -> None:
    lon, lat = 139.70, 35.65
    x, y = pyproj.Transformer.from_crs(
        "EPSG:4326", "EPSG:32654", always_xy=True,
    ).transform(lon, lat)
    f = _write(tmp_path, "urn:ogc:def:crs:EPSG::32654", [(x, y)])
    layer = GeoJsonVegetationImporter().run(file=f)
    np.testing.assert_allclose(layer.positions_geo[0], [lon, lat], atol=1e-9)


@pytest.mark.parametrize(
    "name",
    [
        None,
        "urn:ogc:def:crs:OGC:1.3:CRS84",
        "urn:ogc:def:crs:OGC::CRS84",
        "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
        "EPSG:4326",
    ],
)
def test_lonlat_names_need_no_reprojection(tmp_path, name) -> None:
    f = _write(tmp_path, name, [(139.70, 35.65)])
    layer = GeoJsonVegetationImporter().run(file=f)
    np.testing.assert_allclose(layer.positions_geo[0], [139.70, 35.65])
