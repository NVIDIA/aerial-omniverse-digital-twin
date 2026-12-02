# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GML CRS auto-detection: srsName header fallback in detect_gml_crs and the
hard error when no CRS can be determined (no C++ modules needed)."""

import os
import sys
import pathlib

import pytest

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import aodt_py.importers.gml_cache as gml_cache
import aodt_py.jobs.gml as gml_job

TOKYO_GML = SCRIPT_DIR / "gml_src" / "53393589_bldg_6697_2_op.gml"
HELSINKI_GML = SCRIPT_DIR / "gml_src" / "hel.gml"


def test_detect_gml_crs_header_fallback_empty_srs(monkeypatch):
    """Structures parsed with empty srs -> srsName scanned from the file head."""
    monkeypatch.setattr(
        gml_cache, "load_citygml", lambda p: {"b1": {"srs": ""}}
    )
    assert gml_cache.detect_gml_crs([str(TOKYO_GML)]) == "EPSG:6697"
    assert gml_cache.detect_gml_crs([str(HELSINKI_GML)]) == "EPSG:3879"


def test_detect_gml_crs_header_fallback_load_error(monkeypatch):
    """Even when the parser cannot load the file, the header scan still works."""
    def _raise(p):
        raise ImportError("no pycitygml")

    monkeypatch.setattr(gml_cache, "load_citygml", _raise)
    assert gml_cache.detect_gml_crs([str(TOKYO_GML)]) == "EPSG:6697"
    assert gml_cache.detect_gml_crs([str(HELSINKI_GML)]) == "EPSG:3879"


def test_detect_gml_crs_structure_path_wins(monkeypatch):
    """A parseable structure-level srs is preferred over the header scan."""
    monkeypatch.setattr(
        gml_cache, "load_citygml", lambda p: {"b1": {"srs": "EPSG:32654"}}
    )
    assert gml_cache.detect_gml_crs([str(TOKYO_GML)]) == "EPSG:32654"


def test_gml_run_raises_when_crs_unknown(monkeypatch):
    """No srsName and no epsg_in -> ValueError telling the user to pass epsg_in."""
    monkeypatch.setattr(gml_job, "detect_gml_crs", lambda files: None)

    class _NoScene:
        def __init__(self, *args, **kwargs):
            raise AssertionError("SceneBuilder must not be constructed")

    monkeypatch.setattr(gml_job, "SceneBuilder", _NoScene)

    cfg = {
        "job": "gml",
        "output": "/tmp/x.usd",
        "input_files": ["a.gml"],
    }
    with pytest.raises(ValueError, match="pass epsg_in"):
        gml_job.run(cfg)


TOKYO_GML_2 = SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml"


def test_detect_gml_crs_mixed_inputs_raise(monkeypatch):
    """Tokyo (EPSG:6697) + Helsinki (EPSG:3879) must not be silently mixed."""
    monkeypatch.setattr(
        gml_cache, "load_citygml", lambda p: {"b1": {"srs": ""}}
    )
    with pytest.raises(ValueError, match="different CRSs") as exc:
        gml_cache.detect_gml_crs([str(TOKYO_GML), str(HELSINKI_GML)])
    assert "EPSG:6697" in str(exc.value)
    assert "EPSG:3879" in str(exc.value)


def test_detect_gml_crs_same_crs_pair_ok(monkeypatch):
    monkeypatch.setattr(
        gml_cache, "load_citygml", lambda p: {"b1": {"srs": ""}}
    )
    assert (
        gml_cache.detect_gml_crs([str(TOKYO_GML), str(TOKYO_GML_2)])
        == "EPSG:6697"
    )


def test_resolve_gml_crs_header_fallback(tmp_path):
    """resolve_gml_crs reads the file header when structures carry no srs."""
    gml = tmp_path / "h.gml"
    gml.write_text(
        '<CityModel><boundedBy><Envelope srsName="EPSG:3879"/></boundedBy>'
        "</CityModel>"
    )
    data = {"b1": {"srs": ""}}
    assert gml_cache.resolve_gml_crs(data, None, file_path=gml) == "EPSG:3879"
    # Without file_path the header cannot be read.
    assert gml_cache.resolve_gml_crs(data, None) is None


@pytest.mark.parametrize("bounds, crs_in, expected", [
    # JGD2011 at the reference map: the JGD2011 UTM zone 54 CRS.
    ((139.737, 35.650, 139.750, 35.667), "EPSG:6697", "EPSG:6691"),
    # The same place in WGS 84: the WGS 84 UTM zone 54 CRS.
    ((139.737, 35.650, 139.750, 35.667), "EPSG:4326", "EPSG:32654"),
    # JGD2011 has no UTM CRS outside Japan: the WGS 84 zone is used.
    ((-74.0, 40.0, -73.9, 40.1), "EPSG:6697", "EPSG:32618"),
])
def test_derive_utm_epsg_keeps_the_input_datum(monkeypatch, bounds, crs_in, expected):
    """The output CRS is the UTM zone of the input extent in the input's datum."""
    monkeypatch.setattr(gml_job, "find_citygml_bounds_geographic", lambda files, crs: bounds)
    assert gml_job._derive_utm_epsg(["a.gml"], crs_in) == expected


def test_derive_utm_epsg_without_a_readable_input_is_none(tmp_path):
    """No coordinates, no zone: the job then asks for epsg_out (see below)."""
    assert gml_job._derive_utm_epsg([str(tmp_path / "missing.gml")], "EPSG:6697") is None


def test_gml_run_geographic_input_requires_epsg_out(monkeypatch):
    """Geographic input CRS + no derivable UTM -> hard error for epsg_out."""
    monkeypatch.setattr(gml_job, "detect_gml_crs", lambda files: "EPSG:6697")
    monkeypatch.setattr(gml_job, "_derive_utm_epsg", lambda f, c: None)

    class _NoScene:
        def __init__(self, *args, **kwargs):
            raise AssertionError("SceneBuilder must not be constructed")

    monkeypatch.setattr(gml_job, "SceneBuilder", _NoScene)

    cfg = {
        "job": "gml",
        "output": "/tmp/x.usd",
        "input_files": ["a.gml"],
        "epsg_in": "EPSG:6697",
    }
    with pytest.raises(ValueError, match="epsg_out"):
        gml_job.run(cfg)


@pytest.mark.parametrize("quote", ['"', "'"])
def test_header_srsname_either_quote_style(tmp_path, monkeypatch, quote):
    """The header fallback reads srsName in double or single quotes."""
    gml = tmp_path / "q.gml"
    gml.write_text(
        f"<CityModel><boundedBy><Envelope srsName={quote}EPSG:32632{quote}/>"
        "</boundedBy></CityModel>"
    )
    data = {"b1": {"srs": ""}}
    assert gml_cache.resolve_gml_crs(data, None, file_path=gml) == "EPSG:32632"
    monkeypatch.setattr(gml_cache, "load_citygml", lambda p: data)
    assert gml_cache.detect_gml_crs([str(gml)]) == "EPSG:32632"


def test_detect_gml_crs_file_with_and_file_without_crs_raise(
    tmp_path, monkeypatch,
):
    """One file with a CRS and one without -> ValueError naming the
    file without, never a silent adoption of the detected CRS."""
    with_crs = tmp_path / "with.gml"
    with_crs.write_text(
        '<CityModel><boundedBy><Envelope srsName="EPSG:32632"/>'
        "</boundedBy></CityModel>"
    )
    without = tmp_path / "without.gml"
    without.write_text("<CityModel><boundedBy><Envelope/></boundedBy></CityModel>")
    monkeypatch.setattr(gml_cache, "load_citygml", lambda p: {"b1": {"srs": ""}})
    with pytest.raises(ValueError, match="with and without a CRS") as exc:
        gml_cache.detect_gml_crs([str(with_crs), str(without)])
    assert str(without) in str(exc.value)
    assert "EPSG:32632" in str(exc.value)
    # every file without a CRS -> None (the job then asks for epsg_in)
    assert gml_cache.detect_gml_crs([str(without)]) is None


@pytest.mark.parametrize("detect_error", ["different CRSs", "with and without"])
def test_gml_run_epsg_in_overrides_mixed_headers(monkeypatch, caplog,
                                                 detect_error):
    """epsg_in set: a detection error on mixed headers is only a warning
    and the override is used (the job proceeds to SceneBuilder)."""
    def _detect(files):
        raise ValueError(f"CityGML inputs {detect_error}")

    monkeypatch.setattr(gml_job, "detect_gml_crs", _detect)
    seen = {}

    class _Stop(Exception):
        pass

    def _derive(files, crs):
        seen["crs_in"] = crs
        raise _Stop()

    monkeypatch.setattr(gml_job, "_derive_utm_epsg", _derive)
    cfg = {
        "job": "gml",
        "output": "/tmp/x.usd",
        "input_files": ["a.gml", "b.gml"],
        "epsg_in": "EPSG:32632",
    }
    with caplog.at_level("WARNING", "aodt-job"):
        with pytest.raises(_Stop):
            gml_job.run(cfg)
    assert seen["crs_in"] == "EPSG:32632"
    assert any("overrides" in r.getMessage() and detect_error in r.getMessage()
               for r in caplog.records)


def test_gml_run_without_epsg_in_keeps_the_detection_error(monkeypatch):
    def _detect(files):
        raise ValueError("CityGML inputs declare different CRSs")

    monkeypatch.setattr(gml_job, "detect_gml_crs", _detect)
    cfg = {"job": "gml", "output": "/tmp/x.usd",
           "input_files": ["a.gml", "b.gml"]}
    with pytest.raises(ValueError, match="different CRSs"):
        gml_job.run(cfg)


_MINI_GML = """<?xml version="1.0" encoding="UTF-8"?>
<core:CityModel xmlns:core="http://www.opengis.net/citygml/2.0"
 xmlns:gml="http://www.opengis.net/gml"
 xmlns:bldg="http://www.opengis.net/citygml/building/2.0"
 xmlns:dem="http://www.opengis.net/citygml/relief/2.0">
<gml:boundedBy><gml:Envelope{srs} srsDimension="3">
<gml:lowerCorner>499950 3999950 0</gml:lowerCorner>
<gml:upperCorner>500050 4000050 10</gml:upperCorner>
</gml:Envelope></gml:boundedBy>
<core:cityObjectMember><bldg:Building gml:id="b_{tag}">
<bldg:lod1MultiSurface><gml:MultiSurface><gml:surfaceMember><gml:Polygon>
<gml:exterior><gml:LinearRing><gml:posList>500000 4000000 5 500010 4000000 5
500010 4000010 5 500000 4000010 5 500000 4000000 5</gml:posList>
</gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember>
</gml:MultiSurface></bldg:lod1MultiSurface></bldg:Building>
</core:cityObjectMember>
<core:cityObjectMember><dem:ReliefFeature gml:id="r_{tag}"><dem:lod>1</dem:lod>
<dem:reliefComponent><dem:TINRelief gml:id="t_{tag}"><dem:lod>1</dem:lod>
<dem:tin><gml:TriangulatedSurface><gml:trianglePatches><gml:Triangle>
<gml:exterior><gml:LinearRing><gml:posList>499950 3999950 0 500050 3999950 0
500000 4000050 0 499950 3999950 0</gml:posList></gml:LinearRing></gml:exterior>
</gml:Triangle></gml:trianglePatches></gml:TriangulatedSurface></dem:tin>
</dem:TINRelief></dem:reliefComponent></dem:ReliefFeature>
</core:cityObjectMember>
</core:CityModel>
"""


def _mini_gml(path, srs, tag):
    """One LoD1 building and one TIN triangle, srsName *srs* (None: none)."""
    attr = f' srsName="{srs}"' if srs else ""
    path.write_text(_MINI_GML.format(srs=attr, tag=tag))
    return str(path)


def test_gml_building_importer_refuses_mixed_crs(tmp_path):
    """Files in different CRSs are not merged under the first file's CRS."""
    pytest.importorskip("pycitygml")
    pytest.importorskip("triangulation_tools")
    from aodt_py.importers.gml_buildings import GmlBuildingImporter

    a = _mini_gml(tmp_path / "a.gml", "EPSG:32654", "a")
    b = _mini_gml(tmp_path / "b.gml", "EPSG:32719", "b")
    c = _mini_gml(tmp_path / "c.gml", None, "c")
    with pytest.raises(ValueError, match="different CRSs") as exc:
        GmlBuildingImporter().run(files=[a, b])
    assert "EPSG:32654" in str(exc.value)
    assert "EPSG:32719" in str(exc.value)
    with pytest.raises(ValueError, match="different CRSs"):
        GmlBuildingImporter().run(files=[c, a])
    # One CRS for every file (an explicit crs wins) still imports.
    col = GmlBuildingImporter().run(files=[a, b, c], crs="EPSG:32654")
    assert len(col) == 3
    assert col.source_crs == "EPSG:32654"


def test_gml_terrain_importer_refuses_mixed_crs(tmp_path):
    """Terrain files in different CRSs are not joined under one CRS."""
    pytest.importorskip("pycitygml")
    pytest.importorskip("triangulation_tools")
    from aodt_py.importers.gml_terrain import GmlTerrainImporter

    a = _mini_gml(tmp_path / "a.gml", "EPSG:32654", "a")
    b = _mini_gml(tmp_path / "b.gml", "EPSG:32719", "b")
    c = _mini_gml(tmp_path / "c.gml", None, "c")
    with pytest.raises(ValueError, match="different CRSs") as exc:
        GmlTerrainImporter().run(files=[a, b])
    assert "EPSG:32654" in str(exc.value)
    assert "EPSG:32719" in str(exc.value)
    with pytest.raises(ValueError, match="different CRSs"):
        GmlTerrainImporter().run(files=[c, a])
    # One CRS for every file (an explicit crs wins) still imports.
    mesh = GmlTerrainImporter().run(files=[a, b, c], crs="EPSG:32654")
    assert mesh.vertices.shape == (9, 3)
    assert mesh.source_crs == "EPSG:32654"
