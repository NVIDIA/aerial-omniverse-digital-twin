# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The netconvert options the SUMO network is built with, and their caching."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mobility_model.engines.sumo import sumo_net

BBOX = (139.70, 35.61, 139.77, 35.68)
FAKE_NET = (
    '<net><location netOffset="0,0" convBoundary="0,0,1,1" '
    'origBoundary="139.70,35.61,139.77,35.68" projParameter="!"/></net>'
)


def _fake_cached_net(tmp_path: Path) -> tuple[Path, Path]:
    """A cached network and its OSM extract for BBOX, as a previous build leaves them."""
    net = tmp_path / "osm.net.xml"
    osm = tmp_path / "osm_bbox.osm.xml"
    net.write_text(FAKE_NET)
    osm.write_text("<osm/>")
    return net, osm


def test_osm_build_guesses_sidewalks_from_permissions_and_crossings_on_fast_roads(
    monkeypatch, tmp_path
) -> None:
    """osmBuild gets pedestrian infrastructure for every road that admits
    pedestrians, not only for roads at or below 50 km/h."""
    calls: list[list[str]] = []
    monkeypatch.setattr(sumo_net.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    sumo_net._call_sumo_osm_build_tool(  # pylint: disable=protected-access
        Path("/sumo/tools/osmBuild.py"), tmp_path, tmp_path / "osm_bbox.osm.xml"
    )
    (cmd,) = calls
    assert "--pedestrians" in cmd
    (option,) = [arg for arg in cmd if arg.startswith("--netconvert-options=")]
    opts = option.split("=", 1)[1].split(",")
    assert "--sidewalks.guess.from-permissions" in opts
    threshold = float(opts[opts.index("--crossings.guess.speed-threshold") + 1])
    assert threshold >= 27.78, "typemap default of primary and secondary roads"
    # an explicit option list replaces osmBuild's own defaults, so they are repeated
    for default in ("--geometry.remove", "--junctions.join", "--tls.guess-signals"):
        assert default in opts


def test_build_records_its_options_next_to_the_net(monkeypatch, tmp_path) -> None:
    """A successful build writes the option list it used beside the network file."""
    net = tmp_path / "osm.net.xml"
    monkeypatch.setattr(
        sumo_net,
        "_call_sumo_osm_build_tool",
        lambda tool, out_dir, osm_path: net.write_text(FAKE_NET),
    )
    sumo_net._build_osm(  # pylint: disable=protected-access
        Path("/sumo/tools/osmBuild.py"), net, tmp_path, tmp_path / "osm_bbox.osm.xml"
    )
    # pylint: disable=protected-access
    recorded = json.loads(sumo_net._net_build_options_path(net).read_text())
    assert recorded == sumo_net._NETCONVERT_OPTIONS


def test_cached_net_is_rebuilt_unless_built_with_the_current_options(tmp_path) -> None:
    """A network left by a build with other (or unrecorded) options is not reused,
    but the OSM extract it was built from is: it does not depend on the options."""
    # pylint: disable=protected-access
    net, osm = _fake_cached_net(tmp_path)
    assert sumo_net._needs_regeneration(BBOX, net, osm), "no record of the build options"
    assert not net.exists()
    assert osm.exists()

    net, osm = _fake_cached_net(tmp_path)
    options_path = sumo_net._net_build_options_path(net)
    options_path.write_text(json.dumps(sumo_net._NETCONVERT_OPTIONS))
    assert not sumo_net._needs_regeneration(BBOX, net, osm)
    assert net.exists()

    options_path.write_text(json.dumps(["--geometry.remove"]))
    assert sumo_net._needs_regeneration(BBOX, net, osm)
    assert not net.exists() and not options_path.exists()
    assert osm.exists()


OTHER_BBOX = (BBOX[0] + 0.01, BBOX[1], BBOX[2], BBOX[3])


def test_extract_without_provenance_is_dropped(tmp_path) -> None:
    """An extract is only trusted through its extent record or the network built
    from it; one with neither, or recorded for another bounding box, is refetched."""
    # pylint: disable=protected-access
    net, osm = _fake_cached_net(tmp_path)
    sumo_net._net_build_options_path(net).write_text(json.dumps(sumo_net._NETCONVERT_OPTIONS))
    assert sumo_net._needs_regeneration(OTHER_BBOX, net, osm)
    assert not net.exists() and not osm.exists()

    _, osm = _fake_cached_net(tmp_path)
    net.unlink()
    assert sumo_net._needs_regeneration(BBOX, net, osm)
    assert not osm.exists()

    _, osm = _fake_cached_net(tmp_path)
    net.unlink()
    sumo_net._record_osm_extent(osm, OTHER_BBOX)
    assert sumo_net._needs_regeneration(BBOX, net, osm)
    assert not osm.exists() and not sumo_net._osm_extent_sidecar(osm).exists()

    # a record for another bounding box is not overruled by a matching network
    net, osm = _fake_cached_net(tmp_path)
    sumo_net._record_osm_extent(osm, OTHER_BBOX)
    assert sumo_net._needs_regeneration(BBOX, net, osm)
    assert not net.exists() and not osm.exists()


def test_extract_record_must_match_exactly_and_must_be_a_record(tmp_path) -> None:
    """The record is the exact request: a request shifted within the tolerance the
    network boundary check allows does not reuse it, and neither does an extract
    that only carries a ``<bounds>`` header."""
    # pylint: disable=protected-access
    net, osm = _fake_cached_net(tmp_path)
    net.unlink()
    shifted = (BBOX[0] + 1e-4, BBOX[1], BBOX[2], BBOX[3])
    sumo_net._record_osm_extent(osm, shifted)
    assert sumo_net._same_bbox(shifted, BBOX), "within the network boundary tolerance"
    assert sumo_net._needs_regeneration(BBOX, net, osm)
    assert not osm.exists()

    _, osm = _fake_cached_net(tmp_path)
    net.unlink()
    osm.write_text(
        '<osm><bounds minlon="139.70" minlat="35.61" maxlon="139.77" maxlat="35.68"/></osm>'
    )
    assert sumo_net._osm_file_extent(osm) == BBOX
    assert sumo_net._needs_regeneration(BBOX, net, osm)
    assert not osm.exists()


def test_valid_net_is_kept_without_its_extract(tmp_path) -> None:
    """SUMO runs on the network alone, so a missing extract is no reason to rebuild."""
    # pylint: disable=protected-access
    net, osm = _fake_cached_net(tmp_path)
    sumo_net._net_build_options_path(net).write_text(json.dumps(sumo_net._NETCONVERT_OPTIONS))
    osm.unlink()
    assert not sumo_net._needs_regeneration(BBOX, net, osm)
    assert net.exists()


def test_extract_survives_an_interrupted_options_only_rebuild(tmp_path) -> None:
    """Trusting an extract through its network records its extent, so when the
    rebuild stops after the network is removed, the next run still reuses it."""
    # pylint: disable=protected-access
    net, osm = _fake_cached_net(tmp_path)
    assert sumo_net._needs_regeneration(BBOX, net, osm)
    assert not net.exists() and osm.exists()
    assert sumo_net._recorded_osm_extent(osm) == BBOX

    # the rebuild did not get to write a network
    assert sumo_net._needs_regeneration(BBOX, net, osm)
    assert osm.exists()
    assert sumo_net._needs_regeneration(OTHER_BBOX, net, osm)
    assert not osm.exists()


def test_obtaining_osm_records_the_extent_of_the_extract(monkeypatch, tmp_path) -> None:
    """A fresh extract is recorded as clipped to its bounding box."""
    # pylint: disable=protected-access
    osm = tmp_path / "osm_bbox.osm.xml"
    monkeypatch.setenv(sumo_net.OSM_SOURCE_FILE_ENV, str(tmp_path / "source.osm"))
    monkeypatch.setattr(
        sumo_net, "_copy_osm_from_file", lambda source, raw: raw.write_text("<osm/>")
    )
    monkeypatch.setattr(
        sumo_net, "_clip_osm_by_bbox", lambda source, out, bbox: out.write_text("<osm/>")
    )
    sumo_net._get_osm(bbox=BBOX, osm_bbox_path=osm)
    assert sumo_net._recorded_osm_extent(osm) == BBOX


def test_generate_net_rebuilds_a_stale_net_without_fetching_osm_again(
    monkeypatch, tmp_path
) -> None:
    """When only the build options changed, the network is rebuilt from the cached
    extract and no OSM source is contacted."""
    net, osm = _fake_cached_net(tmp_path)
    monkeypatch.setattr(
        sumo_net, "_get_osm", lambda **kwargs: pytest.fail("OSM was obtained again")
    )
    built: list[Path] = []
    monkeypatch.setattr(
        sumo_net, "_build_osm", lambda **kwargs: built.append(kwargs["osm_bbox_path"])
    )
    job_paths = SimpleNamespace(
        sumo_net_file_path=net, osm_bbox_path=osm, mobility_job_dir_path=tmp_path
    )
    sumo_net.generate_net(BBOX, job_paths, SimpleNamespace(osm_build=Path("osmBuild.py")))
    assert built == [osm]
    assert osm.exists()
