# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where the SUMO engine gets its OSM data from, without network or osmium.

The Overpass fetch and the osmium clip are replaced by fakes that record
their calls, so these tests check only the source selection and the
map-level cache in ``sumo_net``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mobility_model.config import MobilityError
from mobility_model.engines.sumo import sumo_net

MAP_EXTENT = (139.70, 35.61, 139.77, 35.68)
SPAWN = (139.737, 35.650, 139.750, 35.667)

OSM_WITH_BOUNDS = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<osm version="0.6" generator="Overpass API">\n'
    '  <bounds minlat="35.61" minlon="139.70" maxlat="35.68" maxlon="139.77"/>\n'
    '  <node id="1" lat="35.65" lon="139.74"/>\n'
    "</osm>\n"
)
OSM_WITHOUT_BOUNDS = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<osm version="0.6" generator="Overpass API">\n'
    '  <node id="1" lat="35.65" lon="139.74"/>\n'
    "</osm>\n"
)


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    """Replace the network fetch and the osmium clip with recording fakes."""
    calls = {"fetch": [], "clip": []}

    def fake_fetch(bbox, path, *args, **kwargs):
        calls["fetch"].append(tuple(bbox))
        Path(path).write_text(OSM_WITHOUT_BOUNDS, encoding="utf-8")

    def fake_clip(input_path, output_path, bbox):
        calls["clip"].append((Path(input_path), tuple(bbox)))
        Path(output_path).write_text(Path(input_path).read_text(encoding="utf-8"))

    monkeypatch.setattr(sumo_net, "_fetch_osm_from_overpass", fake_fetch)
    monkeypatch.setattr(sumo_net, "_clip_osm_by_bbox", fake_clip)
    monkeypatch.delenv(sumo_net.OSM_SOURCE_FILE_ENV, raising=False)
    return calls


def _map_osm(cache_dir: Path, text: str = OSM_WITH_BOUNDS) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / sumo_net.MAP_OSM_FILENAME
    path.write_text(text, encoding="utf-8")
    return path


def test_extent_from_bounds_header(tmp_path):
    path = _map_osm(tmp_path)
    assert sumo_net._osm_file_extent(path) == MAP_EXTENT


def test_extent_sidecar_wins_over_header(tmp_path):
    path = _map_osm(tmp_path)
    sidecar = tmp_path / sumo_net.MAP_OSM_EXTENT_FILENAME
    sidecar.write_text(json.dumps([139.0, 35.0, 140.0, 36.0]), encoding="utf-8")
    assert sumo_net._osm_file_extent(path) == (139.0, 35.0, 140.0, 36.0)


def test_extent_unknown_without_header_or_sidecar(tmp_path):
    path = _map_osm(tmp_path, OSM_WITHOUT_BOUNDS)
    assert sumo_net._osm_file_extent(path) is None


def test_bbox_covers_allows_small_overshoot():
    inside = (139.71, 35.62, 139.76, 35.67)
    slightly_out = (139.70 - 0.0004, 35.61, 139.77, 35.68 + 0.0004)
    far_out = (139.60, 35.61, 139.77, 35.68)
    assert sumo_net._bbox_covers(MAP_EXTENT, inside)
    assert sumo_net._bbox_covers(MAP_EXTENT, slightly_out)
    assert not sumo_net._bbox_covers(MAP_EXTENT, far_out)


def test_scene_map_osm_is_clipped_without_fetch(fakes, tmp_path):
    cache_dir = tmp_path / "map"
    map_osm = _map_osm(cache_dir)
    out = tmp_path / "job" / "osm_bbox.osm.xml"
    out.parent.mkdir()

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)

    assert fakes["fetch"] == []
    assert fakes["clip"] == [(map_osm, SPAWN)]
    assert out.exists()
    assert not out.with_suffix(".raw.osm").exists()


def test_map_downloaded_once_then_reused(fakes, tmp_path):
    cache_dir = tmp_path / "map"
    cache_dir.mkdir()
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)
    map_osm = cache_dir / sumo_net.MAP_OSM_FILENAME
    sidecar = cache_dir / sumo_net.MAP_OSM_EXTENT_FILENAME
    assert fakes["fetch"] == [sumo_net._bbox_union(MAP_EXTENT, SPAWN)]
    assert map_osm.is_file()
    assert json.loads(sidecar.read_text(encoding="utf-8")) == list(MAP_EXTENT)
    assert not (cache_dir / (sumo_net.MAP_OSM_FILENAME + ".part")).exists()

    other_spawn = (139.71, 35.62, 139.72, 35.63)
    sumo_net._get_osm(other_spawn, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)
    assert len(fakes["fetch"]) == 1
    assert fakes["clip"][-1] == (map_osm, other_spawn)


def test_map_enlarged_when_spawn_exceeds_stored_extent(fakes, tmp_path):
    cache_dir = tmp_path / "map"
    _map_osm(cache_dir)
    out = tmp_path / "osm_bbox.osm.xml"
    wide_spawn = (139.60, 35.60, 139.78, 35.69)

    sumo_net._get_osm(wide_spawn, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)

    assert fakes["fetch"] == [sumo_net._bbox_union(MAP_EXTENT, wide_spawn, MAP_EXTENT)]
    stored = json.loads((cache_dir / sumo_net.MAP_OSM_EXTENT_FILENAME).read_text())
    assert sumo_net._bbox_covers(tuple(stored), wide_spawn)
    assert fakes["clip"] == [(cache_dir / sumo_net.MAP_OSM_FILENAME, wide_spawn)]


def test_map_osm_without_extent_is_trusted(fakes, tmp_path):
    cache_dir = tmp_path / "map"
    map_osm = _map_osm(cache_dir, OSM_WITHOUT_BOUNDS)
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=None)

    assert fakes["fetch"] == []
    assert fakes["clip"] == [(map_osm, SPAWN)]


def test_per_bbox_fetch_without_cache_dir(fakes, tmp_path):
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(SPAWN, out)

    assert fakes["fetch"] == [SPAWN]
    assert fakes["clip"] == [(out.with_suffix(".raw.osm"), SPAWN)]
    assert not out.with_suffix(".raw.osm").exists()


def test_per_bbox_fetch_when_extent_unknown_and_no_map_osm(fakes, tmp_path):
    cache_dir = tmp_path / "map"
    cache_dir.mkdir()
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=None)

    assert fakes["fetch"] == [SPAWN]
    assert not (cache_dir / sumo_net.MAP_OSM_FILENAME).exists()


def test_source_file_override_wins(fakes, tmp_path, monkeypatch):
    cache_dir = tmp_path / "map"
    _map_osm(cache_dir)
    override = tmp_path / "override.osm"
    override.write_text(OSM_WITHOUT_BOUNDS, encoding="utf-8")
    monkeypatch.setenv(sumo_net.OSM_SOURCE_FILE_ENV, str(override))
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)

    assert fakes["fetch"] == []
    assert fakes["clip"] == [(out.with_suffix(".raw.osm"), SPAWN)]


def _cache_files(cache_dir: Path) -> set[str]:
    """Names in the cache dir other than the lock file."""
    return {p.name for p in cache_dir.iterdir()} - {sumo_net._MAP_OSM_LOCK_FILENAME}


def test_failed_map_download_falls_back_to_spawn_fetch(fakes, tmp_path, monkeypatch):
    """A failed map-level download leaves no partial file and does not block the run."""
    calls = []

    def fetch(bbox, path, *args, **kwargs):
        calls.append(tuple(bbox))
        if len(calls) == 1:
            Path(path).write_text("partial", encoding="utf-8")
            raise MobilityError("Error fetching OSM data from Overpass: boom")
        Path(path).write_text(OSM_WITHOUT_BOUNDS, encoding="utf-8")

    monkeypatch.setattr(sumo_net, "_fetch_osm_from_overpass", fetch)
    cache_dir = tmp_path / "map"
    cache_dir.mkdir()
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)

    assert calls == [sumo_net._bbox_union(MAP_EXTENT, SPAWN), SPAWN]
    assert _cache_files(cache_dir) == set()
    assert fakes["clip"] == [(out.with_suffix(".raw.osm"), SPAWN)]
    assert out.exists()


def test_oversized_map_falls_back_to_spawn_fetch_without_request(fakes, tmp_path):
    cache_dir = tmp_path / "map"
    cache_dir.mkdir()
    out = tmp_path / "osm_bbox.osm.xml"
    huge_map = (139.0, 35.0, 141.0, 37.0)  # 4 deg², over the Overpass limit

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=huge_map)

    assert fakes["fetch"] == [SPAWN]
    assert _cache_files(cache_dir) == set()


def test_spawn_fetch_still_rejects_oversized_bbox(tmp_path):
    with pytest.raises(MobilityError, match="exceeds"):
        sumo_net._fetch_osm_from_overpass((139.0, 35.0, 141.0, 37.0), tmp_path / "x.osm")


OVERPASS_TIMEOUT_RESPONSE = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<osm version="0.6" generator="Overpass API 0.7.62">\n'
    "<note>The data included in this document is from www.openstreetmap.org.</note>\n"
    '<meta osm_base="2026-10-20T12:00:00Z"/>\n'
    '<remark> runtime error: Query timed out in "query" at line 1 after 240 seconds. '
    "</remark>\n"
    "</osm>\n"
)
OSM_EMPTY_EXTRACT = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<osm version="0.6" generator="Overpass API">\n'
    "<note>no data here</note>\n"
    "</osm>\n"
)


@pytest.mark.parametrize(
    "text",
    [OVERPASS_TIMEOUT_RESPONSE, "", "<osm><node id=", "not xml at all"],
)
def test_check_osm_file_rejects_error_and_broken_responses(tmp_path, text):
    path = tmp_path / "resp.osm"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(sumo_net._OverpassResponseError):
        sumo_net._check_osm_file(path)


@pytest.mark.parametrize("text", [OSM_WITH_BOUNDS, OSM_WITHOUT_BOUNDS, OSM_EMPTY_EXTRACT])
def test_check_osm_file_accepts_data(tmp_path, text):
    path = tmp_path / "resp.osm"
    path.write_text(text, encoding="utf-8")
    sumo_net._check_osm_file(path)


class _FakeResponse:
    def __init__(self, body: bytes, gzipped: bool):
        import gzip
        import io

        self._buf = io.BytesIO(gzip.compress(body) if gzipped else body)
        self.headers = {"Content-Encoding": "gzip"} if gzipped else {}

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.mark.parametrize("gzipped", [False, True])
def test_overpass_error_remark_is_retried_not_stored(tmp_path, monkeypatch, gzipped):
    bodies = [OVERPASS_TIMEOUT_RESPONSE, OSM_WITHOUT_BOUNDS]
    requests = []

    def fake_urlopen(req, timeout):
        requests.append(req)
        return _FakeResponse(bodies[len(requests) - 1].encode("utf-8"), gzipped)

    monkeypatch.setattr(sumo_net.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(sumo_net.time, "sleep", lambda s: None)
    out = tmp_path / "raw.osm"

    sumo_net._fetch_osm_from_overpass(SPAWN, out, retries=2, delay=0)

    assert len(requests) == 2
    assert out.read_text(encoding="utf-8") == OSM_WITHOUT_BOUNDS


def test_overpass_persistent_error_raises(tmp_path, monkeypatch):
    def fake_urlopen(req, timeout):
        return _FakeResponse(OVERPASS_TIMEOUT_RESPONSE.encode("utf-8"), gzipped=False)

    monkeypatch.setattr(sumo_net.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(sumo_net.time, "sleep", lambda s: None)
    out = tmp_path / "raw.osm"

    with pytest.raises(MobilityError, match="timed out"):
        sumo_net._fetch_osm_from_overpass(SPAWN, out, retries=2, delay=0)
    assert not out.exists()


def test_poisoned_map_cache_is_discarded_and_refetched(fakes, tmp_path):
    """A cached Overpass error (as older versions could store) is not reused."""
    cache_dir = tmp_path / "map"
    _map_osm(cache_dir, OVERPASS_TIMEOUT_RESPONSE)
    (cache_dir / sumo_net.MAP_OSM_EXTENT_FILENAME).write_text(
        json.dumps(list(MAP_EXTENT)), encoding="utf-8"
    )
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)

    assert fakes["fetch"] == [sumo_net._bbox_union(MAP_EXTENT, SPAWN)]
    assert sumo_net._check_osm_file(cache_dir / sumo_net.MAP_OSM_FILENAME) is None
    assert fakes["clip"] == [(cache_dir / sumo_net.MAP_OSM_FILENAME, SPAWN)]


def test_poisoned_map_cache_without_map_extent_falls_back(fakes, tmp_path):
    cache_dir = tmp_path / "map"
    _map_osm(cache_dir, OVERPASS_TIMEOUT_RESPONSE)
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=None)

    assert fakes["fetch"] == [SPAWN]
    assert not (cache_dir / sumo_net.MAP_OSM_FILENAME).exists()


def test_temp_download_file_is_unique_per_call(fakes, tmp_path, monkeypatch):
    seen = []

    def fetch(bbox, path, *args, **kwargs):
        seen.append(Path(path))
        Path(path).write_text(OSM_WITHOUT_BOUNDS, encoding="utf-8")

    monkeypatch.setattr(sumo_net, "_fetch_osm_from_overpass", fetch)
    cache_dir = tmp_path / "map"
    sumo_net._fetch_map_osm(MAP_EXTENT, cache_dir / sumo_net.MAP_OSM_FILENAME)
    sumo_net._fetch_map_osm(MAP_EXTENT, cache_dir / sumo_net.MAP_OSM_FILENAME)

    assert len(set(seen)) == 2
    assert all(n.parent.name.startswith(sumo_net.MAP_OSM_FILENAME + ".") for n in seen)
    assert _cache_files(cache_dir) == {
        sumo_net.MAP_OSM_FILENAME,
        sumo_net.MAP_OSM_EXTENT_FILENAME,
    }


def test_check_osm_file_rejects_partial_data_with_trailing_remark(tmp_path):
    text = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<osm version="0.6" generator="Overpass API">\n'
        + "".join(f'  <node id="{i}" lat="35.65" lon="139.74"/>\n' for i in range(5000))
        + '<remark> runtime error: Query ran out of memory in "recurse" at line 1. '
        "</remark>\n</osm>\n"
    )
    path = tmp_path / "resp.osm"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(sumo_net._OverpassResponseError, match="out of memory"):
        sumo_net._check_osm_file(path)


def test_unwritable_cache_dir_falls_back_to_spawn_fetch(fakes, tmp_path):
    """A cache path that cannot hold the lock or the download does not block the run."""
    not_a_dir = tmp_path / "map"
    not_a_dir.write_text("not a directory", encoding="utf-8")
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=not_a_dir, map_extent=MAP_EXTENT)

    assert fakes["fetch"] == [SPAWN]
    assert fakes["clip"] == [(out.with_suffix(".raw.osm"), SPAWN)]
    assert out.exists()


def test_sidecar_write_failure_rolls_back_map_and_falls_back(fakes, tmp_path, monkeypatch):
    """A map.osm without its extent would be trusted for any spawn zone, so it is removed."""
    real_write_text = Path.write_text

    def write_text(self, *args, **kwargs):
        if self.name == sumo_net.MAP_OSM_EXTENT_FILENAME:
            real_write_text(self, "[139.7", encoding="utf-8")  # truncated, then fail
            raise OSError(28, "No space left on device")
        return real_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)
    cache_dir = tmp_path / "map"
    cache_dir.mkdir()
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)

    assert fakes["fetch"] == [sumo_net._bbox_union(MAP_EXTENT, SPAWN), SPAWN]
    assert _cache_files(cache_dir) == set()
    assert fakes["clip"] == [(out.with_suffix(".raw.osm"), SPAWN)]


@pytest.mark.parametrize("failure", ["write", "publish"])
@pytest.mark.parametrize("has_sidecar", [False, True])
def test_failed_cache_update_preserves_offline_reuse(
    fakes, tmp_path, monkeypatch, failure, has_sidecar
):
    """An unsuccessful expansion preserves the old cache for later spawn zones."""
    cache_dir = tmp_path / "map"
    old_map = _map_osm(cache_dir)
    sidecar = cache_dir / sumo_net.MAP_OSM_EXTENT_FILENAME
    if has_sidecar:
        sidecar.write_text(json.dumps(MAP_EXTENT), encoding="utf-8")
    old_map_bytes = old_map.read_bytes()
    old_sidecar_bytes = sidecar.read_bytes() if has_sidecar else None
    real_write_text = Path.write_text
    real_replace = sumo_net.os.replace

    def write_text(path, *args, **kwargs):
        if failure == "write" and path.name == sidecar.name:
            real_write_text(path, "[139.7", encoding="utf-8")
            raise OSError(28, "No space left on device")
        return real_write_text(path, *args, **kwargs)

    def replace(source, destination):
        if failure == "publish" and Path(destination) == sidecar:
            raise PermissionError("Cannot publish extent sidecar")
        return real_replace(source, destination)

    monkeypatch.setattr(Path, "write_text", write_text)
    monkeypatch.setattr(sumo_net.os, "replace", replace)
    outside = (139.80, 35.65, 139.81, 35.66)
    out = tmp_path / "outside.osm"
    sumo_net._get_osm(outside, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)

    assert fakes["fetch"] == [sumo_net._bbox_union(MAP_EXTENT, outside), outside]
    assert old_map.read_bytes() == old_map_bytes
    assert (sidecar.read_bytes() if sidecar.exists() else None) == old_sidecar_bytes
    assert _cache_files(cache_dir) == {old_map.name} | ({sidecar.name} if has_sidecar else set())

    sumo_net._get_osm(SPAWN, tmp_path / "reuse.osm", osm_cache_dir=cache_dir)
    assert len(fakes["fetch"]) == 2
    assert fakes["clip"][-1] == (old_map, SPAWN)


def test_sidecar_publish_failure_without_old_cache_leaves_no_map(fakes, tmp_path, monkeypatch):
    """A failed first publication cannot leave a map with unknown coverage."""
    cache_dir = tmp_path / "map"
    sidecar = cache_dir / sumo_net.MAP_OSM_EXTENT_FILENAME
    real_replace = sumo_net.os.replace

    def replace(source, destination):
        if Path(destination) == sidecar:
            raise PermissionError("Cannot publish extent sidecar")
        return real_replace(source, destination)

    monkeypatch.setattr(sumo_net.os, "replace", replace)
    sumo_net._get_osm(SPAWN, tmp_path / "spawn.osm", osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)

    assert fakes["fetch"] == [MAP_EXTENT, SPAWN]
    assert _cache_files(cache_dir) == set()


def test_overpass_retry_defaults_follow_operator_limits():
    """Retries wait at least the 30 s the public Overpass servers require."""
    import inspect

    params = inspect.signature(sumo_net._fetch_osm_from_overpass).parameters
    assert params["delay"].default >= 30.0
    assert params["max_delay"].default >= params["delay"].default


# --- OSM data bundled with the map under other names -------------------------

TILE_WEST = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<osm version="0.6" generator="osmium">\n'
    '  <bounds minlat="35.61" minlon="139.70" maxlat="35.68" maxlon="139.74"/>\n'
    '  <node id="1" lat="35.65" lon="139.72"/>\n'
    "</osm>\n"
)
TILE_EAST = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<osm version="0.6" generator="osmium">\n'
    '  <bounds minlat="35.61" minlon="139.74" maxlat="35.68" maxlon="139.77"/>\n'
    '  <node id="2" lat="35.65" lon="139.75"/>\n'
    "</osm>\n"
)
TILE_CORNERS_NO_BOUNDS = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<osm version="0.6" generator="osmium">\n'
    '  <node id="1" lat="35.61" lon="139.70"/>\n'
    '  <node id="2" lat="35.68" lon="139.77"/>\n'
    "</osm>\n"
)


def _read_osm_text(path: Path) -> str:
    import gzip

    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return f.read()
    return path.read_text(encoding="utf-8")


def _header_box(text: str) -> list[float] | None:
    import re

    m = re.search(
        r'<bounds minlat="([^"]+)" minlon="([^"]+)" maxlat="([^"]+)" maxlon="([^"]+)"', text
    )
    if m is None:
        return None
    minlat, minlon, maxlat, maxlon = (float(v) for v in m.groups())
    return [minlon, minlat, maxlon, maxlat]


@pytest.fixture
def fake_osmium(monkeypatch):
    """Replace osmium with a fake that sorts, merges and reports headers.

    Sorted and merged files are plain OSM XML whatever their suffix. The
    merged file carries no ``<bounds>``, so coverage must come from the
    extent sidecar. ``opts`` tunes the fake per test.
    """
    calls: list[tuple[str, ...]] = []
    opts = {"fail": None}

    def run(*args: str) -> str:
        calls.append(args)
        cmd = args[0]
        if cmd == opts["fail"]:
            raise MobilityError(f"'osmium {cmd}' failed: boom")
        if cmd in ("cat", "sort"):
            out = Path(args[args.index("-o") + 1])
            out.write_text(_read_osm_text(Path(args[1])), encoding="utf-8")
        elif cmd == "merge":
            out = Path(args[args.index("-o") + 1])
            nodes = "".join(
                line + "\n"
                for p in args[1 : args.index("-o")]
                for line in _read_osm_text(Path(p)).splitlines()
                if line.strip().startswith("<node")
            )
            out.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6">\n'
                + nodes
                + "</osm>\n",
                encoding="utf-8",
            )
        elif cmd == "fileinfo":
            assert "--extended" not in args, "coverage must come from headers, not data"
            box = _header_box(_read_osm_text(Path(args[-1])))
            return json.dumps({"header": {"boxes": [box] if box else []}})
        return ""

    monkeypatch.setattr(sumo_net, "_run_osmium", run)
    return calls, opts


def _tiles(cache_dir: Path, *texts: str, subdir: str = "s2_tiles") -> list[Path]:
    tile_dir = cache_dir / subdir
    tile_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, text in enumerate(texts):
        path = tile_dir / f"clip_{i}.osm"
        path.write_text(text, encoding="utf-8")
        paths.append(path)
    return paths


def test_bundled_tiles_are_merged_into_map_osm_once(fakes, fake_osmium, tmp_path):
    calls, _ = fake_osmium
    cache_dir = tmp_path / "map"
    tiles = _tiles(cache_dir, TILE_WEST, TILE_EAST)
    map_osm = cache_dir / sumo_net.MAP_OSM_FILENAME
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)

    assert fakes["fetch"] == []
    assert fakes["clip"] == [(map_osm, SPAWN)]
    assert [c[0] for c in calls] == ["sort", "sort", "merge", "fileinfo", "fileinfo"]
    assert [Path(c[1]) for c in calls[:2]] == tiles
    stored = json.loads((cache_dir / sumo_net.MAP_OSM_EXTENT_FILENAME).read_text())
    assert tuple(stored["extent"]) == MAP_EXTENT
    assert stored["coverage"] == [[139.70, 35.61, 139.74, 35.68], [139.74, 35.61, 139.77, 35.68]]
    assert _cache_files(cache_dir) == {
        "s2_tiles",
        sumo_net.MAP_OSM_FILENAME,
        sumo_net.MAP_OSM_EXTENT_FILENAME,
    }

    other_spawn = (139.71, 35.62, 139.72, 35.63)
    sumo_net._get_osm(other_spawn, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)
    assert len(calls) == 5
    assert fakes["fetch"] == []
    assert fakes["clip"][-1] == (map_osm, other_spawn)


def test_bundled_tiles_serve_even_without_map_extent(fakes, fake_osmium, tmp_path):
    cache_dir = tmp_path / "map"
    _tiles(cache_dir, TILE_WEST, TILE_EAST)
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=None)

    assert fakes["fetch"] == []
    assert fakes["clip"] == [(cache_dir / sumo_net.MAP_OSM_FILENAME, SPAWN)]


def test_single_compressed_bundle_is_converted(fakes, fake_osmium, tmp_path):
    import gzip

    calls, _ = fake_osmium
    cache_dir = tmp_path / "map"
    cache_dir.mkdir()
    gz = cache_dir / "map.osm.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as f:
        f.write(OSM_WITH_BOUNDS)
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)

    assert fakes["fetch"] == []
    assert [c[0] for c in calls] == ["sort", "fileinfo"]  # clipping needs ordered input
    assert Path(calls[0][1]) == gz
    assert fakes["clip"] == [(cache_dir / sumo_net.MAP_OSM_FILENAME, SPAWN)]
    stored = json.loads((cache_dir / sumo_net.MAP_OSM_EXTENT_FILENAME).read_text())
    assert tuple(stored) == MAP_EXTENT


@pytest.mark.parametrize("texts", [(TILE_CORNERS_NO_BOUNDS,), (TILE_CORNERS_NO_BOUNDS, TILE_EAST)])
def test_bundled_without_header_is_trusted_without_sidecar(
    fakes, fake_osmium, tmp_path, caplog, texts
):
    """A file without a header has no known coverage: trusted, like a shipped map.osm."""
    calls, _ = fake_osmium
    cache_dir = tmp_path / "map"
    _tiles(cache_dir, *texts)
    out = tmp_path / "osm_bbox.osm.xml"

    with caplog.at_level("WARNING"):
        sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)

    assert fakes["fetch"] == []
    assert fakes["clip"] == [(cache_dir / sumo_net.MAP_OSM_FILENAME, SPAWN)]
    assert not (cache_dir / sumo_net.MAP_OSM_EXTENT_FILENAME).exists()
    assert [c[0] for c in calls if c[0] == "fileinfo"] == ["fileinfo"]  # stops at the first
    assert any("declares no extent" in r.message for r in caplog.records)

    far_spawn = (139.80, 35.70, 139.81, 35.71)
    sumo_net._get_osm(far_spawn, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)
    assert fakes["fetch"] == []  # trusted as is, like a shipped map.osm without bounds


def test_bundled_too_small_is_enlarged_by_download(fakes, fake_osmium, tmp_path):
    cache_dir = tmp_path / "map"
    _tiles(cache_dir, TILE_WEST)  # west half only; SPAWN sits on the east side
    out = tmp_path / "osm_bbox.osm.xml"
    west_extent = (139.70, 35.61, 139.74, 35.68)

    sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)

    assert fakes["fetch"] == [sumo_net._bbox_union(MAP_EXTENT, SPAWN, west_extent)]
    assert fakes["clip"] == [(cache_dir / sumo_net.MAP_OSM_FILENAME, SPAWN)]


@pytest.mark.parametrize("map_extent", [MAP_EXTENT, None])
def test_bundled_merge_failure_falls_back(fakes, fake_osmium, tmp_path, caplog, map_extent):
    _, opts = fake_osmium
    opts["fail"] = "merge"
    cache_dir = tmp_path / "map"
    _tiles(cache_dir, TILE_WEST, TILE_EAST)
    out = tmp_path / "osm_bbox.osm.xml"

    with caplog.at_level("WARNING"):
        sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=map_extent)

    expected = sumo_net._bbox_union(MAP_EXTENT, SPAWN) if map_extent else SPAWN
    assert fakes["fetch"] == [expected]
    assert any("bundled OSM data" in r.message for r in caplog.records)
    assert not any(
        n.startswith(sumo_net.MAP_OSM_FILENAME + ".")
        for n in _cache_files(cache_dir)
        if n != sumo_net.MAP_OSM_EXTENT_FILENAME
    )
    assert out.exists()


def test_find_bundled_osm_prefers_single_map_file(tmp_path):
    (tmp_path / "map.osm.pbf").write_bytes(b"pbf")
    _tiles(tmp_path, TILE_WEST)
    assert sumo_net._find_bundled_osm(tmp_path) == [tmp_path / "map.osm.pbf"]


def test_find_bundled_osm_skips_map_osm_staging_and_raw_files(tmp_path):
    (tmp_path / sumo_net.MAP_OSM_FILENAME).write_text(OSM_WITH_BOUNDS, encoding="utf-8")
    staging = tmp_path / (sumo_net.MAP_OSM_FILENAME + ".abc123")
    staging.mkdir()
    (staging / sumo_net.MAP_OSM_FILENAME).write_text(OSM_WITH_BOUNDS, encoding="utf-8")
    (staging / "0.osm.pbf").write_bytes(b"pbf")
    (tmp_path / "job").mkdir()
    (tmp_path / "job" / "osm_bbox.raw.osm").write_text(OSM_WITH_BOUNDS, encoding="utf-8")
    (tmp_path / "master.usd").write_text("#usda 1.0", encoding="utf-8")
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    (tiles / "b.OSM").write_text(TILE_EAST, encoding="utf-8")
    (tiles / "a.osm.pbf").write_bytes(b"pbf")
    (tiles / "notes.txt").write_text("x", encoding="utf-8")

    assert sumo_net._find_bundled_osm(tmp_path) == [tiles / "a.osm.pbf", tiles / "b.OSM"]


def test_find_bundled_osm_without_directory(tmp_path):
    assert sumo_net._find_bundled_osm(tmp_path / "missing") == []
    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("x", encoding="utf-8")
    assert sumo_net._find_bundled_osm(not_a_dir) == []


@pytest.mark.parametrize(
    "value, expected",
    [
        ([139.70, 35.61, 139.77, 35.68], MAP_EXTENT),
        (("139.70", "35.61", "139.77", "35.68"), MAP_EXTENT),
        ([139.77, 35.61, 139.70, 35.68], None),  # west > east
        ([139.70, 35.61, 139.77], None),
        ([1e10, 0, 1e10, 0], None),
        ("not a box", None),
        (None, None),
    ],
)
def test_as_bbox(value, expected):
    assert sumo_net._as_bbox(value) == expected


# --- Overpass retries and the final error ------------------------------------


def _http_error(code: int) -> "sumo_net.urllib.error.HTTPError":
    import io

    return sumo_net.urllib.error.HTTPError(
        sumo_net._OVERPASS_URL, code, "busy", {}, io.BytesIO(b"<html>busy</html>")
    )


@pytest.mark.parametrize("code", [429, 502, 503, 504])
def test_overpass_overload_statuses_are_retried(tmp_path, monkeypatch, code):
    requests = []

    def fake_urlopen(req, timeout):
        requests.append(req)
        if len(requests) == 1:
            raise _http_error(code)
        return _FakeResponse(OSM_WITHOUT_BOUNDS.encode("utf-8"), gzipped=False)

    monkeypatch.setattr(sumo_net.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(sumo_net.time, "sleep", lambda s: None)
    out = tmp_path / "raw.osm"

    sumo_net._fetch_osm_from_overpass(SPAWN, out, retries=2, delay=0)

    assert len(requests) == 2
    assert out.read_text(encoding="utf-8") == OSM_WITHOUT_BOUNDS


@pytest.mark.parametrize("code", [400, 406])
def test_overpass_client_errors_are_not_retried(tmp_path, monkeypatch, code):
    requests = []

    def fake_urlopen(req, timeout):
        requests.append(req)
        raise _http_error(code)

    monkeypatch.setattr(sumo_net.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(sumo_net.time, "sleep", lambda s: None)

    with pytest.raises(MobilityError, match=f"HTTP {code}"):
        sumo_net._fetch_osm_from_overpass(SPAWN, tmp_path / "raw.osm", retries=3, delay=0)
    assert len(requests) == 1


def test_final_error_names_offline_sources(fakes, tmp_path, monkeypatch):
    def fetch(bbox, path, *args, **kwargs):
        raise MobilityError("Overpass API error (HTTP 502): busy")

    monkeypatch.setattr(sumo_net, "_fetch_osm_from_overpass", fetch)
    cache_dir = tmp_path / "map"
    cache_dir.mkdir()
    out = tmp_path / "osm_bbox.osm.xml"

    with pytest.raises(MobilityError) as info:
        sumo_net._get_osm(SPAWN, out, osm_cache_dir=cache_dir, map_extent=MAP_EXTENT)
    message = str(info.value)
    assert str(cache_dir / sumo_net.MAP_OSM_FILENAME) in message
    assert sumo_net.OSM_SOURCE_FILE_ENV in message
    assert message.endswith("Cause: Overpass API error (HTTP 502): busy")
    assert not out.exists()

    with pytest.raises(MobilityError) as info:
        sumo_net._get_osm(SPAWN, out)
    assert sumo_net.MAP_OSM_FILENAME not in str(info.value)
    assert sumo_net.OSM_SOURCE_FILE_ENV in str(info.value)


TILE_FAR_WEST = TILE_WEST.replace('maxlon="139.74"', 'maxlon="139.72"')
TILE_FAR_EAST = TILE_EAST.replace('minlon="139.74"', 'minlon="139.75"')
GAP_SPAWN = (139.725, 35.63, 139.745, 35.65)  # between the two tiles


@pytest.mark.parametrize("map_extent", [MAP_EXTENT, None])
def test_spawn_zone_in_gap_between_tiles_is_not_served_from_bundle(
    fakes, fake_osmium, tmp_path, map_extent
):
    cache_dir = tmp_path / "map"
    _tiles(cache_dir, TILE_FAR_WEST, TILE_FAR_EAST)
    out = tmp_path / "osm_bbox.osm.xml"

    sumo_net._get_osm(GAP_SPAWN, out, osm_cache_dir=cache_dir, map_extent=map_extent)

    if map_extent is None:
        assert fakes["fetch"] == [GAP_SPAWN]
        assert fakes["clip"] == [(out.with_suffix(".raw.osm"), GAP_SPAWN)]
    else:
        envelope = (139.70, 35.61, 139.77, 35.68)
        assert fakes["fetch"] == [sumo_net._bbox_union(MAP_EXTENT, GAP_SPAWN, envelope)]
        assert fakes["clip"] == [(cache_dir / sumo_net.MAP_OSM_FILENAME, GAP_SPAWN)]
        stored = json.loads((cache_dir / sumo_net.MAP_OSM_EXTENT_FILENAME).read_text())
        assert tuple(stored) == sumo_net._bbox_union(MAP_EXTENT, GAP_SPAWN, envelope)

    # A spawn zone inside one tile is still served from the merged bundle or
    # the enlarged download without another request.
    inside = (139.705, 35.62, 139.715, 35.63)
    sumo_net._get_osm(inside, out, osm_cache_dir=cache_dir, map_extent=map_extent)
    assert len(fakes["fetch"]) == 1
    assert fakes["clip"][-1] == (cache_dir / sumo_net.MAP_OSM_FILENAME, inside)


GRID = [
    (0.0, 0.0, 1.0, 1.0),
    (1.0, 0.0, 2.0, 1.0),
    (0.0, 1.0, 1.0, 2.0),
    (1.0, 1.0, 2.0, 2.0),
]


@pytest.mark.parametrize(
    "boxes, inner, covered",
    [
        (GRID, (0.2, 0.2, 1.8, 1.8), True),  # straddles all four tiles
        (GRID, (0.0, 0.0, 2.0, 2.0), True),  # exactly the envelope
        (GRID, (-0.0004, 0.5, 2.0004, 1.5), True),  # within tolerance
        (GRID, (-0.01, 0.5, 2.0, 1.5), False),
        (GRID[:3], (1.5, 1.5, 1.6, 1.6), False),  # missing corner tile
        (GRID[:3], (0.5, 0.5, 1.5, 1.5), False),  # overlaps the missing corner
        (GRID[:3], (0.1, 0.1, 1.9, 0.9), True),  # bottom row only
        ([GRID[0], GRID[1], (0.5, 0.5, 1.5, 1.5)], (0.9, 0.9, 1.1, 1.1), True),  # overlap
        ([GRID[0], GRID[3]], (0.9, 0.9, 1.1, 1.1), False),  # diagonal gap
        ([], (0.0, 0.0, 1.0, 1.0), False),
    ],
)
def test_boxes_cover(boxes, inner, covered):
    assert sumo_net._boxes_cover(boxes, inner) is covered


def test_extent_sidecar_round_trip_and_legacy_form(tmp_path):
    sidecar = tmp_path / sumo_net.MAP_OSM_EXTENT_FILENAME

    sumo_net._write_extent_sidecar(sidecar, [MAP_EXTENT])
    assert json.loads(sidecar.read_text()) == list(MAP_EXTENT)
    assert sumo_net._read_extent_sidecar(sidecar) == [MAP_EXTENT]

    sumo_net._write_extent_sidecar(sidecar, GRID)
    assert sumo_net._read_extent_sidecar(sidecar) == GRID
    assert json.loads(sidecar.read_text())["extent"] == [0.0, 0.0, 2.0, 2.0]

    map_osm = _map_osm(tmp_path, OSM_WITHOUT_BOUNDS)
    assert sumo_net._osm_file_coverage(map_osm) == GRID
    assert sumo_net._osm_file_extent(map_osm) == (0.0, 0.0, 2.0, 2.0)


@pytest.mark.parametrize(
    "text", ["[139.7", "{}", '{"coverage": []}', '{"coverage": [[1, 2]]}', "42"]
)
def test_unreadable_sidecar_falls_back_to_header(tmp_path, text, caplog):
    map_osm = _map_osm(tmp_path)
    (tmp_path / sumo_net.MAP_OSM_EXTENT_FILENAME).write_text(text, encoding="utf-8")
    with caplog.at_level("WARNING"):
        assert sumo_net._osm_file_coverage(map_osm) == [MAP_EXTENT]
    assert any("sidecar" in r.message for r in caplog.records)
