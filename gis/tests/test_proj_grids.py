# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the PROJ geoid grid bundle and runtime network fallback.

These are container-only integration tests:

  1. ``test_bundled_grids_present`` — for each curated pattern in
     ``container/install_proj_grids.py``, asserts at least one matching
     grid is on disk in pyproj's data dir. Catches a broken/incomplete
     bake-in step.

  2. ``test_runtime_download_fetches_missing_grid`` — picks a region we
     deliberately do NOT bundle (New Zealand), redirects PROJ's writable
     cache to a tmp dir, and runs a compound-CRS transform that requires
     the missing grid. Asserts that PROJ fetched the grid from
     ``cdn.proj.org`` and applied a real geoid undulation. This is what
     ``PROJ_NETWORK=ON`` is supposed to guarantee.

Both tests are skipped outside the container and when the CDN is
unreachable.
"""

from __future__ import annotations

import fnmatch
import socket
import sys
from pathlib import Path

import pytest

_CONTAINER_DIR = Path(__file__).resolve().parents[1] / "container"
sys.path.insert(0, str(_CONTAINER_DIR))
from install_proj_grids import GRID_PATTERNS  # noqa: E402


def _looks_like_container() -> bool:
    return sys.platform.startswith("linux") and Path("/usr/local/OpenUSD").exists()


def _cdn_reachable() -> bool:
    try:
        with socket.create_connection(("cdn.proj.org", 443), timeout=5):
            return True
    except OSError:
        return False


container_only = pytest.mark.skipif(
    not _looks_like_container(),
    reason="Container-only test; skipped on host environment.",
)

network_required = pytest.mark.skipif(
    not _cdn_reachable(),
    reason="cdn.proj.org unreachable; skipping network-dependent test.",
)


@container_only
def test_bundled_grids_present() -> None:
    import pyproj

    data_dir = Path(pyproj.datadir.get_data_dir())
    existing = sorted(p.name for p in data_dir.glob("*.tif"))

    missing_patterns = [
        pat for pat in GRID_PATTERNS
        if not any(fnmatch.fnmatch(name, pat) for name in existing)
    ]

    assert not missing_patterns, (
        f"No bundled grids match patterns: {missing_patterns}\n"
        f"Data dir: {data_dir}\n"
        f"Found {len(existing)} .tif files; first 20: {existing[:20]}"
    )


@container_only
@network_required
def test_runtime_download_fetches_missing_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pyproj
    from pyproj import Transformer

    monkeypatch.setenv("PROJ_NETWORK", "ON")
    if hasattr(pyproj, "network") and hasattr(pyproj.network, "set_network_enabled"):
        pyproj.network.set_network_enabled(active=True)

    data_dir = Path(pyproj.datadir.get_data_dir())
    bundled_nz = list(data_dir.glob("nz_linz_*.tif"))
    assert not bundled_nz, (
        f"NZ grids are bundled ({bundled_nz}); pick a different non-bundled "
        "region for the runtime-download test."
    )

    # PROJ's writable cache location is locked in when its first context is
    # constructed, which happens at pyproj import time (well before this
    # test runs). PROJ_USER_WRITABLE_DIRECTORY would have to be set before
    # *any* pyproj import to redirect it; setting it now is silently
    # ignored. So look at PROJ's *actual* user-writable dir and verify the
    # network fetch lands cache.db there.
    cache_db = Path(pyproj.datadir.get_user_data_dir()) / "cache.db"
    cache_db.unlink(missing_ok=True)

    # PROJ_NETWORK=ON does NOT download full .tif files. It fetches only
    # the chunks it needs via HTTP Range requests and stores them in
    # cache.db. So our two pieces of evidence that the network fetch
    # worked are:
    #   (a) the transform returns a height consistent with NZGeoid2016
    #       (distinguishes it from EGM2008 fallback and identity), and
    #   (b) cache.db is created at PROJ's user-writable dir.
    try:
        # NZGD2000 (EPSG:4167) horizontal + NZVD2016 (EPSG:7839) vertical.
        # Auckland: NZGeoid2016 undulation is ~+34 m, EGM2008 is ~+30 m,
        # identity is 0. Use a tight window that only NZGeoid2016 satisfies.
        transformer = Transformer.from_crs("EPSG:4167+7839", "EPSG:4979", always_xy=True)
        _, _, h_ell = transformer.transform(174.76, -36.85, 0.0)

        assert 33.0 < h_ell < 36.0, (
            f"Expected NZGeoid2016-corrected ellipsoidal height ~+34 m, got {h_ell:.3f} m. "
            "PROJ likely fell back to EGM2008 or an identity vertical transform — the "
            "network grid fetch did not occur."
        )

        assert cache_db.exists() and cache_db.stat().st_size > 0, (
            f"Expected PROJ to populate {cache_db} after a network grid fetch, "
            "but it does not exist or is empty."
        )
    finally:
        # Best-effort cleanup so we don't leave PROJ's cache populated for
        # subsequent test runs. Ignore failures; the cache file is harmless.
        try:
            cache_db.unlink(missing_ok=True)
        except OSError:
            pass
