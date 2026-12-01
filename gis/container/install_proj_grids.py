# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pre-bundle common PROJ geoid grids into the image.

Downloads a curated set of vertical-datum (geoid) grids from cdn.proj.org
into pyproj's system data directory so that compound-CRS transforms work
offline for the regions we commonly handle. Any grid not bundled here
will be fetched on-demand at runtime via PROJ_NETWORK=ON and cached.

Run during image build (after pyproj is pip-installed):
    python3 /tmp/install_proj_grids.py
"""

from __future__ import annotations

import fnmatch
import json
import os
import shutil
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request

import pyproj


# Generous per-read timeout for individual grid downloads. Once data is
# flowing, downloads of up to ~50 MB complete well under this; if no bytes
# move for this long, fail fast so the image build doesn't hang.
_DOWNLOAD_TIMEOUT_S = 120


CDN = "https://cdn.proj.org"
MANIFEST_URL = f"{CDN}/files.geojson"

GRID_PATTERNS = [
    "us_nga_egm96_15.tif",
    "us_nga_egm08_*.tif",
    "jp_gsi_gsigeo2011.tif",
    "us_noaa_g2018*.tif",
    "de_bkg_gcg2016.tif",
    "fr_ign_RAF20.tif",
    "uk_os_OSGM15_GB.tif",
    "fi_nls_*.tif",
    "ca_nrc_HT2_*.tif",
    "au_ga_AUSGeoid2020*.tif",
]


def _is_safe_grid_name(name: str, target: str) -> bool:
    """Return True iff ``name`` is a plain filename safe to write under ``target``.

    The script consumes a remote JSON manifest from cdn.proj.org and writes
    files derived from it. ``fnmatch`` does not anchor path separators (``*``
    matches ``/``), so a malicious entry like ``fi_nls_../../etc/cron.d/x.tif``
    would pass the curated-pattern filter and traverse out of ``target``.
    Reject anything that isn't a simple filename, lives at an absolute path,
    contains separators or up-level segments, or that resolves outside the
    target directory after path normalization. Also enforce a .tif extension
    so the manifest can't redirect us to install arbitrary file types.
    """
    if not name or not name.endswith(".tif"):
        return False
    if os.path.isabs(name) or name != os.path.basename(name):
        return False
    if any(part in {"", "..", "."} for part in name.split("/")):
        return False
    target_abs = os.path.abspath(target)
    candidate_abs = os.path.abspath(os.path.join(target_abs, name))
    return os.path.commonpath([target_abs, candidate_abs]) == target_abs


def main() -> int:
    target = pyproj.datadir.get_data_dir()
    print(f"Target dir: {target}")
    os.makedirs(target, exist_ok=True)

    with urllib.request.urlopen(MANIFEST_URL, timeout=60) as resp:
        manifest = json.load(resp)

    raw_names = [f["properties"]["name"] for f in manifest["features"]]
    wanted = sorted({
        n for n in raw_names
        if any(fnmatch.fnmatch(n, pat) for pat in GRID_PATTERNS)
    })
    safe, rejected = [], []
    for n in wanted:
        (safe if _is_safe_grid_name(n, target) else rejected).append(n)
    if rejected:
        print(f"WARNING: rejected {len(rejected)} unsafe manifest entries: {rejected}")
    print(f"Manifest has {len(raw_names)} files; {len(safe)} match curated list")

    total_bytes = 0
    for i, name in enumerate(safe, 1):
        dst = os.path.join(target, name)
        if os.path.exists(dst):
            print(f"  [{i}/{len(safe)}] {name}  (already present)")
            total_bytes += os.path.getsize(dst)
            continue
        # Quote name to defend against any future filenames containing
        # characters with special URL meaning; today this is a no-op since
        # PROJ filenames are [A-Za-z0-9_.-]+, but cheap defense-in-depth.
        url = f"{CDN}/{urllib.parse.quote(name)}"
        # Download to a .part path and atomically rename on success so a
        # build interrupted mid-download cannot leave a truncated file that
        # the next idempotent run treats as "already present".
        #
        # Stream via urlopen(timeout=...) instead of urllib.request.urlretrieve,
        # because urlretrieve has no timeout parameter and a stalled
        # connection would hang the image build forever.
        tmp = dst + ".part"
        try:
            with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_S) as resp, \
                    open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out)
            os.replace(tmp, dst)
        except (urllib.error.URLError, urllib.error.HTTPError, socket.timeout, TimeoutError) as exc:
            if os.path.exists(tmp):
                os.remove(tmp)
            print(f"  ERROR: failed to download {url}: {exc}", file=sys.stderr)
            raise
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
        size = os.path.getsize(dst)
        total_bytes += size
        print(f"  [{i}/{len(safe)}] {name}  ({size / 1e6:.2f} MB)")

    print(f"Done. {len(safe)} grids, {total_bytes / 1e6:.1f} MB total.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
