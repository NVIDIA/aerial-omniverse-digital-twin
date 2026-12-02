# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Best-effort versions of libraries that influence outputs."""

from __future__ import annotations

import sys

from .config import version as _AODT_VERSION


def collect_code_versions() -> dict[str, str]:
    """Return a JSON-serializable mapping of library versions; never raises."""
    versions: dict[str, str] = {
        "aodt": str(_AODT_VERSION),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    }

    def _try(name: str, fn) -> None:
        try:
            v = fn()
            if v is not None:
                versions[name] = str(v)
        except Exception:
            pass

    def _pyproj_version():
        import pyproj
        return getattr(pyproj, "__version__", None)

    def _proj_version():
        import pyproj
        return getattr(pyproj, "proj_version_str", None)

    def _rasterio_version():
        import rasterio
        return getattr(rasterio, "__version__", None)

    def _gdal_version():
        try:
            import rasterio
            v = getattr(rasterio, "__gdal_version__", None)
            if v is not None:
                return v
        except Exception:
            pass
        from osgeo import gdal
        return getattr(gdal, "__version__", None)

    def _usd_version():
        from pxr import Usd
        v = Usd.GetVersion()
        return ".".join(str(x) for x in v) if v else None

    _try("pyproj", _pyproj_version)
    _try("proj", _proj_version)
    _try("rasterio", _rasterio_version)
    _try("gdal", _gdal_version)
    _try("usd", _usd_version)

    return versions
