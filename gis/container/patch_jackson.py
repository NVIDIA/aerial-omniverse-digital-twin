#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Patch jackson-databind vulnerabilities in mago-3d-tiler.

Replaces bundled jackson-databind 2.19.0 with 2.21.4 inside the mago-3d-tiler
uber-JAR by swapping the nested ``jackson-databind-2.19.0.jar`` for the fixed
version.

Addresses: GHSA-j3rv-43j4-c7qm, GHSA-rmj7-2vxq-3g9f
"""

import io
import shutil
import sys
import zipfile
import zlib


def _safe_read(zin, item, raw_bytes):
    """Read a ZIP entry, falling back to raw bytes for overlapping entries."""
    try:
        return zin.read(item.filename)
    except Exception:
        offset = item.header_offset + 30 + len(item.filename) + len(item.extra)
        chunk = raw_bytes[offset:offset + item.compress_size]
        if item.compress_type == zipfile.ZIP_DEFLATED:
            return zlib.decompress(chunk, -15)
        return chunk


def patch_nested_jar(jar_path, old_name, new_jar_path, new_name):
    """Replace and rename a nested JAR inside an uber-JAR (mago-3d-tiler style)."""
    tmp = jar_path + ".tmp"
    with open(jar_path, "rb") as f:
        raw = f.read()
    seen = set()
    replaced = False
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zin:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename in seen:
                    continue
                seen.add(item.filename)
                if item.filename == old_name:
                    zout.write(new_jar_path, new_name)
                    print(f"  Replaced {old_name} -> {new_name}")
                    replaced = True
                    continue
                data = _safe_read(zin, item, raw)
                if item.filename.startswith("META-INF/maven/com.fasterxml.jackson.core/jackson-databind/"):
                    text = data.decode("utf-8", errors="replace")
                    if "2.19.0" in text:
                        data = text.replace("2.19.0", "2.21.4").encode("utf-8")
                        print(f"  Updated version in {item.filename}")
                zout.writestr(item, data)
    if not replaced:
        import os
        os.unlink(tmp)
        raise FileNotFoundError(f"{old_name} not found in {jar_path} — patch aborted, JAR unchanged")
    shutil.move(tmp, jar_path)
    print(f"Patched: {jar_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <tiler.jar> <jackson-databind-new.jar>")
        sys.exit(1)
    tiler, new_jd = sys.argv[1], sys.argv[2]
    patch_nested_jar(tiler, "jackson-databind-2.19.0.jar", new_jd, "jackson-databind-2.21.4.jar")
