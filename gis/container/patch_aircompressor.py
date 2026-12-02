#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Patch aircompressor vulnerability (GHSA-vx9q-rhv9-3jvg) in mago-3d-tiler.

Replaces bundled aircompressor 0.27 with 2.0.3 inside the mago-3d-tiler
uber-JAR by swapping the nested ``aircompressor-0.27.jar`` for the fixed
version.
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
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zin:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename in seen:
                    continue
                seen.add(item.filename)
                if item.filename == old_name:
                    zout.write(new_jar_path, new_name)
                    print(f"  Replaced {old_name} -> {new_name}")
                    continue
                data = _safe_read(zin, item, raw)
                if item.filename.startswith("META-INF/maven/io.airlift/aircompressor/"):
                    text = data.decode("utf-8", errors="replace")
                    if "0.27" in text:
                        data = text.replace("0.27", "2.0.3").encode("utf-8")
                        print(f"  Updated version in {item.filename}")
                zout.writestr(item, data)
    shutil.move(tmp, jar_path)
    print(f"Patched: {jar_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <tiler.jar> <aircompressor-new.jar>")
        sys.exit(1)
    tiler, new_ac = sys.argv[1], sys.argv[2]
    patch_nested_jar(tiler, "aircompressor-0.27.jar", new_ac, "aircompressor-2.0.3.jar")
