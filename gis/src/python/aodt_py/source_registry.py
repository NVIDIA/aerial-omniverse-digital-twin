# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tracks materialized input files (user-supplied + downloaded) for a scene run.

Files are hashed at registration time so producers may delete the source
afterwards (e.g. Terrarium tiles inside a TemporaryDirectory).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Iterator, Optional


_CHUNK = 1 << 20


def hash_file(path: str | Path) -> tuple[int, str]:
    """Return ``(size_bytes, sha256_hex)`` for *path*."""
    p = Path(path)
    h = hashlib.sha256()
    size = 0
    with p.open("rb") as f:
        while True:
            chunk = f.read(_CHUNK)
            if not chunk:
                break
            size += len(chunk)
            h.update(chunk)
    return size, h.hexdigest()


class SourceRegistry:
    """Append-only collection of input file fingerprints."""

    def __init__(self) -> None:
        self._entries: list[dict] = []

    def add(
        self,
        role: str,
        path: str | Path,
        *,
        origin: str,
        ref: Optional[str] = None,
    ) -> None:
        """Hash *path* and append a fingerprint entry with the given *role*."""
        size, sha = hash_file(path)
        entry = {
            "role": str(role),
            "name": Path(path).name,
            "origin": str(origin),
            "size": size,
            "sha256": sha,
        }
        if ref is not None:
            entry["ref"] = str(ref)
        self._entries.append(entry)

    def add_glob(
        self,
        role: str,
        directory: str | Path,
        pattern: str,
        *,
        origin: str,
    ) -> int:
        """Register every file in *directory* matching *pattern*. Returns count."""
        count = 0
        for p in sorted(Path(directory).glob(pattern)):
            if p.is_file():
                self.add(role, p, origin=origin, ref=p.name)
                count += 1
        return count

    def __iter__(self) -> Iterator[dict]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def to_list(self) -> list[dict]:
        """Return a sorted copy of registered fingerprint entries."""
        return sorted(
            (dict(e) for e in self._entries),
            key=lambda e: (e["role"], e["name"], e["sha256"]),
        )

    def extend(self, entries: Iterable[dict]) -> None:
        """Append copies of existing fingerprint *entries*."""
        for e in entries:
            self._entries.append(dict(e))
