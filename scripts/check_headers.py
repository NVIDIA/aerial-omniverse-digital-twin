#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check, and optionally fix, the licence header of every source file.

The expected header sits at the top of the file, after a shebang or an encoding line if there is one. For files whose
comments start with ``#`` it is two lines:

    # SPDX-FileCopyrightText: Copyright (c) <years> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

(Dockerfiles and CMake lists included), and for C-family, TypeScript, JavaScript and protobuf files it is one block comment:

    /*
     * SPDX-FileCopyrightText: Copyright (c) <years> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
     * SPDX-License-Identifier: Apache-2.0
     */

<years> is a year or a range such as ``2024-2026``.

Usage (from the repository root):
    scripts/check_headers.py [PATH ...] [--exclude GLOB ...] [--fix] [--relabel-proprietary]

Without --fix the script reports every file that does not carry the header and exits 1 if there is any. With --fix
it rewrites what it can rewrite mechanically:
  * the identifier moved onto its own line when the file has the two SPDX lines but "All rights reserved." and
    the identifier share a line, and a ``//`` two-line header turned into the block comment;
  * "NVIDIA CORPORATION." replaced by "NVIDIA CORPORATION & AFFILIATES." in a header that is otherwise the template,
    or that is a bare copyright line without a licence;
  * the header added to a file that has no copyright or licence line at all, with the file's first and last commit
    years taken from git.
A file whose header is the proprietary "retain all intellectual property" notice, or the CUDA Samples EULA notice, is
reported but left alone unless --relabel-proprietary is given, because relabelling it is a licensing decision, not a
formatting one. A file whose header carries another licence's text (a BSD block, for example) is reported and never
rewritten: it may be third-party code. Name such a file with --allow once its header has been checked by hand.

Files that are not ours are skipped: node_modules, build directories, generated protobuf modules, nested repositories
(git submodules), and anything matching an --exclude glob (the same globs the release packaging uses to leave files out).
"""
import argparse
import datetime
import fnmatch
import os
import re
import subprocess
import sys

ENTITY = "NVIDIA CORPORATION & AFFILIATES"
TEMPLATE_1 = "SPDX-FileCopyrightText: Copyright (c) {years} " + ENTITY + ". All rights reserved."
TEMPLATE_2 = "SPDX-License-Identifier: Apache-2.0"

HASH_TYPES = {".py", ".pyi", ".sh", ".bash", ".cmake", ".yml", ".yaml", ".toml", ".txt"}
SLASH_TYPES = {".cpp", ".cc", ".cxx", ".c", ".hpp", ".h", ".hh", ".cu", ".cuh", ".ts", ".tsx", ".js", ".mjs", ".proto", ".impl"}
SKIP_DIRS = {"node_modules", ".git", "build", "dist", ".venv", "__pycache__", ".next"}
SKIP_FILE_RE = re.compile(r"(_pb2(_grpc)?\.py|\.d\.ts|package-lock\.json)$")
HEAD_LINES = 25

COPYRIGHT_RE = re.compile(r"Copyright \(c\) (?P<years>[0-9]{4}(?:\s*[-,]\s*[0-9]{4})*),? (?P<entity>NVIDIA CORPORATION(?: & AFFILIATES)?)\.\s*All rights reserved\.", re.I)
SAME_LINE_RE = re.compile(r"^(?P<prefix>\s*(?:#|//|\*)\s*)All rights reserved\.\s*SPDX-License-Identifier:\s*Apache-2\.0\s*$")
PROPRIETARY_RE = re.compile(r"retain all intellectual property|NVIDIA end user license agreement|strictly prohibited", re.I)
# a line of the proprietary notice block: its sentences, its copyright line, or bare comment decoration
NOTICE_LINE_RE = re.compile(r"^\s*(?:(?:#|//|\*|/\*+|\*+/)\s*)*(?:\**/?\s*$|Copyright\b|NVIDIA CORPORATION\b|and proprietary rights\b|and any modifications thereto\b|distribution of this (?:software|material)\b|disclosure or distribution\b|license agreement from\b|is strictly prohibited|Please refer to the NVIDIA\b|with this source code\b|this software\. Any use\b|this software and related documentation\b|reserved\.\s*$)", re.I)
OTHER_LICENSE_RE = re.compile(r"Redistribution and use in source and binary forms|Permission is hereby granted|Licensed under the Apache License", re.I)


def marker_for(path):
    name = os.path.basename(path)
    if name == "CMakeLists.txt" or name.endswith(".cmake") or (name.startswith("Dockerfile") and not name.endswith(".dockerignore")):
        return "#"
    ext = os.path.splitext(name)[1].lower()
    if ext in HASH_TYPES:
        if ext == ".txt" and name != "CMakeLists.txt":
            return None
        return "#"
    if ext in SLASH_TYPES:
        return "//"
    return None


def git_years(path):
    try:
        out = subprocess.run(["git", "log", "--follow", "--format=%ad", "--date=format:%Y", "--", path],
                             capture_output=True, text=True, check=True).stdout.split()
    except subprocess.CalledProcessError:
        out = []
    if not out:
        y = str(datetime.date.today().year)
        return y
    first, last = out[-1], out[0]
    return first if first == last else f"{first}-{last}"


def classify(lines, marker):
    """What the top of the file says: 'ok', 'same-line', 'slash-form', 'old-entity', 'proprietary', 'other-license', 'missing'."""
    head = lines[:HEAD_LINES]
    text = "".join(head)
    if PROPRIETARY_RE.search(text):
        return "proprietary"
    for i, line in enumerate(head):
        if "SPDX-FileCopyrightText" in line and ENTITY in line and "All rights reserved" in line:
            if i + 1 < len(head) and TEMPLATE_2 in head[i + 1]:
                if marker == "//":
                    # the block form: "/*" above, " */" below
                    block = i >= 1 and head[i - 1].strip() == "/*" and i + 2 < len(head) and head[i + 2].strip() == "*/" and line.startswith(" * ")
                    return "ok" if block else "slash-form"
                return "ok"
        if "SPDX-FileCopyrightText" in line and i + 1 < len(head) and SAME_LINE_RE.match(head[i + 1]):
            return "same-line"
    if OTHER_LICENSE_RE.search(text):
        return "other-license"
    m = COPYRIGHT_RE.search(text)
    if m:
        return "old-entity" if m.group("entity").upper() == "NVIDIA CORPORATION" else "ok-copyright-no-spdx"
    if re.search(r"copyright|SPDX-License-Identifier", text, re.I):
        return "other-license"
    return "missing"


def insertion_point(lines):
    """Index of the first line that is not a shebang or an encoding declaration."""
    i = 0
    if lines and lines[0].startswith("#!"):
        i = 1
    if i < len(lines) and re.match(r"^#.*coding[:=]", lines[i]):
        i += 1
    return i


def header_block(marker, years):
    if marker == "//":
        return ["/*\n", f" * {TEMPLATE_1.format(years=years)}\n", f" * {TEMPLATE_2}\n", " */\n"]
    return [f"{marker} {TEMPLATE_1.format(years=years)}\n", f"{marker} {TEMPLATE_2}\n"]


def fix(path, lines, kind, relabel):
    marker = marker_for(path)
    if marker is None:
        return None
    out = list(lines)
    if kind == "slash-form":
        for i, line in enumerate(out[:HEAD_LINES]):
            if "SPDX-FileCopyrightText" in line and i + 1 < len(out) and TEMPLATE_2 in out[i + 1]:
                years = re.search(r"\(c\) ([0-9-]+)", line).group(1)
                out[i:i + 2] = header_block(marker, years)
                return out
        return None
    if kind == "same-line":
        for i, line in enumerate(out[:HEAD_LINES]):
            if "SPDX-FileCopyrightText" in line and i + 1 < len(out) and SAME_LINE_RE.match(out[i + 1]):
                m = COPYRIGHT_RE.search(line + " All rights reserved.")
                years = m.group("years").replace(" ", "") if m else re.search(r"\(c\) ([0-9-]+)", line).group(1)
                out[i:i + 2] = header_block(marker, years)
                return out
        return None
    if kind == "old-entity":
        for i, line in enumerate(out[:HEAD_LINES]):
            m = COPYRIGHT_RE.search(line)
            if m:
                years = m.group("years").replace(" ", "")
                # a bare copyright line, or the first template line with the old name: both become the two template lines
                end = i + 2 if (i + 1 < len(out) and TEMPLATE_2 in out[i + 1]) else i + 1
                out[i:end] = header_block(marker, years)
                return out
        return None
    if kind == "missing":
        years = git_years(path)
        at = insertion_point(out)
        block = header_block(marker, years)
        if at < len(out) and out[at].strip():
            block.append("\n")
        out[at:at] = block
        return out
    if kind == "proprietary" and relabel:
        # the proprietary notice is one comment block at the top. Only its own lines go: the notice sentences, the
        # copyright line and the block's decoration. The first line that is anything else (a documentation comment, a
        # lint directive, an #include) ends the block, whether or not a blank line separates them.
        at = insertion_point(out)
        end = at
        while end < len(out) and NOTICE_LINE_RE.match(out[end]):
            end += 1
        if not PROPRIETARY_RE.search("".join(out[at:end])):
            return None
        m = COPYRIGHT_RE.search("".join(out[at:end]))
        years = m.group("years").replace(" ", "") if m else git_years(path)
        out[at:end] = header_block(marker, years)
        return out
    return None


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="*", default=["."])
    ap.add_argument("--exclude", action="append", default=[], help="glob of paths to skip, relative to the repository root; repeatable")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--relabel-proprietary", action="store_true", help="with --fix: replace a proprietary notice block by the template")
    ap.add_argument("--allow", action="append", default=[], help="path whose header is accepted as it is (a file under another licence); repeatable")
    ap.add_argument("--quiet", action="store_true", help="print the summary only")
    a = ap.parse_args(argv)
    excludes = [e.rstrip("/") for e in a.exclude]

    def excluded(rel):
        return any(fnmatch.fnmatch(rel, e) or rel == e or rel.startswith(e + "/") for e in excludes)

    files = []
    missing = [root for root in a.paths if not os.path.exists(root)]
    if missing:
        print("no such path: " + ", ".join(missing))
        return 2
    for root in a.paths:
        if os.path.isfile(root):
            rel = os.path.normpath(root)
            if excluded(rel) or SKIP_FILE_RE.search(os.path.basename(rel)):
                continue  # the same filters as the directory walk
            if marker_for(rel) is None:
                print(f"not a source file the check covers: {rel}")
                return 2
            files.append(rel)
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            # a nested repository (a git submodule has a .git file in its root) is someone else's tree
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not excluded(os.path.normpath(os.path.join(dirpath, d)))
                           and not os.path.exists(os.path.join(dirpath, d, ".git"))]
            for f in filenames:
                rel = os.path.normpath(os.path.join(dirpath, f))
                if SKIP_FILE_RE.search(f) or excluded(rel) or marker_for(rel) is None:
                    continue
                files.append(rel)
    counts = {}
    problems = []
    for path in sorted(files):
        try:
            with open(path, encoding="utf-8") as fh:
                lines = fh.readlines()
        except (UnicodeDecodeError, OSError):
            continue
        kind = classify(lines, marker_for(path))
        if path in a.allow or os.path.normpath(path) in [os.path.normpath(x) for x in a.allow]:
            counts["allowed"] = counts.get("allowed", 0) + 1
            continue
        if kind == "ok":
            counts["ok"] = counts.get("ok", 0) + 1
            continue
        if kind == "ok-copyright-no-spdx":
            kind = "old-entity"  # current name, but no identifier: the fix adds the identifier line
        counts[kind] = counts.get(kind, 0) + 1
        if a.fix:
            new = fix(path, lines, kind, a.relabel_proprietary)
            if new is not None:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.writelines(new)
                counts["fixed"] = counts.get("fixed", 0) + 1
                continue
        problems.append((kind, path))
    if not a.quiet:
        for kind, path in problems:
            print(f"{kind:14} {path}")
    print("header check: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
