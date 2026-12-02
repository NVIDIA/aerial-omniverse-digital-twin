# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every Warp launch in the package passes as many arguments as its kernel takes.

``wp.launch`` checks the count only when it runs, and some launches (the SUMO
and GPX clearance checks among them) run in no CPU test. This test reads the
source of every module of ``mobility_model``, finds each ``wp.launch`` call,
counts the arguments it passes (``inputs`` plus ``outputs``) and compares the
count with the kernel's parameters as Warp lists them (``kernel.adj.args``,
the list ``wp.launch`` compares with). CPU only: nothing is launched.
"""

from __future__ import annotations

import ast
import importlib
from dataclasses import dataclass
from pathlib import Path

import warp as wp

import mobility_model

PACKAGE_DIR = Path(mobility_model.__file__).resolve().parent


@dataclass(frozen=True)
class LaunchSite:
    """One ``wp.launch`` call in the package source."""

    module: str
    path: str
    line: int
    kernel: str
    passed: int | None  # None when the arguments are not written out as lists

    def __str__(self) -> str:
        """Return the site as path:line and the kernel it launches."""
        return f"{self.path}:{self.line} ({self.kernel})"


def _is_wp_launch(node: ast.Call) -> bool:
    """Return True for a call written ``wp.launch(...)``."""
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "launch"
        and isinstance(func.value, ast.Name)
        and func.value.id == "wp"
    )


def _kernel_name(node: ast.Call) -> str:
    """Return the kernel expression of a launch as written (first argument or kernel=)."""
    if node.args:
        return ast.unparse(node.args[0])
    for keyword in node.keywords:
        if keyword.arg == "kernel":
            return ast.unparse(keyword.value)
    return "?"


def _count(value: ast.expr) -> int | None:
    """Return the length of a literal list or tuple, None for anything else."""
    if not isinstance(value, (ast.List, ast.Tuple)):
        return None
    if any(isinstance(element, ast.Starred) for element in value.elts):
        return None
    return len(value.elts)


def _passed(node: ast.Call) -> int | None:
    """Return the number of inputs plus outputs a launch passes, None if not countable."""
    # wp.launch(kernel, dim, inputs, outputs, ...): inputs and outputs by position or keyword
    values = list(node.args[2:4])
    values += [kw.value for kw in node.keywords if kw.arg in ("inputs", "outputs")]
    total = 0
    for value in values:
        count = _count(value)
        if count is None:
            return None
        total += count
    return total


def _launch_sites() -> list[LaunchSite]:
    """Return every ``wp.launch`` call of the package, in path and line order."""
    sites = []
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        relative = path.relative_to(PACKAGE_DIR.parent)
        parts = relative.with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _is_wp_launch(node):
                sites.append(
                    LaunchSite(
                        module=module,
                        path=relative.as_posix(),
                        line=node.lineno,
                        kernel=_kernel_name(node),
                        passed=_passed(node),
                    )
                )
    return sorted(sites, key=lambda site: (site.path, site.line))


def _kernel_parameters(site: LaunchSite) -> int | None:
    """Return the parameter count of the kernel a site launches, None if it is not found."""
    target: object = importlib.import_module(site.module)
    for name in site.kernel.split("."):
        target = getattr(target, name, None)
    if not isinstance(target, wp.Kernel):
        return None
    return len(target.adj.args)


def test_every_launch_passes_as_many_arguments_as_its_kernel_takes() -> None:
    """Each launch site passes exactly the kernel's parameter count."""
    sites = _launch_sites()
    assert sites, f"no wp.launch call found under {PACKAGE_DIR}"
    problems = []
    for site in sites:
        expected = _kernel_parameters(site)
        if expected is None:
            problems.append(f"{site}: the kernel is not a Warp kernel of its module")
        elif site.passed is None:
            problems.append(f"{site}: inputs / outputs are not lists written out in the call")
        elif site.passed != expected:
            problems.append(f"{site}: passes {site.passed} arguments, the kernel takes {expected}")
    checked = "\n".join(f"  {site}" for site in sites)
    assert not problems, (
        "wp.launch sites that do not match their kernel:\n"
        + "\n".join(f"  {problem}" for problem in problems)
        + f"\nsites checked:\n{checked}"
    )
