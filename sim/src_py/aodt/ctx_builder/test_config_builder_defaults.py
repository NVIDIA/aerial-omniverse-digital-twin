# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-checks of the ray tracing defaults the client hands the solver.

Two sides declare defaults and neither has ever been read against the
other: the solver header declares a member initialiser per field, the
python binding builds its argument list from a default-constructed object,
and the client then overrides some of them.  A field that drifts on one
side alone changes the program every run of the product executes without
anyone asking for it, so both steps are checked here field by field:

1. the object python builds carries exactly what the header declares, and
   the two sides know the same set of field names;
2. the configuration the client builds from a scenario that names nothing
   differs from the solver defaults on ONE enumerated list of fields, with
   the value each of them takes written out.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

from aodt.fetcher.scenario_prim import ScenarioPrim
from aodt.ctx_builder.configs_builder import _get_rt_config
from aodt.utils.return_wrapper import Success
from aodt.emsolver import RTConfig  # type: ignore[attr-defined]

# The fields the client sets away from the solver default, and the value it
# sets them to, when the scenario names none of them.  This is the whole
# difference between the shipped product configuration and a plain solver
# configuration; anything else drifting counts as a change of the program.
CLIENT_OVERRIDES: Dict[str, object] = {
    "fast_mode": True,
    "max_num_bounces": 5,
    "max_num_paths_per_ant_pair": 1000,
    "num_rays_in_thousands": 500,
    "rx_sphere_radius_cm": 200.0,
    "write_cir_angles": False,
}

_ZERO_BY_TYPE: Dict[str, object] = {
    "bool": False,
    "int": 0,
    "float": 0.0,
    "size_t": 0,
}

_MEMBER = re.compile(
    r"^  (?:const\s+)?([A-Za-z_][\w:]*)\s+([a-z_]\w*)\s*\{([^}]*)\};\s*$", re.M
)


def _find_header() -> Optional[Path]:
    """Return the solver API header in the source tree, or None.

    The installed layout ships the python package without the C++ sources,
    so a run from a wheel has nothing to read and the checks that need the
    header are skipped there.
    """
    for parent in Path(__file__).resolve().parents:
        for tail in ("emsolver/api", "sim/emsolver/api"):
            candidate = parent / tail / "aerial_emsolver_api.h"
            if candidate.is_file():
                return candidate
    return None


def _named_integers(text: str) -> Dict[str, int]:
    """Return the integer constants the header declares, by name."""
    named: Dict[str, int] = {}
    for name, value in re.findall(r"^#define\s+([A-Z_0-9]+)\s+(\d+)", text, re.M):
        named[name] = int(value)
    for name, value in re.findall(r"constexpr\s+\w+\s+([A-Z_0-9]+)\s*=\s*(\d+)", text):
        named[name] = int(value)
    return named


def _header_members(text: str) -> List[Tuple[str, str, str]]:
    """Return (type, name, initialiser) for every field of the config struct."""
    body = text[text.index("\nstruct RTConfig {") :]
    return [
        (typ, name, init.strip())
        for typ, name, init in _MEMBER.findall(body[: body.index("\n};")])
    ]


def _enum_member_name(initialiser: str) -> Optional[str]:
    """Return the python enum member name an enumerator initialiser names.

    The C++ enumerators are written in camel case and the binding exposes
    them in upper snake case, so `Scope::CommonSet` becomes `COMMON_SET`.
    An empty initialiser leaves the enumerator whose value is zero.
    """
    if not initialiser:
        return None
    last = initialiser.rsplit("::", maxsplit=1)[-1]
    return re.sub(r"(?<!^)(?=[A-Z])", "_", last).upper()


def _expected_value(typ: str, initialiser: str, named: Dict[str, int]) -> object:
    """Return the value a header member initialiser stands for."""
    if not initialiser:
        return _ZERO_BY_TYPE[typ]
    if typ == "bool":
        return initialiser == "true"
    if initialiser in named:
        return named[initialiser]
    if typ == "float":
        return float(initialiser.rstrip("f"))
    return int(initialiser)


def test_the_binding_defaults_are_the_solver_header_defaults() -> None:
    """A default-built configuration carries the header's own initialisers.

    The binding writes its argument list from a default-constructed object
    and lists 19 of the fields by hand; the rest survive only as member
    initialisers.  Either way the object python hands back must agree with
    the header on every field, and the two sides must know the same set of
    fields, so a field added to one and not the other is a failure here
    rather than a silent default in the field.
    """
    header = _find_header()
    if header is None:
        pytest.skip("the solver API header is not part of an installed package")
    text = header.read_text(encoding="utf-8")
    named = _named_integers(text)
    members = _header_members(text)
    config = RTConfig()

    assert {name for _, name, _ in members} == {
        name for name in dir(RTConfig) if not name.startswith("_")
    }

    mismatched: List[str] = []
    for typ, name, initialiser in members:
        value = getattr(config, name)
        member_name = _enum_member_name(initialiser)
        if typ.startswith("EM_") or "::" in typ:
            shown = str(value).rsplit(".", maxsplit=1)[-1]
            actual = shown.split(":", maxsplit=1)[0]
            ok = int(value) == 0 if member_name is None else actual == member_name
            wanted = "the zero enumerator" if member_name is None else member_name
        else:
            wanted = repr(_expected_value(typ, initialiser, named))
            ok = value == _expected_value(typ, initialiser, named)
        if not ok:
            mismatched.append(f"{name}: header says {wanted}, binding says {value!r}")
    assert not mismatched, "; ".join(mismatched)


def test_the_client_overrides_exactly_the_enumerated_defaults() -> None:
    """A scenario that names nothing moves exactly the enumerated fields.

    Every other field of the configuration the client hands the solver is
    the solver's own default, so the shipped program is the library's
    program plus this one list: fast mode, five interactions, a thousand
    paths per antenna pair, five hundred thousand rays, a two metre
    receiver sphere, and the angle buffers off because the simulation path
    never reads them.
    """
    result = _get_rt_config(ScenarioPrim())
    assert isinstance(result, Success)
    client = result.value
    defaults = RTConfig()

    differing = {
        name: getattr(client, name)
        for name in dir(RTConfig)
        if not name.startswith("_") and getattr(client, name) != getattr(defaults, name)
    }
    assert sorted(differing) == sorted(CLIENT_OVERRIDES)
    for name, expected in CLIENT_OVERRIDES.items():
        assert differing[name] == expected, name
        assert getattr(defaults, name) != expected, name
