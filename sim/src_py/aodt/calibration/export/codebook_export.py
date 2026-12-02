# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Post-training RU codebook assembly for calibrated-output export.

Seam-owned, called only by ``output_records.collect_calibration_outputs``.
Reads the core's ``CalibrationResult`` views; beam-weight math lives in
``aodt.calibration.beamforming_utils``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Sequence, cast

import numpy as np
import numpy.typing as npt
import torch

from aodt.calibration import beamforming_shared_codebook  # type: ignore[attr-defined]
from aodt.calibration.beamforming_utils import (
    calculate_beamforming_weights_legacy as calculate_beamforming_weights,
)
from aodt.calibration.beamforming_utils import (
    generate_ru_codebook as _generate_ru_codebook,
)
from aodt.calibration import Codebook  # type: ignore[attr-defined]

if TYPE_CHECKING:
    from aodt.emsolver import AntennaPanel  # type: ignore[attr-defined]
    from aodt.calibration.beamforming_utils import _CalculateWeightsFn
    from aodt.calibration.export.calibrated_export import (
        CalibrationResultProtocol,
    )

_EffectiveCodebookMaps = tuple[
    "dict[int, npt.NDArray[np.complex128]]",
    "dict[int, npt.NDArray[np.bool_]]",
    "dict[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]",
]


def _shared_codebook_enabled() -> bool:
    """Return whether one codebook is exported for all RUs."""
    return bool(beamforming_shared_codebook())


def assemble_calibrated_codebooks(
    result: "CalibrationResultProtocol",
    calculate_weights_fn: "_CalculateWeightsFn | None" = None,
    beam_ids: Optional[Sequence[int]] = None,
) -> dict[int, Codebook]:
    """Assemble the calibrated codebook record for every exporting RU."""
    if calculate_weights_fn is None:
        calculate_weights_fn = calculate_beamforming_weights
    ru_items = _codebook_export_ru_items(result)
    if not ru_items:
        return {}
    ru_angles = result.radio.ru_angles
    if ru_angles is None:
        raise ValueError("RU angle tensor unavailable on the result")
    effective_codebook_maps = _extract_effective_codebook_export_maps(result, ru_items)
    codebooks = _build_ru_codebooks(
        result,
        ru_items,
        ru_angles,
        effective_codebook_maps,
        calculate_weights_fn,
        beam_ids,
    )

    if codebooks:
        logging.debug(f" Assembled {len(codebooks)} RU codebook(s)")
    else:
        logging.warning(" No codebooks were assembled")

    return codebooks


def _codebook_export_ru_items(result: "CalibrationResultProtocol") -> list[int]:
    """Return RU ids (batch order) selected for codebook export."""
    active_groups = set(result.active_groups)
    if "ru_beams" not in active_groups:
        logging.debug(" ru_beams inactive; skipping codebook export")
        return []

    ru_ids = [int(i) for i in result.radio.ru_ids]
    if not ru_ids:
        logging.info(" No RUs to export")
        return []

    if _shared_codebook_enabled():
        ru_ids = ru_ids[:1]
        logging.debug(
            " shared_codebook enabled; exporting one shared codebook from "
            f"RU {ru_ids[0]}"
        )

    logging.debug(
        f" Exporting {len(ru_ids)} RU codebook(s)...",
    )

    return ru_ids


def _extract_effective_codebook_export_maps(
    result: "CalibrationResultProtocol",
    ru_items: list[int],
) -> _EffectiveCodebookMaps:
    """Return effective physical beam rows keyed by RU id.

    ``CalibrationResult`` carries these as plain per-RU-row tensors --
    ``effective_beam_weights``/``_alive_mask``/``_theta``/``_phi`` --
    populated when ``last_forward_used_effective_beamforming`` was true. No
    live-model call is needed; only the result snapshot is read.
    """
    effective_weights_map: dict[int, npt.NDArray[np.complex128]] = {}
    effective_alive_mask_map: dict[int, npt.NDArray[np.bool_]] = {}
    effective_beam_angles_map: dict[
        int,
        tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    ] = {}
    effective_weights = result.codebook.effective_beam_weights
    effective_alive_mask = result.codebook.effective_beam_alive_mask
    if effective_weights is None or effective_alive_mask is None:
        return (
            effective_weights_map,
            effective_alive_mask_map,
            effective_beam_angles_map,
        )
    effective_theta = result.codebook.effective_beam_theta
    effective_phi = result.codebook.effective_beam_phi
    ru_ids_ordered = list(result.radio.ru_ids)
    try:
        with torch.no_grad():
            for ru_id in ru_items:
                ru_list_idx = ru_ids_ordered.index(ru_id)
                effective_weights_map[ru_id] = cast(
                    npt.NDArray[np.complex128],
                    effective_weights[ru_list_idx].detach().cpu().numpy(),
                )
                effective_alive_mask_map[ru_id] = cast(
                    npt.NDArray[np.bool_],
                    effective_alive_mask[ru_list_idx].detach().cpu().numpy(),
                )
                if effective_theta is not None and effective_phi is not None:
                    effective_beam_angles_map[ru_id] = (
                        cast(
                            npt.NDArray[np.float64],
                            effective_theta[ru_list_idx].detach().cpu().numpy(),
                        ),
                        cast(
                            npt.NDArray[np.float64],
                            effective_phi[ru_list_idx].detach().cpu().numpy(),
                        ),
                    )
            logging.debug(
                "  Extracted effective physical beam rows for "
                f"{len(effective_weights_map)} RU(s)"
            )
    except (
        AttributeError,
        IndexError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as e:
        logging.error(
            f"  Failed to extract effective physical beam rows: {e}",
            exc_info=True,
        )
        raise

    return (
        effective_weights_map,
        effective_alive_mask_map,
        effective_beam_angles_map,
    )


def _build_ru_codebooks(
    result: "CalibrationResultProtocol",
    ru_items: list[int],
    ru_angles: torch.Tensor,
    effective_codebook_maps: _EffectiveCodebookMaps,
    calculate_weights_fn: "_CalculateWeightsFn",
    beam_ids: Optional[Sequence[int]] = None,
) -> dict[int, Codebook]:
    """Assemble the selected RU codebooks, keyed by RU id."""
    (
        effective_weights_map,
        effective_alive_mask_map,
        effective_beam_angles_map,
    ) = effective_codebook_maps
    ru_ids_ordered = list(result.radio.ru_ids)
    codebooks: dict[int, Codebook] = {}
    for ru_id in ru_items:
        ru_list_idx = ru_ids_ordered.index(ru_id)
        effective_weights_np = effective_weights_map.get(ru_id, None)
        effective_alive_mask_np = effective_alive_mask_map.get(ru_id, None)
        effective_beam_angles_np = effective_beam_angles_map.get(ru_id, None)

        codebook = generate_ru_codebook_record(
            result,
            ru_id,
            ru_list_idx,
            ru_angles,
            calculate_weights_fn=calculate_weights_fn,
            effective_weights_np=effective_weights_np,
            effective_alive_mask_np=effective_alive_mask_np,
            effective_beam_angles_np=effective_beam_angles_np,
            beam_ids=beam_ids,
        )
        if codebook is not None:
            codebooks[ru_id] = codebook

    return codebooks


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def generate_ru_codebook_record(
    result: "CalibrationResultProtocol",
    ru_id: int,
    ru_list_idx: int,
    ru_angles: torch.Tensor,
    calculate_weights_fn: "_CalculateWeightsFn | None" = None,
    effective_weights_np: npt.NDArray[np.complex128] | None = None,
    effective_alive_mask_np: npt.NDArray[np.bool_] | None = None,
    effective_beam_angles_np: (
        tuple[
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ]
        | None
    ) = None,
    beam_ids: Optional[Sequence[int]] = None,
) -> Codebook | None:
    """Assemble the codebook record for one RU.

    The effective_* arrays provide the exact effective physical beam
    rows/mask/angles; without them the weights are calculated from the
    calibrated directions.

    Returns the Codebook record, or None when no beams are exportable.
    """
    if calculate_weights_fn is None:
        calculate_weights_fn = calculate_beamforming_weights
    if ru_list_idx < 0 or ru_list_idx >= len(result.radio.ru_panel_ids):
        raise ValueError(
            f"ru_list_idx {ru_list_idx} out of range for "
            f"{len(result.radio.ru_panel_ids)} RU panel ids (RU {ru_id})"
        )
    panel_id = int(result.radio.ru_panel_ids[ru_list_idx])
    panel = cast("AntennaPanel", result.codebook.panels[panel_id])
    ru_angles_np = cast(npt.NDArray[np.float64], ru_angles.detach().cpu().numpy())

    return _generate_ru_codebook(
        ru_id=ru_id,
        panel=panel,
        ru_idx=ru_list_idx,
        ru_angles_np=ru_angles_np,
        calculate_weights_fn=calculate_weights_fn,
        beam_angles=None,
        effective_weights=effective_weights_np,
        effective_alive_mask=effective_alive_mask_np,
        effective_beam_angles=effective_beam_angles_np,
        beam_ids=beam_ids,
    )
