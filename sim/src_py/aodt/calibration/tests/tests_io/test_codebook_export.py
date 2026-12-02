# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for seam-side RU codebook assembly.

These cover ``aodt.calibration.export.codebook_export``, which reads the
trained result directly.
"""
# pylint: disable=redefined-outer-name

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
import pytest  # pyright: ignore[reportMissingImports]
import torch  # pyright: ignore[reportMissingImports]

from aodt.calibration.export import codebook_export as codebook_export_module
from aodt.calibration.export.codebook_export import assemble_calibrated_codebooks

if TYPE_CHECKING:
    from aodt.calibration.export.calibrated_export import CalibrationResultProtocol
    from aodt.calibration.beamforming_utils import _CalculateWeightsFn


@pytest.fixture
def facade() -> SimpleNamespace:
    """Return a result-only fixture for codebook export tests."""
    return SimpleNamespace()


class TestCodebookAssembly:
    """Verify codebook assembly reads the trained model state."""

    def test_shared_codebook_exports_single_ru_codebook(
        self,
        facade: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Shared-codebook mode exports one record instead of one per RU."""
        monkeypatch.setattr(
            codebook_export_module,
            "beamforming_shared_codebook",
            lambda: True,
        )

        facade.active_groups = ("ru_beams",)
        panel_record = SimpleNamespace()
        for attr_name, attr_value in (
            ("num_loc_antenna_horz", 1),
            ("num_loc_antenna_vert", 2),
            ("dual_polarized", False),
            ("antenna_spacing_horz", 0.5),
            ("antenna_spacing_vert", 0.5),
            ("reference_freq", 3.5e9),
            ("antenna_pattern_indices", [1]),
            ("antenna_roll_angle_first_polz", 0.0),
            ("antenna_roll_angle_second_polz", 0.0),
        ):
            setattr(panel_record, attr_name, attr_value)
        facade.codebook = SimpleNamespace(panels={0: panel_record})

        # Distinct (roll, tilt, azimuth) per beam: an all-zero fixture makes
        # every beam identical and trips the codebook's duplicate-beam guard.
        ru_angles = torch.tensor(
            [
                [[0.0, 0.0, 0.0], [0.0, 0.3, 0.3]],
                [[0.0, 0.0, 0.0], [0.0, 0.3, 0.3]],
            ],
            dtype=torch.float64,
        )
        facade.radio = SimpleNamespace(
            ru_ids=[7, 8], ru_panel_ids=[0, 0], ru_angles=ru_angles
        )
        facade.codebook.effective_beam_weights = None
        facade.codebook.effective_beam_alive_mask = None

        def _fake_weights(**kwargs: float | int) -> npt.NDArray[np.complex128]:
            ny = int(kwargs["ny"])
            nz = int(kwargs["nz"])
            return np.ones(ny * nz, dtype=np.complex128)

        codebooks = assemble_calibrated_codebooks(
            cast("CalibrationResultProtocol", facade),
            calculate_weights_fn=cast("_CalculateWeightsFn", _fake_weights),
        )

        assert list(codebooks) == [7]
        assert codebooks[7].beams

    def test_codebook_export_requires_ru_ids_attribute(self) -> None:
        """Codebook assembly requires ``result.radio.ru_ids`` (batch order).

        ``_codebook_export_ru_items`` reads ``active_groups`` then
        ``radio.ru_ids`` before touching anything else on the result, so a
        fixture whose radio block is empty isolates this one attribute: the
        ``AttributeError`` cannot come from any other missing field,
        because nothing else is read first.
        """
        facade = SimpleNamespace(active_groups=("ru_beams",), radio=SimpleNamespace())

        with pytest.raises(AttributeError, match="ru_ids"):
            assemble_calibrated_codebooks(cast("CalibrationResultProtocol", facade))


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
