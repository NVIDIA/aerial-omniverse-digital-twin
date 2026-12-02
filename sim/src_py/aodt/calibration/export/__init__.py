# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seam-owned assembly and writing of the calibrated output bundle.

The calibration core ends at trained state: it returns a ``CalibrationResult``
(status, loss, calibrated-state views) and carries no output vocabulary — no
records, no writers, no files, no paths. Everything that turns that result into
the ``Calibrated/`` bundle asim_em publishes lives here:

- ``calibrated_export`` — final simulation prims built from ``CalibrationResult``,
- ``codebook_export`` — per-RU beamforming codebook generation,
- ``output_records`` — assembly of the ``CalibrationOutputs`` record set,
- ``output_writer`` — rendering those records into the staging tree,
- ``output_paths`` — the bundle layout (leaf module, no adapter imports).

The asim_em-type translation these modules delegate to (fetcher prims, GPX,
material JSON, codebook CSV) stays in ``aodt.calibration.adapters``. Nothing is
re-exported here on purpose: ``output_paths`` is imported by adapters that
``output_writer`` in turn imports, so a package-level re-export would close an
import cycle. Import the modules directly.
"""
