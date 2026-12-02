# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare regenerated car records against the reference export, outside ingestion.

Run inside the worktree runtime:
python src_py/aodt/calibration/tests/check_scatterer_reference.py calibration.yaml
"""

import io
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Sequence

import boto3
import numpy as np
import pyarrow.parquet as pq
import yaml

from aodt.mobility import ScattererVec  # type: ignore[attr-defined]
from aodt.emsolver import ScattererInfo  # type: ignore[attr-defined]
from aodt.calibration.adapters import scatterers as adapter
from aodt.calibration.adapters.config import to_cal_timeline, to_time_axis
from aodt.sim.sim_headless import fetch_sim_context_from_configs


def main() -> None:
    """Compare regenerated poses with the immutable simulation export."""
    source = Path(sys.argv[1]).read_text(encoding="utf-8")
    cfg = yaml.safe_load(source)
    soc, status = fetch_sim_context_from_configs(source)
    assert status == 0 and soc is not None, "context construction failed"
    s3cfg = cfg["db"]["s3_config"]
    client = boto3.client(
        "s3",
        endpoint_url=s3cfg["endpoint_url"],
        aws_access_key_id=s3cfg["access_key"],
        aws_secret_access_key=s3cfg["secret_key"],
    )
    data = client.get_object(
        Bucket=s3cfg["bucket"],
        Key=cfg["db"]["sim_id"] + "/scatterers/data/scatterers.parquet",
    )["Body"].read()
    expected = sorted(
        pq.read_table(io.BytesIO(data)).to_pylist(), key=lambda row: row["ID"]
    )
    # Exported JSON rows contain heterogeneous native values.
    captured: list[dict[str, Any]] = []  # type: ignore[explicit-any]
    original = adapter.scatterer_steps

    def capture(
        scatterers: ScattererVec, time_indices: Sequence[int], meters_per_unit: float
    ) -> list[list[ScattererInfo]]:
        scale = 1.0 / meters_per_unit
        for car in scatterers:

            def vectors(  # type: ignore[no-untyped-def]
                attr: str, car=car
            ) -> list[list[dict[str, float]]]:
                return [
                    [
                        {
                            "1": getattr(sample, attr).x,
                            "2": getattr(sample, attr).y,
                            "3": getattr(sample, attr).z,
                        }
                        for sample in batch
                    ]
                    for batch in car.batch_samples
                ]

            captured.append(
                {
                    "ID": car.scatterer_id,
                    "is_indoor_mobility": car.is_indoor_mobility,
                    "is_3d": car.is_3d,
                    "is_manual": car.is_manual,
                    "batch_indices": list(car.batch_indices()),
                    "route_positions": vectors("point"),
                    "route_orientations": vectors("orientation"),
                    "route_speeds": [
                        [float(np.float32(s.speed_mps / scale)) for s in batch]
                        for batch in car.batch_samples
                    ],
                    "route_times": [
                        [s.time for s in batch] for batch in car.batch_samples
                    ],
                }
            )
        return original(scatterers, time_indices, meters_per_unit)

    adapter.scatterer_steps = capture
    try:
        assert soc.cal_config is not None, "cal_config missing from parsed context"
        # Route lengths of the measured UEs, as the calibration path passes
        # them: a missing cal.timeline.end resolves to the shortest route.
        measured = {int(m.ue_id) for m in soc.cal_config.measurements}
        route_samples = [
            len(user.flattened_samples)
            for user in soc.mobility_state.mobility_users
            if int(user.user_id) in measured
        ]
        time_axis = to_time_axis(
            to_cal_timeline(soc.cal_config.timeline), route_samples
        )
        steps = adapter.build_scatterer_steps(soc, time_axis)
    finally:
        adapter.scatterer_steps = original
    captured.sort(key=lambda row: row["ID"])
    assert captured and expected, "empty comparison is not proof"
    fields = {
        key: [r[key] for r in captured] == [r[key] for r in expected]
        for key in expected[0]
    }
    report = {
        "reference": cfg["db"]["sim_id"],
        "generated_count": len(captured),
        "reference_count": len(expected),
        "trace_steps": len(steps),
        "generated_ids": [r["ID"] for r in captured],
        "reference_ids": [r["ID"] for r in expected],
        "exact_fields": fields,
        "exact_equal": captured == expected,
    }
    run_dir = Path(tempfile.mkdtemp(prefix="cal-car-"))
    (run_dir / "alignment.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (run_dir / "generated.json").write_text(json.dumps(captured), encoding="utf-8")
    (run_dir / "reference.json").write_text(json.dumps(expected), encoding="utf-8")
    print(f"Debug output written to {run_dir}", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    assert report["exact_equal"], "regenerated scatterers differ from reference"


if __name__ == "__main__":
    main()
