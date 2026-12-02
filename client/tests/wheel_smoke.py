# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smoke-test an installed wheel with no worker, GPU, or repository assets.

Run with ``python -I /path/to/wheel_smoke.py`` after installing the wheel.
Analysis imports are rejected even if those optional packages are installed;
this checks import isolation, not the distribution's dependency metadata.
"""

import importlib.abc
import sys
import sysconfig
import tempfile
import warnings
from pathlib import Path


class _RejectAnalysisImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in {"duckdb", "pandas", "pyiceberg", "pyarrow"}:
            raise AssertionError(f"Core wheel smoke test imported {fullname}")


def main():
    """Exercise native bindings, config serialization, and default GIL fallback."""
    blocker = _RejectAnalysisImports()
    sys.meta_path.insert(0, blocker)
    try:
        with warnings.catch_warnings(record=True) as import_warnings:
            warnings.simplefilter("always")
            import aodt_client
            from aodt_client.config import S3Config, SimConfig, SimMode

        import yaml
        from omegaconf import OmegaConf

        assert callable(aodt_client.DigitalTwinClient)
        assert aodt_client.SlotIndex(2).value == 2

        assets = {
            "ru": "assets/gnb.json",
            "ue": "assets/ue.json",
            "materials": "assets/materials.json",
            "scatterers": "assets/car_small.json",
            "vegetation_materials": "assets/vegetation_materials.json",
            "vegetation_assets": "assets/street_tree.json",
            "scenario": "assets/scenario.json",
            "panels": "assets/panel.json",
        }
        with tempfile.TemporaryDirectory() as directory:
            asset_path = Path(directory) / "assets.yml"
            asset_path.write_text(yaml.safe_dump(assets), encoding="utf-8")
            config = SimConfig("wheel-smoke/scene", SimMode.EM, str(asset_path))
            config.set_s3_config(
                S3Config(
                    bucket="wheel-smoke",
                    provider="s3compatible",
                    endpoint_url="http://localhost:9002",
                )
            )
            config.set_simulation_id("wheel_smoke")
            config.set_timeline(slots_per_batch=2, realizations_per_slot=1)
            config_dict = config.to_dict()
            serialized = OmegaConf.to_yaml(OmegaConf.create(config_dict))
            restored = OmegaConf.to_container(OmegaConf.create(serialized))

        assert restored == config_dict
        assert restored["db"]["sim_id"] == "wheel_smoke"
        attributes = restored["sim"]["Scenario"]["update"][0]["attributes"]
        assert attributes["sim_slots_per_batch"] == 2

        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            # The bindings require the GIL; this checks fallback, not thread safety.
            assert sys._is_gil_enabled()
        for warning in import_warnings:
            print(f"Import warning: {warning.message}")
        print(f"Installed client wheel: OK ({sys.version.split()[0]})")
    finally:
        sys.meta_path.remove(blocker)


if __name__ == "__main__":
    main()
