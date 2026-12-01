# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks on the cal.measurements entries as written in the YAML."""

from pathlib import Path

from aodt.calibration.adapters.measurement_entries import (
    gpx_time_order_errors,
    measurement_entry_errors,
    node_id_errors,
    scene_input_files,
)
from aodt.calibration.models import MeasurementLink
from aodt.fetcher.sim_config_parser import AddNode, GPXConfig, SimConfigContainer

_UE1_GPX = {1: GPXConfig(src="gpx/route.gpx", use_pathfinding=False)}


class TestMeasurementEntryErrors:
    """Checks on the cal.measurements entries, before any download."""

    def test_shared_file_name_fails(self) -> None:
        """Two keys ending in the same file name would overwrite each other."""
        errors = measurement_entry_errors(
            [
                MeasurementLink(ru_id=1, ue_id=1, measurement_file="a/meas.csv"),
                MeasurementLink(ru_id=2, ue_id=1, measurement_file="b/meas.csv"),
                MeasurementLink(ru_id=3, ue_id=1, measurement_file="b/other.csv"),
            ],
            [1, 2, 3],
            _UE1_GPX,
        )
        assert errors == [
            "[DUPLICATE_FILENAME] 'meas.csv' is used by RU=1 UE=1 'a/meas.csv', "
            "RU=2 UE=1 'b/meas.csv'; measurement files are downloaded into one "
            "folder, give each a unique name"
        ]

    def test_unique_file_names_pass(self) -> None:
        """Distinct file names raise nothing."""
        assert not measurement_entry_errors(
            [
                MeasurementLink(ru_id=1, ue_id=1, measurement_file="a/ru1.csv"),
                MeasurementLink(ru_id=2, ue_id=1, measurement_file="a/ru2.csv"),
            ],
            [1, 2],
            _UE1_GPX,
        )

    def test_link_listed_twice_fails(self) -> None:
        """Two files for one RU/UE link would both enter the loss."""
        errors = measurement_entry_errors(
            [
                MeasurementLink(ru_id=1, ue_id=1, measurement_file="a/ru1.csv"),
                MeasurementLink(ru_id=1, ue_id=1, measurement_file="b/ru1_again.csv"),
                MeasurementLink(ru_id=2, ue_id=1, measurement_file="a/ru2.csv"),
            ],
            [1, 2],
            _UE1_GPX,
        )
        assert errors == [
            "[DUPLICATE_PAIR] RU=1 UE=1 is listed 2 times: "
            "['a/ru1.csv', 'b/ru1_again.csv']; one file per link"
        ]

    def test_gpx_files_sharing_a_file_name_fail(self) -> None:
        """Measured UEs whose different GPX keys share a file name stop the run."""
        errors = measurement_entry_errors(
            [
                MeasurementLink(ru_id=1, ue_id=u, measurement_file=f"m/ru1_ue{u}.csv")
                for u in (1, 2, 3, 4)
            ],
            [1],
            {
                1: GPXConfig(src="a/route.gpx", use_pathfinding=False),
                2: GPXConfig(src="b/route.gpx", use_pathfinding=False),
                3: GPXConfig(src="c/third.gpx", use_pathfinding=False),
                4: GPXConfig(src="c/fourth.gpx", use_pathfinding=False),
            },
        )
        assert errors == [
            "[DUPLICATE_FILENAME] 'route.gpx' is used by UE=1 'a/route.gpx', "
            "UE=2 'b/route.gpx'; GPX files are downloaded into one folder, give "
            "each a unique name"
        ]

    def test_ues_sharing_a_gpx_file_fail(self) -> None:
        """Any two UEs of the scene on one GPX file stop the run, measured or not."""
        errors = measurement_entry_errors(
            [
                MeasurementLink(ru_id=1, ue_id=u, measurement_file=f"m/ru1_ue{u}.csv")
                for u in range(1, 6)
            ],
            [1],
            {
                1: GPXConfig(src="g/shared.gpx", use_pathfinding=False),
                2: GPXConfig(src="g/shared.gpx", use_pathfinding=False),
                3: GPXConfig(src="g/own.gpx", use_pathfinding=False),
                4: GPXConfig(src="g/pair.gpx", use_pathfinding=False),
                5: GPXConfig(src="g/pair.gpx", use_pathfinding=False),
            },
        )
        suffix = (
            "; the mobility model splits one GPX across the UEs that share it, "
            "so calibration needs one GPX file per UE"
        )
        assert errors == [
            "[SHARED_GPX] UEs [1, 2] share 'g/shared.gpx'" + suffix,
            "[SHARED_GPX] UEs [4, 5] share 'g/pair.gpx'" + suffix,
        ]

    def test_measured_ue_without_gpx_src_is_static(self) -> None:
        """A measured UE without gpx.src is [STATIC_UE], not [GPX_PATHFINDING]."""
        errors = measurement_entry_errors(
            [MeasurementLink(ru_id=1, ue_id=1, measurement_file="m/ru1_ue1.csv")],
            [1],
            {1: GPXConfig()},
        )
        assert errors == [
            "[STATIC_UE] UE=1 has no GPX trajectory; calibration requires a GPX "
            "route for every measured UE"
        ]

    def test_gpx_pathfinding_must_be_off(self) -> None:
        """A measured UE whose GPX has pathfinding on stops the run."""
        errors = measurement_entry_errors(
            [
                MeasurementLink(ru_id=1, ue_id=1, measurement_file="a/ru1_ue1.csv"),
                MeasurementLink(ru_id=1, ue_id=2, measurement_file="a/ru1_ue2.csv"),
                MeasurementLink(ru_id=1, ue_id=3, measurement_file="a/ru1_ue3.csv"),
            ],
            [1],
            {
                1: GPXConfig(src="gpx/r1.gpx", use_pathfinding=True),
                2: GPXConfig(src="gpx/r2.gpx", use_pathfinding=False),
                3: GPXConfig(src="gpx/r3.gpx", use_pathfinding=True),
            },
        )
        assert errors == [
            "[GPX_PATHFINDING] UE=1: calibration requires gpx.use_pathfinding: false",
            "[GPX_PATHFINDING] UE=3: calibration requires gpx.use_pathfinding: false",
        ]

    def test_pair_not_in_scene_fails(self) -> None:
        """An entry naming an RU or UE absent from sim.RUs / sim.UEs stops the run."""
        errors = measurement_entry_errors(
            [
                MeasurementLink(ru_id=1, ue_id=1, measurement_file="a/ru1.csv"),
                MeasurementLink(ru_id=9, ue_id=1, measurement_file="a/ru9.csv"),
                MeasurementLink(ru_id=8, ue_id=5, measurement_file="a/ru8.csv"),
                MeasurementLink(ru_id=2, ue_id=1, measurement_file="a/ru2.csv"),
            ],
            [2, 1],
            _UE1_GPX,
        )
        assert errors == [
            "[UNKNOWN_PAIR] RU=9 UE=1 file='ru9.csv': RU 9 is not in sim.RUs "
            "(ids [1, 2])",
            "[UNKNOWN_PAIR] RU=8 UE=5 file='ru8.csv': RU 8 is not in sim.RUs "
            "(ids [1, 2]), UE 5 is not in sim.UEs (ids [1])",
        ]

    def test_every_ue_and_ru_must_be_measured(self) -> None:
        """Scene UEs and RUs without a cal.measurements entry stop the run."""
        errors = measurement_entry_errors(
            [MeasurementLink(ru_id=1, ue_id=1, measurement_file="m/ru1_ue1.csv")],
            [1, 2, 3],
            {
                1: GPXConfig(src="g/u1.gpx", use_pathfinding=False),
                2: GPXConfig(src="g/u2.gpx", use_pathfinding=False),
            },
        )
        assert errors == [
            "[UNMEASURED_UE] UEs [2] have no cal.measurements entry; calibration "
            "needs every UE measured",
            "[UNMEASURED_RU] RUs [2, 3] have no cal.measurements entry; calibration "
            "needs every RU measured",
        ]


class TestOutputOverlap:
    """cal.output.folder_key must stay apart from every input folder."""

    _LINKS = [MeasurementLink(ru_id=1, ue_id=1, measurement_file="/camp/meas/ru1.csv")]

    def _errors(self, output: str, codebook: str = "") -> list[str]:
        return measurement_entry_errors(
            self._LINKS,
            [1],
            _UE1_GPX,
            output_folder_key=output,
            codebook_path=codebook,
        )

    def test_equal_inside_and_parent_fail(self) -> None:
        """Equal, inside and parent of an input folder all stop the run."""
        for output in ("camp/meas/", "/camp/meas/run1", "camp", "gpx"):
            errors = self._errors(output)
            assert len(errors) == 1, output
            assert errors[0].startswith("[OUTPUT_OVERLAP]")
        errors = self._errors("cb/out", codebook="cb/book.csv")
        assert len(errors) == 1 and "codebook 'cb/book.csv'" in errors[0]

    def test_sibling_folders_pass(self) -> None:
        """A folder that only shares a name prefix does not overlap."""
        assert not self._errors("camp/meas_out")
        assert not self._errors("runs/cal", codebook="cb/book.csv")

    def test_s3_uris_fail(self) -> None:
        """An s3:// URI as an input path or output folder stops the run."""
        errors = measurement_entry_errors(
            [MeasurementLink(ru_id=1, ue_id=1, measurement_file="S3://b/m/ru1.csv")],
            [1],
            {1: GPXConfig(src="s3://b/g/u1.gpx", use_pathfinding=False)},
            output_folder_key="s3://b/out",
            codebook_path="s3://b/cb/book.csv",
        )
        scheme = [e for e in errors if e.startswith("[S3_SCHEME]")]
        assert scheme == [
            f"[S3_SCHEME] '{value}': write the key without s3:// and the " "bucket name"
            for value in (
                "S3://b/m/ru1.csv",
                "s3://b/g/u1.gpx",
                "s3://b/cb/book.csv",
                "s3://b/out",
            )
        ]

    def test_output_in_another_bucket_passes(self) -> None:
        """An output published to another bucket cannot overlap the inputs."""
        for output_bucket, overlaps in (("out", False), ("in", True), (None, True)):
            errors = measurement_entry_errors(
                self._LINKS,
                [1],
                _UE1_GPX,
                output_folder_key="camp/meas",
                input_bucket="in",
                output_bucket=output_bucket,
            )
            assert bool(errors) == overlaps, output_bucket

    def test_scene_input_inside_output_fails(self) -> None:
        """A scene input the publish would delete stops the run.

        A calibrated YAML fed back names its calibrated materials under the
        previous cal.output.folder_key; the map sits in its sim/ folder.
        """
        cfg = SimConfigContainer()
        cfg.sim.Materials.calibration.assignment = [
            "runs/cal/Calibrated/Assets/Materials/association.json"
        ]
        cfg.gis.scene.scene_url = "maps/tokyo/"
        files = scene_input_files(cfg)
        assert (
            "gis.scene.scene_url map",
            "maps/tokyo/sim/master.usd",
        ) in files
        for output in ("runs/cal", "maps"):
            errors = measurement_entry_errors(
                self._LINKS,
                [1],
                _UE1_GPX,
                output_folder_key=output,
                scene_files=files,
            )
            assert len(errors) == 1, output
            assert errors[0].startswith("[OUTPUT_OVERLAP]")
        assert not measurement_entry_errors(
            self._LINKS,
            [1],
            _UE1_GPX,
            output_folder_key="maps/tokyo/out",
            scene_files=files,
        )


def test_repeated_node_ids_fail() -> None:
    """Two sim.UEs.add entries with one id stop the run; distinct ids pass."""
    cfg = SimConfigContainer()
    cfg.sim.RUs.add = [AddNode(id=1), AddNode(id=2)]
    cfg.sim.UEs.add = [AddNode(id=3), AddNode(id=3), AddNode(id=4)]
    assert node_id_errors(cfg) == [
        "[DUPLICATE_ID] sim.UEs.add lists id(s) [3] more than once; give each "
        "entry its own id"
    ]
    cfg.sim.UEs.add = [AddNode(id=3), AddNode(id=4)]
    assert not node_id_errors(cfg)


def _gpx(path: Path, times: list[str]) -> str:
    """Write a one-segment GPX route with the given point timestamps."""
    points = "".join(
        f'<trkpt lat="35.0" lon="139.{i}">'
        + (f"<time>{t}</time>" if t else "")
        + "</trkpt>"
        for i, t in enumerate(times)
    )
    path.write_text(
        '<?xml version="1.0"?><gpx version="1.1" creator="t" '
        'xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
        f"{points}</trkseg></trk></gpx>",
        encoding="utf-8",
    )
    return str(path)


def test_gpx_timestamps_must_strictly_increase(tmp_path: Path) -> None:
    """Reversed or repeated timestamps stop the run; untimed routes pass."""
    t = [f"2026-01-01T00:00:0{s}Z" for s in range(4)]
    routes = {
        1: _gpx(tmp_path / "ok.gpx", t),
        2: _gpx(tmp_path / "back.gpx", [t[0], t[2], t[1], t[3]]),
        3: _gpx(tmp_path / "same.gpx", [t[0], t[1], t[1], t[2]]),
        4: _gpx(tmp_path / "untimed.gpx", ["", "", "", ""]),
    }
    errors = gpx_time_order_errors(routes)
    assert errors == [
        "[GPX_TIME_ORDER] UE=2 'back.gpx': trackpoint 2 time "
        "2026-01-01T00:00:01+00:00 is not after trackpoint 1 time "
        "2026-01-01T00:00:02+00:00; GPX timestamps must strictly increase",
        "[GPX_TIME_ORDER] UE=3 'same.gpx': trackpoint 2 time "
        "2026-01-01T00:00:01+00:00 is not after trackpoint 1 time "
        "2026-01-01T00:00:01+00:00; GPX timestamps must strictly increase",
    ]
