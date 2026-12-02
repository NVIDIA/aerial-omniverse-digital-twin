# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Writes GPX trajectories for calibrated UE routes.

Recombines calibration's learned tilt/azimuth with the input mobility
trajectory (positions, heading) that asim_em owns.
"""

import logging
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, TypeAlias
from xml.etree.ElementTree import Element, SubElement

import gpxpy
import gpxpy.gpx

from mobility_model.utils import CoordinateTransformer
from aodt.calibration.export.output_records import UETrajectoryAngles
from aodt.calibration.cal_records import CalibrationParams

#: Renders per-UE angle records into GPX and writes them into staging.
#: Returns written paths, or ``None`` if there's nothing to export.
GpxTrajectoryWriter: TypeAlias = Callable[
    [Dict[int, UETrajectoryAngles]], Optional[List[str]]
]

#: Staging layout the calibrated sim config points at; the same relative path
#: is stored in ``UEPrim.gpx_config.src``, so the two must agree.
_GPX_SUBDIR = ("Calibrated", "UE_gpx")


@dataclass
class GpxTrackDocument:
    """One rendered GPX document, internal to this module."""

    ue_id: int
    xml: str
    num_points: int


if TYPE_CHECKING:
    from aodt.mobility import (  # type: ignore[attr-defined]
        ReadOnlyUserVec,
        Sample,
        User,
    )

__all__ = ["build_gpx_trajectory_writer"]


def _wrap_pi(angle_rad: float) -> float:
    """Wrap an angle to the (-pi, pi] interval."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def _sample_heading_rad(sample: "Sample") -> float:
    """Heading of a mobility sample from its planar orientation vector."""
    orientation = getattr(sample, "orientation", None)
    if orientation is None:
        return 0.0
    x_val = float(getattr(orientation, "x", 0.0))
    y_val = float(getattr(orientation, "y", 0.0))
    if abs(x_val) < 1.0e-12 and abs(y_val) < 1.0e-12:
        return 0.0
    return math.atan2(y_val, x_val)


def _resolve_meters_per_unit(transformer: CoordinateTransformer) -> float:
    """Derive meters-per-unit for elevation from the transformer scale."""
    scale_factor = transformer.scale_factor
    if not scale_factor:
        logging.warning(
            "_generate_gpx: meters_per_unit unavailable; falling back to raw elevation",
        )
        return 1.0
    return 1.0 / float(scale_factor)


def _build_ue_track(
    user: "User",
    record: Optional[UETrajectoryAngles],
    transformer: CoordinateTransformer,
    meters_per_unit: float,
    input_times: Optional[List[datetime]] = None,
) -> Optional[GpxTrackDocument]:
    """Render one UE's GPX track by echoing its mobility trajectory.

    Per-point angles come from calibration where available (learned, then
    offset), else from the sample's own mechanical angles. ``input_times``,
    one per sample, are the input GPX timestamps and are written as each
    point's time, so the route keeps its input speeds.
    """
    samples = getattr(
        user,
        "flattened_samples",
        None,
    )
    if not samples:
        logging.debug(
            f"UE {user.user_id}: no flattened_samples, skipping",
        )
        return None

    learned_tilt_rad = record.learned_tilt_rad if record is not None else None
    learned_azimuth_rad = record.learned_azimuth_rad if record is not None else None
    offset_tilt_rad = record.offset_tilt_rad if record is not None else {}
    offset_azimuth_rad = record.offset_azimuth_rad if record is not None else {}
    estimated_indices = record.estimated_indices if record is not None else None

    if learned_tilt_rad is not None:
        logging.debug(f"UE {user.user_id} GPX angle source: learned angles available")
    elif offset_tilt_rad:
        logging.debug(
            f"UE {user.user_id} GPX angle source: rot_angle_per_time available"
        )
    else:
        logging.debug(
            f"UE {user.user_id} GPX angle source: no learned angles or "
            "rot_angle_per_time available"
        )

    gpx_obj = gpxpy.gpx.GPX()
    gpx_obj.name = f"UE {user.user_id} Trajectory"
    track = gpxpy.gpx.GPXTrack()
    track.name = f"UE_{user.user_id}_Route"
    gpx_obj.tracks.append(track)
    segment = gpxpy.gpx.GPXTrackSegment()
    track.segments.append(segment)

    if input_times is not None and len(input_times) != len(samples):
        logging.warning(
            f"UE {user.user_id}: {len(input_times)} input GPX timestamps for "
            f"{len(samples)} samples, the calibrated GPX carries no times"
        )
        input_times = None

    valid_pts = 0
    learned_count = 0
    offset_count = 0
    sample_attr_count = 0
    for t_idx, sample in enumerate(samples):
        pt = sample.point
        geo_lat, geo_lon = transformer.ov2geo(pt.x, pt.y)
        track_point = gpxpy.gpx.GPXTrackPoint(
            latitude=geo_lat,
            longitude=geo_lon,
            elevation=pt.z * meters_per_unit,
            time=input_times[t_idx] if input_times is not None else None,
        )

        is_estimated = estimated_indices is None or t_idx in estimated_indices

        # Absolute time-domain alignment: record row = raw time id.
        angle_idx = t_idx

        if (
            is_estimated
            and learned_tilt_rad is not None
            and learned_azimuth_rad is not None
            and angle_idx < len(learned_tilt_rad)
        ):
            # The forward composed this sample as the input GPX angle plus the
            # learned value (the trajectory base carries the input prim tilt,
            # the input GPX tilt and the azimuth), and the exported prim tilt
            # is the input, so the whole learned correction is written on top
            # of the input extension: a GPX that already carried angles keeps
            # them and prim plus GPX reads back as the forward.
            tilt_deg = math.degrees(learned_tilt_rad[angle_idx]) + float(
                getattr(sample, "mech_tilt_deg", 0.0)
            )
            azi_deg = math.degrees(
                learned_azimuth_rad[angle_idx]
                + float(getattr(sample, "azimuth_offset_rad", 0.0))
            )
            learned_count += 1
        elif is_estimated and t_idx in offset_tilt_rad:
            # rot_angle_per_time is the forward base: its tilt already holds
            # the prim tilt and the route elevation, which the GPX ue_tilt
            # does not carry, and the sample heading already holds the input
            # GPX azimuth. Write absolute GPX angles like the learned branch:
            # the input tilt, and the azimuth correction on top of the input
            # azimuth, so this GPX re-read as input is its own base.
            tilt_deg = float(getattr(sample, "mech_tilt_deg", 0.0))
            azi_deg = math.degrees(
                _wrap_pi(offset_azimuth_rad[t_idx] - _sample_heading_rad(sample))
                + float(getattr(sample, "azimuth_offset_rad", 0.0))
            )
            offset_count += 1
        else:
            tilt_deg = getattr(sample, "mech_tilt_deg", 0.0)
            azi_deg = math.degrees(getattr(sample, "azimuth_offset_rad", 0.0))
            sample_attr_count += 1

        angles_elem = Element("angles")
        tilt_elem = SubElement(
            angles_elem,
            "ue_tilt",
        )
        tilt_elem.text = f"{tilt_deg:.6f}"
        azi_elem = SubElement(
            angles_elem,
            "ue_azimuth",
        )
        azi_elem.text = f"{azi_deg:.6f}"
        track_point.extensions.append(
            angles_elem,
        )

        segment.points.append(track_point)
        valid_pts += 1

    logging.debug(
        f"UE {user.user_id} GPX angle sources: learned={learned_count}, "
        f"rot_angle_per_time={offset_count}, sample_attrs={sample_attr_count}"
    )

    if valid_pts == 0:
        return None

    xml = gpx_obj.to_xml()
    xml = (
        xml.replace(
            "<ns0:",
            "<",
        )
        .replace(
            "</ns0:",
            "</",
        )
        .replace(
            "xmlns:ns0=",
            "xmlns=",
        )
    )
    return GpxTrackDocument(
        ue_id=int(user.user_id),
        xml=xml,
        num_points=valid_pts,
    )


def _persist_documents(
    documents: List[GpxTrackDocument],
    staging_dir: str,
) -> List[str]:
    """Write rendered documents into the calibrated staging tree.

    Args:
        documents: Rendered per-UE GPX documents.
        staging_dir: Run staging root the core created for S3 upload.

    Returns:
        Absolute paths written, in document order.
    """
    gpx_dir = Path(staging_dir).joinpath(*_GPX_SUBDIR)
    gpx_dir.mkdir(parents=True, exist_ok=True)

    written: List[str] = []
    for document in documents:
        out_file = gpx_dir / f"ue_{document.ue_id}_trajectory.gpx"
        out_file.write_text(document.xml, encoding="utf-8")
        written.append(str(out_file))
        logging.info(
            f"  UE {document.ue_id}: {document.num_points} waypoints"
            f" -> {out_file.name}",
        )

    logging.info(f"Exported {len(written)} GPX file(s) to {gpx_dir}")
    logging.info("=" * 60)
    return written


def build_gpx_trajectory_writer(
    mobility_users: Optional["ReadOnlyUserVec"],
    transformer: Optional[CoordinateTransformer],
    calib_params: CalibrationParams,
    ue_gpx_times: Optional[Dict[int, List[datetime]]] = None,
) -> GpxTrajectoryWriter:
    """Build the GPX writer callable carried on ``CalibrationParams``.

    Writes calibration's per-UE angles into GPX, and each UE's input GPX
    timestamps from ``ue_gpx_times`` when it has them. Returns ``None`` with
    no mobility users or no transformer.
    """

    def _write(
        angle_records: Dict[int, UETrajectoryAngles],
    ) -> Optional[List[str]]:
        if not mobility_users:
            return None

        if transformer is None:
            logging.warning(
                "_generate_gpx: no georef available (no scene path and no"
                + " stored CoordinateTransformer) — skipping GPX"
            )
            return None

        meters_per_unit = _resolve_meters_per_unit(transformer)

        logging.info(
            "_generate_gpx: using headless georef source",
        )

        logging.info("")
        logging.info("=" * 60)
        logging.info("Exporting UE Trajectories to GPX")
        logging.info("=" * 60)
        logging.info(
            f"Processing {len(mobility_users)} UE(s)...",
        )

        documents: List[GpxTrackDocument] = []
        for user in mobility_users:
            document = _build_ue_track(
                user,
                angle_records.get(int(user.user_id)),
                transformer,
                meters_per_unit,
                (ue_gpx_times or {}).get(int(user.user_id)),
            )
            if document is not None:
                documents.append(document)

        if not documents:
            return []

        staging_dir = str(calib_params.export.local_staging_dir or "")
        if not staging_dir:
            logging.warning(
                "GPX export: no staging directory on the params — skipping write"
            )
            return None

        return _persist_documents(documents, staging_dir)

    return _write
