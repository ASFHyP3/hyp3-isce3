"""The raw pulses of a focus: the time span the L0Bs hold, and the pulses an output grid needs.

The pulses a grid needs come from isce3's own grid and block planning.
"""

import logging
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import isce3
import numpy as np
from nisar.products.readers.Raw import open_rrsd
from nisar.workflows import focus as nisar_focus


log = logging.getLogger(__name__)

# Where production starts and ends an RSLC whose raw data starts or ends inside the frame, fitted to 203 edges of
# production RSLCs in 19 radar modes (scratch/production_edge_rule_fit.py): the first whole second at least 2.777
# to 2.790 s after the first pulse, and the last whole second at most 1.710 to 1.753 s after the last pulse.
# These reproduce 198 of the 203; four of the others end 2 to 5 s before the last pulse.
START_AFTER_FIRST_PULSE = timedelta(seconds=2.785)
END_AFTER_LAST_PULSE = timedelta(seconds=1.73)


def to_datetime(epoch: isce3.core.DateTime) -> datetime:
    """An isce3 DateTime as a UTC datetime, to the microsecond."""
    return datetime.fromisoformat(epoch.isoformat()[:26]).replace(tzinfo=UTC)


def cut_to_raw(start_time: datetime, end_time: datetime, l0b_paths: list[str]) -> tuple[datetime, datetime]:
    """Cut a frame's time span to what production focuses from its L0Bs, on whole seconds.

    A frame can run past the last L0B of a datatake, and the RSLC is then partial: production starts it
    about 2.8 s after the first pulse and ends it about 1.7 s after the last. Inside the L0Bs, both of the
    frame's times are rounded down to the whole second, as production's are. Whole seconds sit
    on isce3's azimuth lattice (1/PRF from midnight), as production's output times do, so an explicit
    start_time, which skips isce3's snap to that lattice, lines up with the production RSLC's lines.

    Args:
        start_time: Start of the frame (UTC), from :func:`fallback.get_frame_times`.
        end_time: End of the frame (UTC).
        l0b_paths: Local paths of the L0Bs or their skeletons, in time order.

    Returns:
        start_time: Start of the output grid (UTC).
        end_time: End of the output grid (UTC).
    """
    first_epoch, first_times = open_rrsd(l0b_paths[0]).getPulseTimes()
    last_epoch, last_times = open_rrsd(l0b_paths[-1]).getPulseTimes()
    earliest = to_datetime(first_epoch) + timedelta(seconds=first_times[0]) + START_AFTER_FIRST_PULSE
    latest = to_datetime(last_epoch) + timedelta(seconds=last_times[-1]) + END_AFTER_LAST_PULSE
    # The raw edges round inward: the first whole second at or after earliest, the last at or before latest.
    if earliest.microsecond:
        earliest = earliest.replace(microsecond=0) + timedelta(seconds=1)
    latest = latest.replace(microsecond=0)
    # The frame's own times both round down, as production's do (019_106_D_074: 13:31:35.706 starts at 13:31:35).
    start_time, end_time = start_time.replace(microsecond=0), end_time.replace(microsecond=0)
    if start_time < earliest or end_time > latest:
        log.warning('The frame extends past the L0Bs; the RSLC covers only the part of the frame they hold.')
        start_time, end_time = max(start_time, earliest), min(end_time, latest)
    log.info(f'Frame zero-Doppler span: {start_time} to {end_time}')
    return start_time, end_time


@dataclass
class FocusGeometry:
    """What nisar.workflows.focus.focus() sets up before it reads any pulses, for one runconfig."""

    common_mode: object
    orbit: isce3.core.Orbit
    dem: isce3.geometry.DEMInterpolator
    fc_ref: float
    dop_ref: isce3.core.LUT2d
    range_spacings: dict[str, float]
    grid: isce3.product.RadarGridParameters  # the output grid of the reference band


def focus_geometry(cfg: nisar_focus.Struct) -> FocusGeometry:
    """Mirror focus() up to its output grid, so planning and snapping use isce3's own grid.

    With the runconfig naming the skeleton (full pulse axis) and the template's frame times, the
    grid is the full-frame grid: the production RSLC's corner and extent.

    Args:
        cfg: The loaded runconfig's groups (nisar_focus.load_config(...).runconfig.groups).

    Returns:
        The geometry, with grid the reference-band output grid.
    """
    nf = nisar_focus
    rawnames = cfg.input_file_group.input_file_path
    rawlist = [open_rrsd(str(Path(name).resolve())) for name in rawnames]
    dem = nf.get_dem(cfg)
    common_mode = nf.get_common_mode(rawlist)

    grid_epoch, t0, t1, r0, r1 = nf.get_total_grid_bounds(rawnames)
    orbit = nf.get_orbit(cfg)
    attitude = nf.get_attitude(cfg)
    nf.require_ephemeris_overlap(orbit, t0, t1, 'Orbit')
    nf.require_ephemeris_overlap(attitude, t0, t1, 'Attitude')
    fc_ref, dop_ref = nf.make_doppler(cfg, epoch=grid_epoch, orbit=orbit, attitude=attitude, dem=dem)

    max_chirplen = nf.get_max_chirp_duration(cfg) * isce3.core.speed_of_light / 2
    range_spacings = nf.get_output_range_spacings(rawlist, common_mode)
    dr = min(range_spacings.values())
    max_prf = nf.get_max_prf(rawlist)
    side = nf.require_constant_look_side(rawlist)
    grid = nf.make_output_grid(
        cfg, grid_epoch, t0, t1, max_prf, r0, r1, dr, side, orbit, fc_ref, dop_ref, max_chirplen, dem
    )
    return FocusGeometry(common_mode, orbit, dem, fc_ref, dop_ref, range_spacings, grid)


def needed_raw_span(cfg: nisar_focus.Struct, geometry: FocusGeometry) -> tuple[isce3.core.DateTime, float, float]:
    """The raw time span the focus will read for cfg's output grid, from isce3's own block planning.

    Mirrors nisar.workflows.focus.focus() through plan_processing_blocks (zero-to-native Doppler
    reskew of every block corner plus the synthetic aperture, padded 10%) and total_bounds; the
    focus then picks pulses by bisecting the pulse times against this span.

    Args:
        cfg: The loaded runconfig's groups (nisar_focus.load_config(...).runconfig.groups).
        geometry: focus_geometry(cfg).

    Returns:
        epoch: Reference epoch of the span.
        begin: Start of the span (s since epoch).
        end: End of the span (s since epoch).
    """
    nf = nisar_focus
    dr = min(geometry.range_spacings.values())
    # Per-frequency output grid and Doppler, then the raw bounds of every azcomp block.
    bounds = []
    for frequency, band in nf.get_bands(geometry.common_mode).items():
        rskip = int(np.round(geometry.range_spacings[frequency] / dr))
        ogrid = geometry.grid[:, ::rskip]
        ogrid.wavelength = isce3.core.speed_of_light / band.center
        dop = nf.scale_doppler(geometry.dop_ref, band.center / geometry.fc_ref)
        bounds += nf.plan_processing_blocks(cfg, ogrid, dop, geometry.dem, geometry.orbit)
    begin, end = nf.total_bounds(bounds)
    log.info(f'The focus needs raw data in [{begin}, {end}] s since {geometry.grid.ref_epoch}')
    return geometry.grid.ref_epoch, begin, end


def pulse_windows(l0b_path: str, epoch: isce3.core.DateTime, begin: float, end: float) -> dict[str, tuple[int, int]]:
    """Pulse index window [start, stop) per transmit polarization covering [begin, end], as the focus picks it.

    Args:
        l0b_path: Path of the L0B (or its skeleton).
        epoch: Reference epoch of begin and end.
        begin: Start of the time span (s since epoch).
        end: End of the time span (s since epoch).

    Returns:
        {tx: (start, stop)} for every transmit polarization in the file.
    """
    raw = open_rrsd(l0b_path)
    windows: dict[str, tuple[int, int]] = {}
    for frequency in raw.frequencies:
        for tx in {pol[0] for pol in raw.polarizations[frequency]}:
            times, _ = raw.getRadarGrid(frequency, tx=tx, epoch=epoch)
            window = (bisect_left(times, begin), bisect_right(times, end))
            # Frequencies A and B share one pulse axis per transmit, so the windows must agree.
            if windows.setdefault(tx, window) != window:
                raise ValueError(f'tx{tx} pulse windows differ between frequencies: {windows[tx]} vs {window}')
            log.info(f'frequency{frequency} tx{tx}: pulses [{window[0]}, {window[1]}] of {len(times)}')
    return windows
