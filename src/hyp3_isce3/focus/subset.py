"""Cut a focus output grid to an AOI (the --subset bounding box)."""

import logging
import math
from datetime import datetime, timedelta
from typing import TypedDict

import isce3
import numpy as np
from nisar.workflows import focus as nisar_focus

from hyp3_isce3.focus.pulses import FocusGeometry, to_datetime
from hyp3_isce3.grid import get_multilook_looks, snap_to_grid, solve_aoi_corners


log = logging.getLogger(__name__)

# Lines/samples added around the AOI, so the GUNW workflow's crop window (its own 512 margin) fits inside.
MARGIN_SAMPLES = 512


class OutputGrid(TypedDict):
    """The focus runconfig's output_grid fields a subset sets."""

    start_time: datetime
    end_time: datetime
    start_range: float
    end_range: float


def snap_to_full_frame(
    t_lo: float,
    t_hi: float,
    r_lo: float,
    r_hi: float,
    grid: isce3.product.RadarGridParameters,
    az_block: int,
    rg_block: int,
) -> OutputGrid:
    """Round a time/range span outward onto multiples of the multilook blocks from the full-frame corner.

    The GUNW workflow multilooks from its input RSLC's first line and sample, so a subset RSLC gives
    the same multilook cells as a full-frame one only if its corner is a whole number of blocks from
    the full-frame corner. The span is also cut to the full-frame grid.

    Args:
        t_lo: Earliest zero-Doppler time (s since grid.ref_epoch).
        t_hi: Latest zero-Doppler time (s since grid.ref_epoch).
        r_lo: Nearest slant range (m).
        r_hi: Farthest slant range (m).
        grid: The full-frame output grid.
        az_block: Azimuth block, in lines.
        rg_block: Range block, in samples of grid.

    Returns:
        The output_grid runconfig fields: start_time, end_time, start_range, end_range.
    """
    lines = (t_lo - grid.sensing_start) * grid.prf, (t_hi - grid.sensing_start) * grid.prf
    samples = (
        (r_lo - grid.starting_range) / grid.range_pixel_spacing,
        (r_hi - grid.starting_range) / grid.range_pixel_spacing,
    )
    snapped = (
        snap_to_grid(lines[0], az_block),
        snap_to_grid(lines[1], az_block, expand_up=True),
        snap_to_grid(samples[0], rg_block),
        snap_to_grid(samples[1], rg_block, expand_up=True),
    )
    i_lo, i_hi = max(0, snapped[0]), min(grid.length, snapped[1])
    j_lo, j_hi = max(0, snapped[2]), min(grid.width, snapped[3])
    if i_lo >= i_hi or j_lo >= j_hi:
        raise ValueError('The AOI does not overlap the frame')
    if (i_lo, i_hi, j_lo, j_hi) != snapped:
        log.warning('The AOI extends past the frame; focusing the overlap.')
    epoch = to_datetime(grid.ref_epoch)
    return {
        'start_time': epoch + timedelta(seconds=grid.sensing_start + i_lo / grid.prf),
        'end_time': epoch + timedelta(seconds=grid.sensing_start + i_hi / grid.prf),
        'start_range': grid.starting_range + j_lo * grid.range_pixel_spacing,
        'end_range': grid.starting_range + j_hi * grid.range_pixel_spacing,
    }


def check_gunw_width(width_b: int, gunw_runconfig: dict) -> None:
    """Stop if a subset is too narrow for the GUNW's ionosphere correction.

    The correction matches frequency B on isce3's dense offset grid, and isce3 fails with a bare
    'math domain error' when that grid has no columns. Only frequency B can be this narrow: the crop's
    margins alone are wide enough in azimuth and in frequency A.

    Args:
        width_b: Frequency B samples the GUNW workflow's crop of the subset will hold.
        gunw_runconfig: The GUNW runconfig the GUNW workflow will use on this frame.
    """
    processing = gunw_runconfig['runconfig']['groups']['processing']
    ionosphere = processing['ionosphere_phase_correction']
    if not ionosphere['enabled'] or ionosphere['spectral_diversity'] not in ('main_side_band', 'main_diff_ms_band'):
        return
    # One offset column takes a matching window, the search range on both sides of it, and one step.
    offsets = processing['dense_offsets']
    needed = offsets['window_range'] + 2 * offsets['half_search_range'] + offsets['skip_range']
    if width_b < needed:
        raise ValueError(
            f'The subset is too small for a GUNW: it is {width_b} frequency B samples wide in range, and the '
            f'ionosphere correction needs {needed}. Use a --subset that is wider east to west.'
        )


def output_grid_for_subset(
    cfg: nisar_focus.Struct,
    subset: list[float],
    geometry: FocusGeometry,
    gunw_runconfig: dict,
    for_gunw: bool = False,
) -> OutputGrid:
    """Map an AOI onto the focus output grid: its zero-Doppler time and slant-range spans.

    The four AOI corners are solved into radar coordinates with geo2rdr at their DEM heights (the
    GUNW crop's corner solve), padded by MARGIN_SAMPLES, and snapped outward onto the full-frame
    grid's multilook lattice (snap_to_full_frame), with the blocks from the frame's GUNW runconfig looks.

    Args:
        cfg: The loaded runconfig's groups, naming the skeleton and carrying the frame's output grid.
        subset: AOI bounding box [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX] in WGS84 degrees.
        geometry: focus_geometry(cfg).
        gunw_runconfig: The GUNW runconfig the GUNW workflow will use on this frame (gunw.runconfig.get_gunw_template), whose
            looks set the lattice; production frames differ in range looks by mode.
        for_gunw: Stop if the AOI is too small to make a GUNW from.

    Returns:
        The output_grid fields to set: start_time, end_time, start_range, end_range.
    """
    grid = geometry.grid
    az_times, slant_ranges = solve_aoi_corners(geometry.orbit, grid, subset, cfg.dynamic_ancillary_file_group.dem_file)

    # Blocks: the lcm of the GUNW looks on every band, in this grid's lines and samples. Frequency B's
    # samples are every rskip-th of the reference band's, so its range looks count rskip samples each.
    az_step, rg_step, rg_looks_b = get_multilook_looks(gunw_runconfig)
    dr = grid.range_pixel_spacing
    rskips = [int(np.round(spacing / dr)) for spacing in geometry.range_spacings.values()]
    rg_block = math.lcm(rg_step, *(rg_looks_b * rskip for rskip in rskips if rskip > 1))
    # The runconfig holds the start time to the microsecond, and k/PRF s is a whole number of
    # microseconds only when k is a multiple of PRF / gcd(PRF, 1e6) (19 lines at 1520 Hz). Folding
    # that into the block keeps every subset start exactly on the full-frame lattice.
    if grid.prf != int(grid.prf):
        raise ValueError(f'output_prf {grid.prf} is not a whole number of Hz')
    az_block = math.lcm(az_step, int(grid.prf) // math.gcd(int(grid.prf), 10**6))

    t_lo, t_hi = min(az_times) - MARGIN_SAMPLES / grid.prf, max(az_times) + MARGIN_SAMPLES / grid.prf
    r_lo, r_hi = min(slant_ranges) - MARGIN_SAMPLES * dr, max(slant_ranges) + MARGIN_SAMPLES * dr
    out = snap_to_full_frame(t_lo, t_hi, r_lo, r_hi, grid, az_block, rg_block)
    if for_gunw and 'B' in geometry.range_spacings:
        # The GUNW crop has the same margin and lattice, so it starts where this grid does and ends at r_hi.
        crop_width = min(r_hi, out['end_range']) - out['start_range']
        check_gunw_width(math.ceil(crop_width / geometry.range_spacings['B']), gunw_runconfig)
    log.info(
        f'AOI output grid: {out["start_time"]} to {out["end_time"]}, {out["start_range"]:.1f} to {out["end_range"]:.1f} m '
        f'(blocks of {az_block} lines, {rg_block} samples from the full-frame corner)'
    )
    return out
