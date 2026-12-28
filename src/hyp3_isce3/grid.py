"""Place an AOI on the radar and output grids, shared by the RSLC crop and the subset focus.

Kept apart from crop_rslc.py so the focus workflow can use it without utm, which its environment does not have.
"""

import math
from pathlib import Path

import isce3
import numpy as np


def snap_to_grid(value: float, step: float, origin: float = 0, expand_up: bool = False) -> float:
    """Snap ``value`` onto the lattice ``origin + k * step``.

    Floors to the node at or below ``value`` (or ceils to the node at or above it when
    ``expand_up``). Both crops snap to a grid so the cropped output's cells coincide with a
    full-frame run's: the radar window to the multilook looks (``origin`` 0), the geocode box
    to the posting (``origin`` the runconfig anchor). Integer ``value``/``step`` give an int.
    """
    round_to_node = math.ceil if expand_up else math.floor
    return origin + round_to_node((value - origin) / step) * step


def solve_aoi_corners(
    orbit: isce3.core.Orbit,
    radar_grid: isce3.product.RadarGridParameters,
    bbox_wgs84: list[float],
    dem_file: str | Path,
) -> tuple[list[float], list[float]]:
    """geo2rdr the four AOI corners into the radar grid; return (az_times, slant_ranges).

    Each corner is taken at its DEM height (bilinear; the DEM's reference height
    outside its extent) and solved zero-Doppler, since NISAR RSLC is zero-Doppler
    processed. geo2rdr solves one point at a time, so the corners are looped.
    """
    ellipsoid = isce3.core.Ellipsoid()
    zero_doppler = isce3.core.LUT2d()  # empty LUT == Doppler 0 (zero-Doppler RSLC)
    dem_raster = isce3.io.Raster(str(dem_file))
    dem = isce3.geometry.DEMInterpolator(dem_raster)
    dem.load_dem(dem_raster)

    lon_min, lat_min, lon_max, lat_max = bbox_wgs84
    corners = [(lon_min, lat_min), (lon_min, lat_max), (lon_max, lat_min), (lon_max, lat_max)]
    az_times, slant_ranges = [], []
    for lon, lat in corners:
        lon_rad, lat_rad = np.radians(lon), np.radians(lat)
        llh = np.array([lon_rad, lat_rad, dem.interpolate_lonlat(lon_rad, lat_rad)])
        try:
            aztime, srange = isce3.geometry.geo2rdr(
                llh, ellipsoid, orbit, zero_doppler, radar_grid.wavelength, radar_grid.lookside
            )
        except RuntimeError as e:
            # geo2rdr does not converge for a corner off the reachable geometry.
            raise ValueError(
                f'geo2rdr could not solve AOI corner (lon={lon}, lat={lat}); the AOI may not overlap this acquisition.'
            ) from e
        az_times.append(aztime)
        slant_ranges.append(srange)
    return az_times, slant_ranges


def get_multilook_looks(runconfig: dict) -> tuple[int, int, int]:
    """Read the crop snapping steps from the runconfig's crossmul and phase_unwrap looks.

    The wrapped interferogram is multilooked at the crossmul looks, and the unwrapped layers
    (and the ionosphere step, for both bands) at the phase_unwrap looks, all counted from the
    first line/sample. The RSLC crop and the subset focus floor their window origin to a multiple
    of both so every multilook grid coincides with a full-frame run.

    Args:
        runconfig: A GUNW runconfig.

    Returns:
        az_step: Azimuth snap step, the lcm of the crossmul and phase_unwrap azimuth looks.
        rg_step: frequencyA range snap step, the lcm of the crossmul and phase_unwrap range looks.
        rg_looks_b: frequencyB range looks, the phase_unwrap range looks the ionosphere step uses.
    """
    processing = runconfig['runconfig']['groups']['processing']
    crossmul, unwrap = processing['crossmul'], processing['phase_unwrap']
    az_step = math.lcm(int(crossmul['azimuth_looks']), int(unwrap['azimuth_looks']))
    rg_step = math.lcm(int(crossmul['range_looks']), int(unwrap['range_looks']))
    return az_step, rg_step, int(unwrap['range_looks'])
