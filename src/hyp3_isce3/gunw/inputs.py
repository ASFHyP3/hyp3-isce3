"""Download the weather models a GUNW run needs, the one input no other workflow uses."""

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import earthaccess
import numpy as np
import xarray as xr

from hyp3_isce3.names import decode_name
from hyp3_isce3.search import search_cmr


log = logging.getLogger(__name__)


def crop_tropo(ds: xr.Dataset, subset: list[float], buffer: float = 1.0) -> xr.Dataset:
    """Slice a global ECMWF weather model to an AOI.

    The ASF_ECMWF_TROP files are global (~2 GB compressed), but isce3 (via RAiDER) only reads
    model nodes inside the radar grid plus a 0.1 degree margin, so a crop covering the AOI plus
    the buffer gives identical delays from a file a few MB in size.

    Args:
        ds: ECMWF dataset with descending `latitude` and 0-360 `longitude` axes.
        subset: AOI [lon_min, lat_min, lon_max, lat_max] in degrees.
        buffer: Padding added on every side of the AOI, in degrees.

    Returns:
        The cropped dataset.
    """
    lon_min, lat_min, lon_max, lat_max = subset
    lat = ds.latitude.values
    lon = ds.longitude.values
    # Latitude is stored north to south, so the AOI rows are one contiguous run of indices.
    rows = np.where((lat >= lat_min - buffer) & (lat <= lat_max + buffer))[0]
    lat_slice = slice(rows[0], rows[-1] + 1)

    # The model's longitudes run 0-360, so map the AOI edges onto that axis.
    west, east = (lon_min - buffer) % 360, (lon_max + buffer) % 360
    if west <= east:
        cols = np.where((lon >= west) & (lon <= east))[0]
        return ds.isel(latitude=lat_slice, longitude=slice(cols[0], cols[-1] + 1))
    # The AOI straddles 0 degrees longitude: join the piece west of 360 to the piece east of 0.
    west_cols = np.where(lon >= west)[0]
    east_cols = np.where(lon <= east)[0]
    west_part = ds.isel(latitude=lat_slice, longitude=slice(west_cols[0], None))
    east_part = ds.isel(latitude=lat_slice, longitude=slice(None, east_cols[-1] + 1))
    return xr.concat([west_part, east_part], dim='longitude')


def get_tropo(scene_name: str, subset: list[float] | None = None) -> str:
    """Download files to apply tropospheric corrections.

    Args:
        scene_name: Scene name.
        subset: Optional AOI [lon_min, lat_min, lon_max, lat_max]; when set, only the
            AOI (plus a 1-degree buffer) of the global weather model is streamed
            instead of downloading the whole ~2 GB file.

    Returns:
        tropo_path: Path of the file.
    """
    short_name = 'ASF_ECMWF_TROP'
    start_date = decode_name(scene_name, 'RSLC')['start_time']
    day = datetime(start_date.year, start_date.month, start_date.day, tzinfo=UTC)
    # ECMWF weather models are 6-hourly (00/06/12/18 UTC); round to the nearest one.
    if start_date.hour % 6 < 3:
        tropo_date = day + timedelta(hours=int(start_date.hour / 6) * 6)
    else:
        tropo_date = day + timedelta(hours=int(start_date.hour / 6 + 1) * 6)

    temporal = (tropo_date.strftime('%Y-%m-%d %H'), tropo_date.strftime('%Y-%m-%d %H'))
    results = search_cmr(short_name=short_name, temporal=temporal)

    if subset:
        # Stream only the chunks overlapping the AOI and write them to a small local file.
        tropo_path = Path(f'{results[-1]["meta"]["native-id"]}_subset.nc')
        fileobj = earthaccess.open(results[-1:])[0]
        with xr.open_dataset(fileobj, engine='h5netcdf') as ds:
            cropped = crop_tropo(ds, subset).load()
        fileobj.close()
        for var in cropped.variables.values():
            # Keep the source encoding (fill values, compression, time units) but drop its
            # chunk sizes, which are larger than the crop.
            var.encoding.pop('chunksizes', None)
        cropped.to_netcdf(tropo_path)
        log.info(f'Wrote AOI weather model {tropo_path} with shape {dict(cropped.sizes)}')
        return str(tropo_path)

    files = sorted(earthaccess.download(results))

    return str(files[-1])
