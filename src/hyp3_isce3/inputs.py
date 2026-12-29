"""Download the inputs the workflows share: RSLCs, orbits, TEC files, and the DEM and water mask.

The focus workflow imports this module, so it can only use packages in the gpu environment (no xarray or utm).
"""

from pathlib import Path
from urllib.parse import urlparse

import boto3
import earthaccess
from nisar.workflows import stage_dem
from osgeo import gdal

from hyp3_isce3.names import decode_name
from hyp3_isce3.search import find_rslc


def download_from_s3(s3_uri: str) -> str:
    """Download product from S3.

    Args:
        s3_uri: The URI for the product to be downloaded.

    Returns:
        Path to the downloaded file.
    """
    parsed = urlparse(s3_uri)
    bucket = parsed.netloc
    key = parsed.path.lstrip('/')
    filename = Path(key).name
    s3 = boto3.client('s3')
    s3.download_file(Bucket=bucket, Key=key, Filename=filename)
    return filename


def get_rslc(granule_name: str) -> str:
    """Download RSLC product, or use it as is when it is already a local file.

    Args:
        granule_name: Name of the scene, or the path of a local RSLC h5 file.

    Returns:
        h5file_path: Path of the h5 file.
    """
    # A local RSLC (e.g. one focused with ++process focus_l0b) is not in CMR.
    if Path(granule_name).is_file():
        return granule_name
    if granule_name.startswith('s3'):
        return download_from_s3(granule_name)
    # Same lookup as the streaming path; keep only the .h5 in case the granule ships other files.
    files = earthaccess.download([find_rslc(granule_name)])
    h5_files = [f for f in files if str(f).endswith('.h5')]
    if not h5_files:
        raise RuntimeError(f'No .h5 file downloaded for {granule_name}')
    return str(h5_files[0])


def get_orbit(scene_name: str) -> str:
    """Download orbit files.

    Args:
        scene_name: Scene name.

    Returns:
        orbit_path: Path of the orbit file.
    """
    short_name = 'NISAR_OE'
    scene = decode_name(scene_name, 'RSLC')
    start_date, end_date = scene['start_time'], scene['end_time']
    temporal = (start_date.strftime('%Y-%m-%d %H:%M:%S'), end_date.strftime('%Y-%m-%d %H:%M:%S'))
    # One search by time alone; the orbit type is picked here since a wildcard name search is slow in CMR.
    granules = earthaccess.search_data(short_name=short_name, temporal=temporal)
    # Most to least accurate: precise, medium, near-real-time, then forecast orbit ephemeris.
    for orbit_type in ('POE', 'MOE', 'NOE', 'FOE'):
        results = [granule for granule in granules if orbit_type in granule['umm']['GranuleUR']]
        if results:
            break
    else:
        raise RuntimeError(f'Orbit for scene {scene_name} not found')

    files = sorted(earthaccess.download(results))
    return str(files[-1])


def get_tec(scene_name: str) -> str:
    """Download files to apply ionospheric corrections.

    Args:
        scene_name: Scene name.

    Returns:
        tec_path: Path of the TEC file.
    """
    short_name = 'NISAR_TEC'
    scene = decode_name(scene_name, 'RSLC')
    start_date, end_date = scene['start_time'], scene['end_time']
    temporal = (start_date.strftime('%Y-%m-%d %H:%M:%S'), end_date.strftime('%Y-%m-%d %H:%M:%S'))
    results = earthaccess.search_data(short_name=short_name, temporal=temporal)
    files = sorted(earthaccess.download(results))

    return str(files[-1])


def mosaic_tiles(short_name: str, reference_path: str, subset: list[float] | None, name: str) -> str:
    """Download the tiles of a NISAR raster collection covering the scene and mosaic them into one GeoTIFF.

    Args:
        short_name: CMR collection short name (NISAR_DEM or NISAR_WATERMASK).
        reference_path: Path of the reference scene.
        subset: Optional AOI [lon_min, lat_min, lon_max, lat_max]; when set, the tiles are
            fetched over the AOI instead of the whole frame (the 1-degree buffer below covers
            the crop margin).
        name: File name of the mosaic.

    Returns:
        Path of the mosaicked file.
    """
    if subset:
        bbox = tuple(subset)
    else:
        poly, _ = stage_dem.determine_polygon(reference_path, bbox=None, bbox_epsg='4326')
        bbox = poly.bounds
    buf = 1.0  # degrees padded around the AOI or frame so the mosaic covers the crop margin
    bbox = (bbox[0] - buf, bbox[1] - buf, bbox[2] + buf, bbox[3] + buf)
    results = earthaccess.search_data(short_name=short_name, bounding_box=bbox)
    files = sorted(earthaccess.download(results))
    folder = files[0].parent
    files = [f.resolve() for f in files if '.tif' in f.name]
    # Near the poles the search also returns polar-stereographic (EPSG:3413/3031) copies of the same
    # tiles. The EPSG:4326 tiles cover the globe on their own, and BuildVRT can't mix projections.
    files = [f for f in files if gdal.Open(str(f)).GetSpatialRef().GetAuthorityCode(None) == '4326']
    if not files:
        raise RuntimeError(f'No EPSG:4326 {short_name} tiles found for bbox {bbox}')

    output_raster = folder / name
    vrt_path = folder / 'mosaic.vrt'
    gdal.BuildVRT(str(vrt_path), files).FlushCache()
    gdal.Warp(str(output_raster), str(vrt_path))

    if output_raster.exists():
        return str(output_raster)
    else:
        raise RuntimeError(f'{name} could not be downloaded')
