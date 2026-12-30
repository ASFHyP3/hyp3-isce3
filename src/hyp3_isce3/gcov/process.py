"""Make a GCOV from a NISAR RSLC with the isce3 GCOV workflow."""

import argparse
import logging
from pathlib import Path

import earthaccess
import h5py
from hyp3lib.aws import upload_file_to_s3
from nisar.products.writers.GcovWriter import GcovWriter
from nisar.workflows import gcov as gcov_workflow
from nisar.workflows.gcov_runconfig import GCOVRunConfig

from hyp3_isce3.cli import nullable_list, parse_subset
from hyp3_isce3.crop_rslc import crop_streamed, geocode_subset_box, get_epsg_code, stream_skeleton
from hyp3_isce3.gcov.inputs import determine_granule_uri_from_bucket, widen_exception_masks
from hyp3_isce3.gcov.runconfig import get_config, get_gcov_template
from hyp3_isce3.inputs import get_orbit, get_rslc, get_tec, mosaic_tiles
from hyp3_isce3.names import decode_name


log = logging.getLogger(__name__)


def process_gcov(
    scene: str,
    frequency: str | None = None,
    polarizations: list[str] | None = None,
    subset: list[float] | None = None,
    s3_uri: str | None = None,
) -> str:
    """Create a GCOV product from an RSLC using ISCE3.

    Args:
        scene: Name of the reference scene or s3 URI for scene.
        polarizations: List of polarizations to process.
        frequency: Frequency band to process - can be 'A' or 'B'.
        subset: Optional WGS84 bounding box [lon_min, lat_min, lon_max, lat_max] to subset the output GCOV.
        s3_uri: Optional S3 URI to download input RSLC from.

    Returns:
        h5file: Path of the GCOV h5file.
    """
    earthaccess.login()

    download_path = s3_uri if s3_uri else scene

    if subset:
        # Stream a metadata-only skeleton instead of the full RSLC; it stands in for the
        # product in every pre-crop step, and the image window is streamed by crop_streamed.
        rslc_path = str(stream_skeleton(download_path))
    else:
        rslc_path = get_rslc(download_path)

    granule_name = Path(rslc_path).stem

    try:
        orbit_path = get_orbit(granule_name)
    except RuntimeError:
        orbit_path = None

    freqs = granule_name.split('_')[8]
    if freqs == '0505' or freqs == '0005':
        log.info('Detected 5MHz product, only frequency B will be processed.')
        frequencies = ['B']
    elif frequency:
        frequencies = [frequency]
    else:
        frequencies = ['A', 'B']

    tec_path = get_tec(granule_name)
    epsg_code = get_epsg_code(rslc_path)
    dem_path = mosaic_tiles('NISAR_DEM', rslc_path, subset, 'dem.tif')

    rslc = decode_name(rslc_path, 'RSLC')
    runconfig = get_gcov_template(f'{rslc["track"]}_{rslc["direction"]}_{rslc["frame"]}', rslc['bandwidth_mhz'])

    # Crop the RSLCs to the AOI before processing so the radar-domain steps run on a
    # small patch; the crop floors its origin to the multilook looks (see crop_rslc).
    subset_utm = None
    if subset:
        subset_utm = geocode_subset_box(subset, epsg_code, runconfig)
        # Stream each RSLC's AOI window into a cropped <scene>.h5, windowed
        # independently from its own orbit; only overlapping image chunks are pulled.
        rslc_path = crop_streamed(scene, rslc_path, subset, dem_path, az_looks=1, rg_looks=1, rg_looks_b=1)

    widen_exception_masks(rslc_path)

    yaml_path = get_config(
        rslc_path,
        orbit_path,
        dem_path,
        tec_path,
        runconfig,
        frequencies,
        subset_utm,
        epsg_code,
        polarizations,
    )

    scratch_path = Path('scratch/')
    scratch_path.mkdir(parents=True, exist_ok=True)

    args = argparse.Namespace(run_config_path=str(yaml_path), log_file=False)
    gcov_runconfig = GCOVRunConfig(args)

    _, orbit, timing_corrections = gcov_workflow.run(gcov_runconfig.cfg)

    with GcovWriter(runconfig=gcov_runconfig, orbit=orbit, timing_corrections_dict=timing_corrections) as gcov_obj:
        gcov_obj.populate_metadata()

    output = Path('output/gcov.h5')
    if not output.exists():
        raise RuntimeError('The GCOV file was not written!')

    with h5py.File(output, 'r') as gcov:
        band = next(iter(gcov['science']))
        granule_id = gcov[f'science/{band}/identification/granuleId'][()].decode()
    output = output.rename(f'{granule_id}.h5')
    yaml_path = yaml_path.rename(f'{granule_id}.rc.yaml')

    return f'{granule_id}.h5'


def main() -> None:
    """Entrypoint for the RSLC to GCOV workflow (++process gcov)."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--granule', default='', help='NISAR RSLC granule name or S3 URI for the granule')
    parser.add_argument('--bucket', help='AWS S3 bucket HyP3 for upload the final product(s)')
    parser.add_argument('--bucket-prefix', default='', help='Add a bucket prefix to product(s)')
    parser.add_argument(
        '--frequency',
        type=str,
        help='Only process this frequency, "A" for full bandwidth and "B" for 5MHz band; default of None processes all.',
        default=None,
    )
    parser.add_argument(
        '--polarizations',
        nargs='+',
        help='Only process these polarizations, in every frequency (e.g. HH); default all',
    )
    parser.add_argument(
        '--subset',
        type=nullable_list,
        nargs='*',
        help='Optional WGS84 bounding box to focus only (LON_MIN LAT_MIN LON_MAX LAT_MAX); streams just its pulses. '
        'On quad-pol L0Bs, also pass --polarizations with a single transmit (e.g. HH HV)',
    )

    args = parser.parse_args()
    args.subset = parse_subset(args.subset)

    if not args.granule:
        try:
            assert args.bucket and args.bucket_prefix
        except AssertionError:
            raise ValueError('Either `--granule` or `--bucket` and `--bucket-prefix` must be provided.')
        scene = determine_granule_uri_from_bucket(args.bucket, args.bucket_prefix)
    else:
        scene = args.granule

    s3_uri = None
    if scene.startswith('s3'):
        s3_uri = scene
        scene = s3_uri.split('/')[-1]

    product_file = process_gcov(scene, args.frequency, args.polarizations, args.subset, s3_uri=s3_uri)

    if args.bucket:
        upload_file_to_s3(Path(product_file), args.bucket, args.bucket_prefix)
