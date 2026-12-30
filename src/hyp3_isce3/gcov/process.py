"""Make a GCOV from a NISAR RSLC with the isce3 GCOV workflow."""

import argparse
import logging
from pathlib import Path

import earthaccess
import h5py
from hyp3lib.aws import upload_file_to_s3
from nisar.products.readers import SLC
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


def stage_inputs(
    scene: str,
    frequency: str | None = None,
    polarizations: list[str] | None = None,
    subset: list[float] | None = None,
) -> Path:
    """Download (or stream and crop) the RSLC and its ancillaries, and write the isce3 runconfig.

    Args:
        scene: Name of the RSLC, or the path or S3 URI of one of our own.
        frequency: Frequency band to process - can be 'A' or 'B'.
        polarizations: List of polarizations to process.
        subset: Optional WGS84 bounding box [lon_min, lat_min, lon_max, lat_max] to subset the output GCOV.

    Returns:
        yaml_path: Path of the isce3 runconfig.
    """
    if subset:
        # Stream a metadata-only skeleton instead of the full RSLC; it stands in for the
        # product in every pre-crop step, and the image window is streamed by crop_streamed.
        rslc_path = str(stream_skeleton(scene))
    else:
        rslc_path = get_rslc(scene)

    granule_name = Path(rslc_path).stem

    try:
        orbit_path = get_orbit(granule_name)
    except RuntimeError:
        orbit_path = None

    rslc = decode_name(rslc_path, 'RSLC')
    # Production leaves the frequency list blank, so isce3 processes every frequency and polarization the RSLC
    # holds (modes differ: 0005 has no frequency A, 0500 no frequency B). Fill it only to limit the run.
    rslc_frequencies = list(SLC(hdf5file=rslc_path).frequencies)
    frequencies = None
    if frequency:
        if frequency not in rslc_frequencies:
            raise ValueError(f'{granule_name} has no frequency {frequency}; it holds {rslc_frequencies}')
        frequencies = [frequency]
    elif polarizations:
        frequencies = rslc_frequencies

    try:
        tec_path = get_tec(granule_name)
    except RuntimeError:
        # isce3 runs a GCOV without a TEC file; the TEC is only used to correct the geolocation.
        log.warning(f'No TEC file found for {granule_name}; the GCOV gets no ionospheric geolocation correction.')
        tec_path = None
    epsg_code = get_epsg_code(rslc_path)
    dem_path = mosaic_tiles('NISAR_DEM', rslc_path, subset, 'dem.tif')

    runconfig = get_gcov_template(f'{rslc["track"]}_{rslc["direction"]}_{rslc["frame"]}', rslc['bandwidth_mhz'])

    # Crop the RSLC to the AOI before processing so the radar-domain steps run on a small patch.
    subset_utm = None
    if subset:
        subset_utm = geocode_subset_box(subset, epsg_code, runconfig)
        # Stream only the AOI window of the processed frequency and polarizations into a cropped <scene>.h5.
        # Looks of 1: a GCOV has no radar-domain multilook grid for the crop to align to.
        rslc_path = crop_streamed(
            scene,
            rslc_path,
            subset,
            dem_path,
            az_looks=1,
            rg_looks=1,
            rg_looks_b=1,
            polarizations=polarizations,
            frequency=frequency,
        )

    widen_exception_masks(rslc_path)

    return get_config(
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


def run_gcov(yaml_path: Path) -> str:
    """Run the isce3 GCOV workflow on a runconfig and name the product by its granule ID.

    Args:
        yaml_path: Path of the isce3 runconfig (from :func:`stage_inputs`).

    Returns:
        h5file: Path of the GCOV h5file; its runconfig is renamed to sit beside it.
    """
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


def process_gcov(
    scene: str,
    frequency: str | None = None,
    polarizations: list[str] | None = None,
    subset: list[float] | None = None,
) -> str:
    """Create a GCOV product from an RSLC using ISCE3.

    Args:
        scene: Name of the RSLC, or the path or S3 URI of one of our own.
        frequency: Frequency band to process - can be 'A' or 'B'.
        polarizations: List of polarizations to process.
        subset: Optional WGS84 bounding box [lon_min, lat_min, lon_max, lat_max] to subset the output GCOV.

    Returns:
        h5file: Path of the GCOV h5file.
    """
    earthaccess.login()
    yaml_path = stage_inputs(scene, frequency, polarizations, subset)
    return run_gcov(yaml_path)


def main() -> None:
    """Entrypoint for the RSLC to GCOV workflow (++process gcov)."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--granule',
        default='',
        help='NISAR RSLC granule name, or the path or S3 URI of an RSLC. '
        'Without it, the first .h5 under --bucket and --bucket-prefix is used',
    )
    parser.add_argument('--bucket', help='AWS S3 bucket HyP3 for upload the final product(s)')
    parser.add_argument('--bucket-prefix', default='', help='Add a bucket prefix to product(s)')
    parser.add_argument(
        '--frequency',
        choices=['A', 'B'],
        help='Only process this frequency, "A" for the main band and "B" for the 5 MHz side band; '
        'default every frequency the RSLC holds. With --subset only that frequency is streamed',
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
        help='Optional WGS84 bounding box to make the GCOV of (LON_MIN LAT_MIN LON_MAX LAT_MAX); '
        'streams just that part of the RSLC',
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

    product_file = process_gcov(scene, args.frequency, args.polarizations, args.subset)

    if args.bucket:
        upload_file_to_s3(Path(product_file), args.bucket, args.bucket_prefix)
