"""isce3 processing for GUNW products."""

import argparse
import contextlib
import logging
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import earthaccess
import h5py
from hyp3lib.aws import upload_file_to_s3
from nisar.products.readers import SLC
from nisar.workflows import h5_prep, insar
from nisar.workflows.insar_runconfig import InsarRunConfig

from hyp3_isce3.cli import nullable_list, parse_subset
from hyp3_isce3.crop_rslc import (
    crop_streamed,
    geocode_subset_box,
    get_epsg_code,
    get_polarizations,
    stream_skeleton,
)
from hyp3_isce3.grid import get_multilook_looks
from hyp3_isce3.gunw.inputs import get_tropo
from hyp3_isce3.gunw.runconfig import (
    RUNCONFIG_OVERRIDES,
    apply_runconfig_overrides,
    check_polarizations,
    fit_template_to_rslcs,
    get_config,
    get_gunw_template,
    get_processed_polarizations,
    parse_runconfig_overrides,
)
from hyp3_isce3.inputs import get_orbit, get_rslc, get_tec, mosaic_tiles
from hyp3_isce3.names import decode_name


log = logging.getLogger(__name__)


def earlier_granule_first(g1: str, g2: str) -> tuple[str, str]:
    """Order two granules so the earlier acquisition is the reference.

    Args:
        g1: First granule.
        g2: Second granule.

    Returns:
        reference: Reference (earlier) granule.
        secondary: Secondary (later) granule.
    """
    if decode_name(g1, 'RSLC')['start_time'] <= decode_name(g2, 'RSLC')['start_time']:
        return g1, g2
    return g2, g1


def check_pair(reference_scene: str, secondary_scene: str) -> None:
    """Check from their names that two RSLCs can form an interferogram.

    Args:
        reference_scene: Name of the reference scene.
        secondary_scene: Name of the secondary scene.

    Raises:
        ValueError: When the scenes differ in track or direction, or their frames are not the same or adjacent.
    """
    reference = decode_name(reference_scene, 'RSLC')
    secondary = decode_name(secondary_scene, 'RSLC')
    # Require the same track and direction, and the same or an adjacent (overlapping) frame.
    same_pass = all(reference[key] == secondary[key] for key in ('track', 'direction'))
    if not same_pass or abs(int(reference['frame']) - int(secondary['frame'])) > 1:
        raise ValueError(f'The scenes {reference_scene} and {secondary_scene} are incompatible')
    if reference['crid'] != secondary['crid']:
        log.warning(
            f'Reference and secondary RSLCs are from different processing releases ({reference["crid"]}, '
            f'{secondary["crid"]}); check this GUNW for artifacts, e.g. range ramps in the ionospheric correction.'
        )


def get_product_id(reference_scene: str, secondary_scene: str) -> str:
    """Get a pre-processing name for the pair.

    This names the working folder before any RSLC is read. The delivered product files are
    named by the granule ID isce3 writes into the GUNW instead (see :func:`process_isce3`), which
    follows the NISAR GUNW filename convention; this name keeps the RSLC mode/polarization
    fields and full acquisition times, so the two differ.

    Args:
        reference_scene: Name of the reference scene.
        secondary_scene: Name of the secondary scene.

    Returns:
        product_id: Name for the pair's working folder.
    """
    reference = decode_name(reference_scene, 'RSLC')
    secondary = decode_name(secondary_scene, 'RSLC')
    times = [scene[key] for scene in (reference, secondary) for key in ('start_time', 'end_time')]
    # The reference RSLC's name fields, relabeled as an on-demand ('OD') GUNW made by ASF ('A').
    return '_'.join(
        [
            'NISAR_L2_OD_GUNW',
            *(reference[key] for key in ('cycle', 'track', 'direction', 'frame', 'mode', 'polarizations', 'source')),
            *(f'{time:%Y%m%dT%H%M%S}' for time in times),
            *(reference[key] for key in ('crid', 'accuracy', 'coverage')),
            'A',
            reference['counter'],
        ]
    )


def process_isce3(
    reference_scene: str,
    secondary_scene: str,
    subset: list[float] | None = None,
    runconfig_overrides: dict[str, object] | None = None,
    polarizations: list[str] | None = None,
) -> Path:
    """Run the isce3 InSAR workflow to produce a GUNW for a pair of RSLCs.

    Everything is staged and processed in a folder named for the product, so several runs
    in one working directory don't overwrite each other's files.

    Args:
        reference_scene: Name of one input scene (ordered internally against the other).
        secondary_scene: Name of the other input scene.
        subset: Optional WGS84 bounding box [lon_min, lat_min, lon_max, lat_max] to subset the output GUNW.
        runconfig_overrides: Runconfig settings to change, from :func:`parse_runconfig_overrides`.
        polarizations: Only process these polarizations (e.g. ['HH']); None processes every one both RSLCs hold.

    Returns:
        zip_path: Absolute path of the zip holding the GUNW h5 file and its runconfig.
    """
    # Use the earlier acquisition as the reference regardless of the order passed in.
    reference_scene, secondary_scene = earlier_granule_first(reference_scene, secondary_scene)
    check_pair(reference_scene, secondary_scene)
    product_id = get_product_id(reference_scene, secondary_scene)

    run_dir = Path(product_id).resolve()
    run_dir.mkdir(exist_ok=True)
    with contextlib.chdir(run_dir):
        yaml_path = stage_pair(reference_scene, secondary_scene, subset, runconfig_overrides, polarizations)
        gunw_path = run_insar(yaml_path)
        # Name the product by the granule ID isce3 wrote into it, which follows the NISAR GUNW
        # filename convention: isce3 derives the GUNW mode and polarization codes from the RSLCs'
        # bandwidths and processed polarizations, and uses the (cropped) acquisition times.
        with h5py.File(gunw_path, 'r') as gunw:
            band = next(iter(gunw['science']))
            granule_id = gunw[f'science/{band}/identification/granuleId'][()].decode()
        gunw_path = gunw_path.rename(f'{granule_id}.h5')
        yaml_path = yaml_path.rename(f'{granule_id}.rc.yaml')

        with zipfile.ZipFile(f'{granule_id}.zip', 'w', zipfile.ZIP_DEFLATED) as zip_ref:
            zip_ref.write(str(gunw_path))
            zip_ref.write(str(yaml_path))
    return run_dir / f'{granule_id}.zip'


def _init_staging_worker() -> None:
    """Set up a staging worker process: the parent's log format and its own Earthdata session."""
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(message)s', datefmt='%m/%d/%Y %I:%M:%S %p', level=logging.INFO
    )
    earthaccess.login()


def stage_pair(
    reference_scene: str,
    secondary_scene: str,
    subset: list[float] | None,
    runconfig_overrides: dict[str, object] | None = None,
    polarizations: list[str] | None = None,
) -> Path:
    """Download and crop the inputs of a pair and write its runconfig, all in the current directory.

    Args:
        reference_scene: Name of the reference (earlier) scene.
        secondary_scene: Name of the secondary (later) scene.
        subset: Optional WGS84 bounding box [lon_min, lat_min, lon_max, lat_max] to subset the output GUNW.
        runconfig_overrides: Runconfig settings to change, from :func:`parse_runconfig_overrides`.
        polarizations: Only process these polarizations (e.g. ['HH']); None processes every one both RSLCs hold.

    Returns:
        yaml_path: Path of the runconfig naming the staged inputs.
    """
    earthaccess.login()
    scenes = (reference_scene, secondary_scene)
    # The reference and secondary streams run side by side in worker processes. Threads would not
    # help: h5py holds one lock per process, so two scenes would still be read one at a time.
    with ProcessPoolExecutor(max_workers=8, initializer=_init_staging_worker) as pool:
        # These depend only on the scene names, so they download while the rest is staged.
        tropo_jobs = [pool.submit(get_tropo, scene, subset) for scene in scenes]
        orbit_jobs = [pool.submit(get_orbit, scene) for scene in scenes]
        tec_job = pool.submit(get_tec, reference_scene)
        # The JPL runconfig is both our config template (its tail) and the source of the
        # multilook looks the crop aligns to; download once and reuse for both.
        names = [decode_name(scene, 'RSLC') for scene in scenes]
        frame = f'{names[0]["track"]}_{names[0]["direction"]}_{names[0]["frame"]}'
        # A mixed-bandwidth pair is processed on the narrower RSLC's grid (bandpass_insar resamples the
        # wider one to it), so the template is the one for the narrower bandwidth.
        bandwidth_mhz = min(name['bandwidth_mhz'] for name in names)
        template_job = pool.submit(get_gunw_template, frame, bandwidth_mhz)

        if subset:
            # Stream a metadata-only skeleton instead of the full RSLC; it stands in for the
            # product in every pre-crop step, and the image window is streamed by crop_streamed.
            reference_path, secondary_path = (str(path) for path in pool.map(stream_skeleton, scenes))
        else:
            reference_path = get_rslc(reference_scene)
            secondary_path = get_rslc(secondary_scene)

        # When subsetting, stage the water mask, weather models, and DEM over the AOI only
        # (orbit/tec are temporal, so they are unaffected by the subset).
        watermask_job = pool.submit(mosaic_tiles, 'NISAR_WATERMASK', reference_path, subset, 'watermask.tif')

        epsg_code = get_epsg_code(reference_path)
        dem_path = mosaic_tiles('NISAR_DEM', reference_path, subset, 'dem.tif')
        runconfig = template_job.result()
        # Point the template at a polarization and ionosphere method this pair can supply.
        reference_pols = get_polarizations(SLC(hdf5file=reference_path))
        secondary_pols = get_polarizations(SLC(hdf5file=secondary_path))
        fit_template_to_rslcs(runconfig, reference_pols, secondary_pols, polarizations)
        if runconfig_overrides:
            apply_runconfig_overrides(runconfig, runconfig_overrides)
        # Stop here, before the crops, if either RSLC lacks a polarization the runconfig processes.
        listed, kept_polarizations = get_processed_polarizations(runconfig)
        check_polarizations(reference_pols, secondary_pols, listed)

        # Crop the RSLCs to the AOI before processing so the radar-domain steps run on a
        # small patch; the crop floors its origin to the multilook looks (see crop_rslc).
        subset_utm = None
        crop_jobs = []
        if subset:
            # Reproject the AOI to the output UTM box and snap it to the geocode grid so the subset's
            # pixels coincide with a full-frame run's (else a sub-pixel offset re-rolls speckle in
            # decorrelated areas).
            subset_utm = geocode_subset_box(subset, epsg_code, runconfig)
            az_step, rg_step, rg_looks_b = get_multilook_looks(runconfig)
            # Stream each RSLC's AOI window into a cropped <scene>.h5, windowed independently from
            # its own orbit; only the overlapping chunks of the processed polarizations are pulled.
            crop_jobs = [
                pool.submit(
                    crop_streamed,
                    scene,
                    skeleton,
                    subset,
                    dem_path,
                    az_looks=az_step,
                    rg_looks=rg_step,
                    rg_looks_b=rg_looks_b,
                    polarizations=kept_polarizations,
                )
                for scene, skeleton in zip(scenes, (reference_path, secondary_path))
            ]

        # Collect the staging jobs; a failed job raises here.
        if subset:
            reference_path, secondary_path = (job.result() for job in crop_jobs)
        reference_tropo, secondary_tropo = (job.result() for job in tropo_jobs)
        reference_orbit, secondary_orbit = (job.result() for job in orbit_jobs)
        tec_path = tec_job.result()
        watermask = watermask_job.result()

    return get_config(
        reference_path,
        secondary_path,
        reference_orbit,
        secondary_orbit,
        reference_tropo,
        secondary_tropo,
        dem_path,
        tec_path,
        watermask,
        runconfig,
        subset_utm,
        epsg_code,
    )


def run_insar(yaml_path: Path) -> Path:
    """Run the isce3 InSAR workflow.

    Args:
        yaml_path: Path of the runconfig.

    Returns:
        output: Path of the GUNW h5 file.
    """
    args = argparse.Namespace(run_config_path=str(yaml_path), log_file=False)
    insar_runcfg = InsarRunConfig(args)

    run_steps = {
        'bandpass_insar': True,
        'rdr2geo': True,
        'geo2rdr': True,
        'prepare_insar_hdf5': True,
        'coarse_resample': True,
        'dense_offsets': True,
        'offsets_product': True,
        'rubbersheet': True,
        'fine_resample': True,
        'crossmul': True,
        'filter_interferogram': True,
        'unwrap': True,
        'ionosphere': True,
        'geocode': True,
        'solid_earth_tides': True,
        'baseline': True,
        'troposphere': True,
    }

    _, out_paths = h5_prep.get_products_and_paths(insar_runcfg.cfg)

    insar.run(cfg=insar_runcfg.cfg, out_paths=out_paths, run_steps=run_steps)

    output = Path('output/GUNW_product.h5')
    if not output.exists():
        raise RuntimeError('The GUNW file was not written!')
    return output


def main() -> None:
    """Entrypoint for the GUNW workflow (++process gunw)."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--bucket', help='AWS S3 bucket HyP3 for upload the final product(s)')
    parser.add_argument('--bucket-prefix', default='', help='Add a bucket prefix to product(s)')

    parser.add_argument(
        'granules',
        type=str.split,
        nargs='+',
        help='NISAR RSLC granule names, or paths of local RSLC h5 files',
    )
    parser.add_argument(
        '--subset',
        type=nullable_list,
        nargs='*',
        help='Optional WGS84 bounding box to subset the output GUNW (LON_MIN LAT_MIN LON_MAX LAT_MAX)',
    )
    parser.add_argument(
        '--polarizations',
        type=nullable_list,
        nargs='+',
        help='Only process these polarizations (e.g. HH); default every one both RSLCs hold',
    )
    parser.add_argument(
        '--runconfig-overrides',
        # HyP3 passes a list as one space-separated string, and an unset one as None, like --subset
        type=nullable_list,
        nargs='*',
        help=f'isce3 runconfig settings to change, as KEY=VALUE. Allowed keys: {sorted(RUNCONFIG_OVERRIDES)}',
    )

    args = parser.parse_args()
    # Flatten the lists nullable_list makes; None when unset.
    args.polarizations = [pol for sublist in args.polarizations or [] for pol in sublist] or None

    args.granules = [item for sublist in args.granules for item in sublist]
    # Make local RSLC paths absolute, as the run changes into its own working folder.
    args.granules = [str(Path(g).resolve()) if Path(g).is_file() else g for g in args.granules]
    if len(args.granules) != 2:
        parser.error('Must provide exactly two granules')

    try:
        # checked here so a bad value stops the run before anything is downloaded
        args.subset = parse_subset(args.subset)
        runconfig_overrides = parse_runconfig_overrides(args.runconfig_overrides)
    except ValueError as error:
        parser.error(str(error))

    # process_isce3 orders the pair itself (earlier acquisition becomes the reference).
    granule_1, granule_2 = args.granules
    product_file = process_isce3(
        granule_1,
        granule_2,
        subset=args.subset,
        runconfig_overrides=runconfig_overrides,
        polarizations=args.polarizations,
    )

    if args.bucket:
        upload_file_to_s3(product_file, args.bucket, args.bucket_prefix)
