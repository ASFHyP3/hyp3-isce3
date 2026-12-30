"""Focus a NISAR L0B into an RSLC on a GPU with the isce3 focus workflow."""

import argparse
import contextlib
import gc
import logging
import zipfile
from pathlib import Path

import earthaccess
import h5py
import shapely
import yaml
from hyp3lib.aws import upload_file_to_s3
from hyp3lib.util import string_is_true
from nisar.workflows import focus as nisar_focus

from hyp3_isce3.cli import nullable_list, parse_subset
from hyp3_isce3.focus.fallback import fallback_inputs
from hyp3_isce3.focus.isce3_patches import only_polarizations, read_filled_pulses
from hyp3_isce3.focus.production import production_inputs
from hyp3_isce3.focus.pulses import cut_to_raw, focus_geometry, needed_raw_span, pulse_windows
from hyp3_isce3.focus.rfi import align_rfi_spans, production_rfi_blocks
from hyp3_isce3.focus.stream import fill_pulses, get_l0b_footprint, open_remote_l0b, write_skeleton
from hyp3_isce3.focus.subset import output_grid_for_subset
from hyp3_isce3.gunw.runconfig import get_gunw_template
from hyp3_isce3.inputs import mosaic_tiles
from hyp3_isce3.names import decode_name
from hyp3_isce3.qa import check_input_qa, run_qa


log = logging.getLogger(__name__)


def write_runconfig(runconfig: dict, l0b_paths: list[str], ancillaries: dict, dem_path: str, gpu: bool = True) -> Path:
    """Create the focus runconfig from a production (or fallback) RSLC runconfig.

    The template supplies every processing setting, the frame geometry and output times, and the
    release metadata. Only the fields that differ for our run are overwritten: input and ancillary
    paths, output locations, the ASF on-demand identity, and the GPU switch.

    Args:
        runconfig: The runconfig template (production's, or the fallback's), changed in place.
        l0b_paths: Local paths of the L0B files, in the template's order.
        ancillaries: Local path of each ancillary file, keyed by runconfig field.
        dem_path: Path of the DEM file.
        gpu: Focus on the GPU; False uses isce3's much slower CPU path.

    Returns:
        yaml_file: Path of the configuration file.
    """
    groups = runconfig['runconfig']['groups']

    # Rebuild the input and ancillary groups from our files so none of production's job-local
    # paths can leak through; only the ancillary descriptions are carried over.
    groups['input_file_group'] = {'input_file_path': l0b_paths, 'qa_input_file': 'output/rslc.h5'}
    descriptions = {
        key: value
        for key, value in groups.get('dynamic_ancillary_file_group', {}).items()
        if key.endswith('_description')
    }
    groups['dynamic_ancillary_file_group'] = {'dem_file': dem_path, **ancillaries, **descriptions}
    groups['product_path_group'] = {
        'product_path': 'output',
        'scratch_path': 'scratch',
        'sas_output_file': 'output/rslc.h5',
        'sas_config_file': None,
        'product_counter': 1,
        'qa_output_dir': 'qa',
    }

    # Keep production's CRID, product version, and DOI; label the product as ASF on-demand.
    executable = groups['primary_executable']
    executable['processing_type'] = 'OD'
    executable['processing_center'] = 'A'
    # Relabel the granule ID's processing type (field 2, 'PR') and producer (second-to-last field, 'J').
    fields = executable['partial_granule_id'].split('_')
    fields[2], fields[-2] = 'OD', 'A'
    executable['partial_granule_id'] = '_'.join(fields)

    # With the GPU on, isce3 raises if no CUDA device is found, so a job landing on a CPU node fails immediately.
    groups['worker'] = {'gpu_enabled': gpu, 'gpu_id': 0}

    yaml_file = Path('focus.yaml')
    yaml_file.write_text(yaml.safe_dump(runconfig, sort_keys=False))
    return yaml_file


def stage_inputs(l0b_name: str, frame: int, gpu: bool = True) -> tuple[Path, dict, list[earthaccess.DataGranule]]:
    """Download the inputs of a focus and write its runconfig, all in the current directory.

    The L0Bs are not downloaded whole: a skeleton of each (everything but the signal arrays) is streamed,
    and :func:`stream_pulses` fills in the pulses the focus needs.

    The template (production's for this L0B and frame, else the fallback) gives the settings. The L0Bs are
    production's segments, else every segment of the pass that overlaps the frame: the named L0B at the
    version given, and the newest reissue of each other.

    Args:
        l0b_name: Name of the L0B granule.
        frame: Frame number to focus.
        gpu: Focus on the GPU; False uses isce3's much slower CPU path.

    Returns:
        yaml_path: Path of the runconfig naming the staged inputs.
        runconfig: The runconfig written there.
        l0b_granules: The L0B granules the frame is focused from.
    """
    earthaccess.login()
    # Production's runconfig for this L0B and frame when there is one, else the fallback.
    production = production_inputs(l0b_name, frame)
    runconfig, ancillaries, l0b_granules = production or fallback_inputs(l0b_name, frame)
    groups = runconfig['runconfig']['groups']

    # Stop before any streaming if JPL's QA found an L0B empty (L0Bs have no QA summary as of 2026-12).
    for granule in l0b_granules:
        check_input_qa(granule)
    # Stream a skeleton (everything but the signal arrays) of each L0B. They are the L0Bs for every step,
    # and the pulses are streamed into them once the output grid is known.
    l0b_paths = []
    for granule in l0b_granules:
        with open_remote_l0b(granule) as remote:
            l0b_paths.append(str(write_skeleton(remote, f'{granule["umm"]["GranuleUR"]}_skeleton.h5')))

    # Production's output times are kept. The fallback's are a frame polygon's span, cut to where production
    # would start and end it on these L0Bs.
    if production is None:
        output_grid = groups['processing']['output_grid']
        start_time, end_time = cut_to_raw(output_grid['start_time'], output_grid['end_time'], l0b_paths)
        output_grid.update({'start_time': start_time, 'end_time': end_time})

    # The DEM must cover the focused swath: the L0B footprints, trimmed to the frame.
    footprint = shapely.union_all([get_l0b_footprint(granule) for granule in l0b_granules])
    footprint = footprint.intersection(shapely.from_geojson(groups['geometry']['track_frame_polygon']))
    # mosaic_tiles reads only the bounding box when one is given (the path argument is not used then).
    dem_path = mosaic_tiles('NISAR_DEM', l0b_paths[0], list(footprint.bounds), 'dem.tif')

    return write_runconfig(runconfig, l0b_paths, ancillaries, dem_path, gpu), runconfig, l0b_granules


def stream_pulses(
    yaml_path: Path,
    runconfig: dict,
    l0b_granules: list[earthaccess.DataGranule],
    l0b_name: str,
    frame: int,
    polarizations: list[str] | None,
    subset: list[float] | None,
) -> contextlib.AbstractContextManager[None]:
    """Stream the pulses the runconfig's output grid needs into the L0B skeletons.

    With a subset, the grid is first cut to it and the pulses are aligned to production's RFI blocks.

    Without a subset the grid is the whole frame's, and the pulses are the ones a focus of the full
    L0Bs would read.

    Args:
        yaml_path: Path of the runconfig from :func:`stage_inputs`, rewritten with the AOI's output grid.
        runconfig: The runconfig from :func:`stage_inputs`, changed in place.
        l0b_granules: The L0B granules the skeletons came from, in the runconfig's order.
        l0b_name: Name of the L0B granule.
        frame: Frame number to focus.
        polarizations: Only stream these polarizations (e.g. ['HH']); None streams every channel.
        subset: WGS84 bounding box [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX] to focus; None focuses the whole frame.

    Returns:
        reads: Context in which isce3 reads the streamed pulses, to run the focus in.
    """
    groups = runconfig['runconfig']['groups']
    skeletons = groups['input_file_group']['input_file_path']
    # A whole-frame focus reads production's own pulses, so it needs no RFI alignment and no grid cut.
    rfi_blocks = None
    if subset:
        cfg = nisar_focus.load_config(str(yaml_path)).runconfig.groups
        geometry = focus_geometry(cfg)

        # 1. The tone-rank RFI blocks of the full-frame focus; the subset focus must tile the same pulses.
        rfi_blocks = production_rfi_blocks(cfg, geometry, skeletons, polarizations)

        # 2. Cut the output grid to the AOI: its zero-Doppler time span and slant-range span, snapped onto
        #    the full-frame grid's multilook lattice so a subset GUNW matches a full-frame one. The lattice
        #    uses the looks of the GUNW runconfig the GUNW workflow will pick for this frame.
        l0b = decode_name(l0b_name, 'L0B')
        # Frequency A bandwidth in MHz, from the mode the L0Bs share.
        bandwidth_mhz = round(nisar_focus.get_bands(geometry.common_mode)['A'].width / 1e6)
        gunw_runconfig = get_gunw_template(f'{l0b["track"]}_{l0b["direction"]}_{frame:03d}', bandwidth_mhz)
        groups['processing']['output_grid'].update(output_grid_for_subset(cfg, subset, geometry, gunw_runconfig))
        yaml_path.write_text(yaml.safe_dump(runconfig, sort_keys=False))
        del geometry  # holds the frame DEM, not needed while the pulses stream

    # 3. Stream the pulses that grid needs into each skeleton, which the focus then reads as the L0Bs.
    #    Planned on the focused channels only, as the focus plans; steps 1-2 keep production's channels.
    with only_polarizations(polarizations):
        grid_cfg = nisar_focus.load_config(str(yaml_path)).runconfig.groups
        epoch, begin, end = needed_raw_span(grid_cfg, focus_geometry(grid_cfg))
        if rfi_blocks is not None:
            begin, end = align_rfi_spans(rfi_blocks, begin, end)
        windows = [pulse_windows(skeleton, epoch, begin, end) for skeleton in skeletons]
    for skeleton, granule, skeleton_windows in zip(skeletons, l0b_granules, windows, strict=True):
        with open_remote_l0b(granule) as remote:
            fill_pulses(skeleton, skeleton_windows, remote)
    return read_filled_pulses(skeletons, windows, rfi_blocks)


def run_focus(yaml_path: Path, polarizations: list[str] | None, reads: contextlib.AbstractContextManager[None]) -> Path:
    """Run the isce3 focus workflow.

    Args:
        yaml_path: Path of the runconfig.
        polarizations: Only focus these polarizations (e.g. ['HH']); None focuses every channel.
        reads: Context to run the focus in, from :func:`stream_pulses`.

    Returns:
        output: Path of the RSLC h5 file.
    """
    log.info(f'Running the isce3 focus workflow, polarizations: {polarizations or "all"}')
    with only_polarizations(polarizations), reads:
        nisar_focus.focus(nisar_focus.load_config(str(yaml_path)), str(yaml_path))

    output = Path('output/rslc.h5')
    if not output.exists():
        raise RuntimeError('The RSLC file was not written!')

    # isce3's focus never closes its RSLC writer, so the file stays open (unflushed, and write-locked
    # against other processes such as nisarqa) until garbage collected.
    gc.collect()
    # Close (which also flushes) any handle on the RSLC that collection did not free. h5py's
    # File.close closes every object open in the file and drops every reference to its id.
    for file_id in h5py.h5f.get_obj_ids(types=h5py.h5f.OBJ_FILE):
        if Path(file_id.name.decode()).resolve() == output.resolve():
            h5py.File(file_id).close()
    return output


def process_focus(
    l0b_name: str,
    frame: int,
    polarizations: list[str] | None = None,
    subset: list[float] | None = None,
    gpu: bool = True,
) -> Path:
    """Focus one frame of an L0B into an RSLC.

    Everything is staged and processed in a folder named for the L0B and frame, so several runs
    in one working directory don't overwrite each other's files.

    Args:
        l0b_name: Name of the L0B granule.
        frame: Frame number to focus.
        polarizations: Only focus these polarizations (e.g. ['HH']); None focuses every channel.
        subset: Only focus this WGS84 bounding box [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX]; None focuses the
            whole frame. Either way only the pulses the output needs are streamed.
        gpu: Focus on the GPU; False uses isce3's much slower CPU path.

    Returns:
        zip_path: Absolute path of the zip holding the RSLC h5 file and its runconfig.
    """
    run_dir = Path(f'{l0b_name}_F{frame:03d}').resolve()
    run_dir.mkdir(exist_ok=True)
    with contextlib.chdir(run_dir):
        yaml_path, runconfig, l0b_granules = stage_inputs(l0b_name, frame, gpu)
        reads = stream_pulses(yaml_path, runconfig, l0b_granules, l0b_name, frame, polarizations, subset)
        output = run_focus(yaml_path, polarizations, reads)

        # Name the product by the granule ID isce3 wrote into it (mode, polarization, and times filled in).
        with h5py.File(output, 'r') as rslc:
            band = next(iter(rslc['science']))
            granule_id = rslc[f'science/{band}/identification/granuleId'][()].decode()
        # QA reads the RSLC from where the runconfig names it, so it runs before the renames.
        qa_paths = run_qa('rslc_qa', yaml_path, Path('qa'), granule_id)
        output = output.rename(f'{granule_id}.h5')
        yaml_path = yaml_path.rename(f'{granule_id}.rc.yaml')
        with zipfile.ZipFile(f'{granule_id}.zip', 'w', zipfile.ZIP_DEFLATED) as zip_ref:
            for path in [output, yaml_path, *qa_paths]:
                zip_ref.write(str(path))
    return run_dir / f'{granule_id}.zip'


def main() -> None:
    """Entrypoint for the L0B focus workflow (++process focus_l0b)."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--bucket', help='AWS S3 bucket HyP3 for upload the final product(s)')
    parser.add_argument('--bucket-prefix', default='', help='Add a bucket prefix to product(s)')
    parser.add_argument('granule', help='NISAR L0B (RRSD) granule name')
    parser.add_argument('--frame', type=int, required=True, help='NISAR frame number to focus')
    parser.add_argument(
        '--polarizations',
        nargs='+',
        help='Only focus these polarizations, in every frequency (e.g. HH for a GUNW-only run); default all',
    )
    parser.add_argument(
        '--subset',
        type=nullable_list,
        nargs='*',
        help='Optional WGS84 bounding box to focus only (LON_MIN LAT_MIN LON_MAX LAT_MAX). '
        'On quad-pol L0Bs, also pass --polarizations with a single transmit (e.g. HH HV)',
    )
    parser.add_argument(
        '--gpu',
        type=string_is_true,
        default=True,
        help='Focus on the GPU (default true); false uses the much slower CPU path, for machines without one',
    )
    args = parser.parse_args()
    try:
        args.subset = parse_subset(args.subset)
    except ValueError as error:
        parser.error(str(error))

    product_file = process_focus(args.granule, args.frame, args.polarizations, args.subset, args.gpu)

    if args.bucket:
        upload_file_to_s3(product_file, args.bucket, args.bucket_prefix)
