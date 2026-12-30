"""Build the isce3 GCOV runconfig from the production runconfig of the frame, or the shipped fallback."""

import logging
from pathlib import Path

import asf_search as asf
import yaml

import hyp3_isce3
from hyp3_isce3.names import decode_name
from hyp3_isce3.search import search_nisar


log = logging.getLogger(__name__)


def get_config(
    rslc_path: str,
    orbit_path: str | None,
    dem_path: str,
    tec_path: str | None,
    runconfig: dict,
    frequencies: list[str] | None,
    subset_utm: tuple[float, float, float, float] | None = None,
    output_epsg: int | None = None,
    polarizations: list[str] | None = None,
) -> Path:
    """Create a configuration file for isce3 from a production GCOV runconfig.

    The production runconfig (from :func:`get_gcov_template`) supplies every processing setting and
    the release metadata (CRID, product versions, DOIs). Only the fields that differ for our run
    are overwritten: input and ancillary paths, the ASF on-demand identity, the granule ID
    pattern for this scene, and (for subsets) the output grid.

    Args:
        rslc_path: Path of the RSLC scene.
        orbit_path: Path of the orbit.
        dem_path: Path of the DEM file.
        tec_path: Path of the TEC file for the scene, or None to run without the TEC correction.
        runconfig: The template runconfig (from :func:`get_gcov_template`); changed in place.
        frequencies: Frequencies to process ('A' and/or 'B'), or None for every frequency the RSLC holds.
        subset_utm: Optional (xmin, ymin, xmax, ymax) output box in UTM meters.
        output_epsg: EPSG code of ``subset_utm``; written into the geocode blocks so the corners and projection stay consistent.
            Without a subset it fills only a blank output_epsg (as in the fallback runconfig).
        polarizations: The desired polarizations to process.

    Returns:
        yaml_file: Path of the configuration file.
    """
    groups = runconfig['runconfig']['groups']

    # Rebuild the input and ancillary groups from our files so none of production's job-local
    # paths can leak through; only the ancillary descriptions are carried over.
    groups['input_file_group'] = {
        'input_file_path': rslc_path,
    }
    descriptions = {
        key: value
        for key, value in groups.get('dynamic_ancillary_file_group', {}).items()
        if key.endswith('_description')
    }
    groups['dynamic_ancillary_file_group'] = {
        'dem_file': dem_path,
        'orbit_file': orbit_path,
        'tec_file': tec_path,
        **descriptions,
    }
    # Output and scratch locations are ours too, relative to the working directory.
    groups['product_path_group'] = {
        'product_path': 'output',
        'scratch_path': 'scratch',
        'sas_output_file': 'output/gcov.h5',
        'product_counter': 1,
        'qa_output_dir': 'qa_gcov',
    }

    # A blank list has isce3 process every frequency and polarization of the RSLC, as production does.
    list_of_frequencies = {freq: polarizations or None for freq in frequencies} if frequencies else None
    groups['processing']['input_subset']['list_of_frequencies'] = list_of_frequencies

    # Keep production's CRID, product versions, and DOIs; label the product as ASF on-demand.
    executable = groups['primary_executable']
    executable['product_type'] = 'GCOV'
    # isce3 records 'OD' (on-demand) as processingType 'Custom'; production's 'PR' would read 'Nominal'.
    executable['processing_type'] = 'OD'
    executable['processing_center'] = 'A'
    # isce3 fills the {...} tokens; the rest identifies this scene (cycle, track, direction, frame,
    # data source) and the release, as in a production GCOV name.
    rslc = decode_name(rslc_path, 'RSLC')
    crid, accuracy, coverage = rslc['crid'], rslc['accuracy'], rslc['coverage']
    # A subset covers only part of the frame, so mark it partial ('P') per the NISAR naming convention.
    if subset_utm:
        coverage = 'P'
    # Keep the template's CRID: production stamps a product with the release that made it, not its RSLC's,
    # and the template's release is the one whose settings this run uses. Fall back to the RSLC's release
    # if the template carries no CRID.
    executable['composite_release_id'] = executable.get('composite_release_id') or crid
    executable['partial_granule_id'] = (
        f'NISAR_L2_OD_GCOV_{rslc["cycle"]}_{rslc["track"]}_'
        f'{rslc["direction"]}_{rslc["frame"]}_{{MODE}}_{{POLE}}_{rslc["source"]}_'
        '{StartDateTime}_{EndDateTime}_'
        f'{executable["composite_release_id"]}_{accuracy}_{coverage}_A_001'
    )

    # Pin the geocode and radar_grid_cubes output grids to the AOI and projection.
    # The RSLC crop carries a margin, so this geocode box is the final crop.
    geocode = groups['processing'].setdefault('geocode', {})
    if subset_utm:
        xmin, ymin, xmax, ymax = subset_utm
        for block in ('geocode', 'radar_grid_cubes'):
            grid = groups['processing'].setdefault(block, {})
            grid['output_epsg'] = output_epsg
            grid['top_left'] = {'x_abs': xmin, 'y_abs': ymax}
            grid['bottom_right'] = {'x_abs': xmax, 'y_abs': ymin}
    elif geocode.get('output_epsg') is None:
        # Only the fallback runconfig has a blank geocode projection, and isce3 would otherwise take
        # the DEM's lat/lon EPSG; use the scene's UTM zone (isce3 copies it to radar_grid_cubes).
        geocode['output_epsg'] = output_epsg
    if geocode.get('x_snap') is None:
        # Production grids sit on multiples of the coarsest posting (80 m). The fallback runconfig has no
        # frame grid for the subset box to snap to, so have isce3 snap the grid to those multiples itself.
        # On a production template the corners are already there and this changes nothing.
        postings = geocode['output_posting'].values()
        geocode['x_snap'] = max(posting['x_posting'] for posting in postings)
        geocode['y_snap'] = max(posting['y_posting'] for posting in postings)

    yaml_file = Path('gcov.yaml')
    yaml_file.write_text(yaml.safe_dump(runconfig, sort_keys=False))
    return yaml_file


def get_gcov_template(frame: str, bandwidth_mhz: int) -> dict:
    """Read a production GCOV runconfig for a frame and bandwidth, or a shipped fallback when there is none.

    Production GCOV settings differ by the frequency A bandwidth (the frequency A posting is 10 m at 40 MHz,
    20 m at 20 and 77 MHz, and 80 m with no frequency A), and one frame can hold GCOVs of several bandwidths.
    So only a GCOV of the RSLC's own bandwidth is used as the template. Without one, the shipped runconfig of
    that bandwidth is used (schemas/gcov_<bandwidth>MHz.yaml, each a production runconfig of that bandwidth).

    Args:
        frame: track_direction_frame of the frame, e.g. '085_D_069'.
        bandwidth_mhz: Frequency A bandwidth of the RSLC in MHz, e.g. 40 (0 = no frequency A).

    Returns:
        runconfig: The template runconfig.
    """
    try:
        results = search_nisar('L2', 'GCOV', granule_name=f'*{frame}*')
    except ValueError:
        results = []
    # The frame's GCOVs of this bandwidth, newest release first.
    gcovs = [result['umm']['GranuleUR'] for result in results]
    same_bandwidth = [gcov for gcov in gcovs if decode_name(gcov, 'GCOV')['bandwidth_mhz'] == bandwidth_mhz]
    if not same_bandwidth:
        # No production GCOV of this bandwidth on the frame; use the shipped runconfig of the bandwidth instead.
        # An RSLC with no frequency A (bandwidth 0) holds only the 5 MHz band, so it takes the 5 MHz file.
        fallback = Path(hyp3_isce3.__file__).parent / 'schemas' / f'gcov_{bandwidth_mhz or 5:02d}MHz.yaml'
        log.warning(f'No production {bandwidth_mhz} MHz GCOV found for frame {frame}; using {fallback.name}.')
        return yaml.safe_load(fallback.read_text())
    res = asf.granule_search(same_bandwidth[0])
    yaml_url = res.find_urls(pattern=r'.yaml')[0]
    tmp_yaml = Path('temp.yaml')
    # asf_search skips the download if the file exists, so clear any leftover from a failed run.
    tmp_yaml.unlink(missing_ok=True)
    asf.download_url(url=yaml_url, path='./', filename=tmp_yaml.name)
    runconfig = yaml.safe_load(tmp_yaml.read_text())
    tmp_yaml.unlink()
    return runconfig
