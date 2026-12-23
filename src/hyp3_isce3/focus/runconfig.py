"""Build the isce3 focus runconfig from a production RSLC's, or from the shipped fallback."""

import logging
from pathlib import Path

import asf_search as asf
import yaml

import hyp3_isce3
from hyp3_isce3.focus.inputs import get_frame_polygon
from hyp3_isce3.names import decode_name, without_counter
from hyp3_isce3.search import search_nisar


log = logging.getLogger(__name__)


def find_production_runconfig(l0b_name: str, frame: int) -> dict | None:
    """Download the runconfig of the production RSLC focused from this L0B on this frame.

    Args:
        l0b_name: Name of the L0B granule.
        frame: Frame number.

    Returns:
        The runconfig, or None if no production RSLC on the frame used this L0B (in any version).
    """
    l0b = decode_name(l0b_name, 'L0B')
    pattern = f'NISAR_L1_*_RSLC_{l0b["cycle"]}_{l0b["track"]}_{l0b["direction"]}_{frame:03d}_*'
    try:
        results = search_nisar('L1', 'RSLC', granule_name=pattern)
    except ValueError:
        return None

    for granule in results:
        rslc_name = granule['umm']['GranuleUR']
        yaml_url = asf.granule_search(rslc_name).find_urls(pattern=r'\.rc\.yaml')[0]
        template = Path('temp.yaml')
        # asf_search skips the download if the file exists, so clear any leftover from a crashed run.
        template.unlink(missing_ok=True)
        asf.download_url(url=yaml_url, path='./', filename=template.name)
        # An RSLC frame can span two L0Bs, and a frame can have one RSLC per radar mode; keep this runconfig
        # only if the requested L0B is among its inputs. Compared without the counter, so a reissued L0B (_002)
        # finds the RSLC made from its _001.
        runconfig = yaml.safe_load(template.read_text())
        template.unlink()
        inputs = [Path(p).stem for p in runconfig['runconfig']['groups']['input_file_group']['input_file_path']]
        if without_counter(l0b_name) in [without_counter(name) for name in inputs]:
            log.info(f'Using the production runconfig of {rslc_name}')
            return runconfig
    return None


def get_template(l0b_name: str, frame: int) -> tuple[dict, bool]:
    """Get the runconfig template: production if one exists for this L0B and frame, else the fallback.

    The fallback focuses the whole L0B (its output_grid times are blank), so its frame-specific
    geometry and granule ID are filled in here from the L0B name and the track-frame database.

    Args:
        l0b_name: Name of the L0B granule.
        frame: Frame number.

    Returns:
        runconfig: The runconfig template.
        is_production: Whether the template came from a production RSLC.
    """
    runconfig = find_production_runconfig(l0b_name, frame)
    if runconfig is not None:
        return runconfig, True

    log.warning(f'No production RSLC found from {l0b_name} on frame {frame}; focusing the whole L0B.')
    fallback = Path(hyp3_isce3.__file__).parent / 'schemas' / 'focus_fallback.yaml'
    runconfig = yaml.safe_load(fallback.read_text())

    l0b = decode_name(l0b_name, 'L0B')
    groups = runconfig['runconfig']['groups']
    groups['geometry'].update(
        {
            'relative_orbit_number': int(l0b['track']),
            'frame_number': frame,
            'cycle_number': int(l0b['cycle']),
            'orbit_direction': 'Ascending' if l0b['direction'] == 'A' else 'Descending',
            'track_frame_polygon': get_frame_polygon(int(l0b['track']), frame),
        }
    )
    # Same layout as a production RSLC ID; isce3 fills the {...} tokens.
    groups['primary_executable']['composite_release_id'] = l0b['crid']
    groups['primary_executable']['partial_granule_id'] = (
        f'NISAR_L1_OD_RSLC_{l0b["cycle"]}_{l0b["track"]}_{l0b["direction"]}_{frame:03d}_{{MODE}}_{{POLE}}_A_'
        f'{{StartDateTime}}_{{EndDateTime}}_{l0b["crid"]}_N_{{C}}_A_001'
    )
    # The L0B input stays in the template so the caller reads it the same way as a production one.
    groups['input_file_group']['input_file_path'] = [f'{l0b_name}.h5']
    return runconfig, False


def get_config(runconfig: dict, l0b_paths: list[str], ancillaries: dict, dem_path: str, gpu: bool = True) -> Path:
    """Create the focus runconfig from a production (or fallback) RSLC runconfig.

    The template supplies every processing setting, the frame geometry and output times, and the
    release metadata. Only the fields that differ for our run are overwritten: input and ancillary
    paths, output locations, the ASF on-demand identity, and the GPU switch.

    Args:
        runconfig: The runconfig template (from :func:`get_template`), changed in place.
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
        'qa_output_dir': 'output',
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
