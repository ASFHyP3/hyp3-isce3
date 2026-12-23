"""Build the isce3 focus runconfig from a template: production's runconfig, or the fallback's."""

import logging
from pathlib import Path

import yaml


log = logging.getLogger(__name__)


def get_config(runconfig: dict, l0b_paths: list[str], ancillaries: dict, dem_path: str, gpu: bool = True) -> Path:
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
