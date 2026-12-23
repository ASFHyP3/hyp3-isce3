"""Focus a frame the way production did: from the runconfig of its production RSLC.

That runconfig gives the settings, names the ancillary files, lists the L0Bs and gives the output times;
:func:`production_inputs` collects them. A frame with no production RSLC goes through fallback.py instead.
"""

import logging
from datetime import datetime
from pathlib import Path

import asf_search as asf
import earthaccess
import yaml

from hyp3_isce3.names import decode_name, without_counter
from hyp3_isce3.search import find_l0b, find_newest_l0b_reissue, search_nisar


log = logging.getLogger(__name__)

# CMR collection holding each ancillary runconfig field, for files the runconfig names.
ANCILLARY_COLLECTIONS = {
    'orbit': 'NISAR_OE',
    'pointing': 'NISAR_RP',
    'external_calibration': 'NISAR_ANC_AUX',
    'internal_calibration': 'NISAR_ANC_AUX',
    'antenna_pattern': 'NISAR_ANC_AUX',
}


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


def get_ancillary_by_name(short_name: str, filename: str) -> str:
    """Download one ancillary file by its file name (the granule is named by the file's stem)."""
    results = earthaccess.search_data(short_name=short_name, granule_ur=Path(filename).stem)
    files = [f for f in earthaccess.download(results) if Path(f).name == Path(filename).name]
    if not files:
        raise RuntimeError(f'{filename} not found in {short_name}')
    return str(files[0])


def get_named_ancillaries(ancillary_group: dict) -> dict:
    """Download the ancillary files a production runconfig names, so the focus matches production.

    Args:
        ancillary_group: The runconfig's dynamic_ancillary_file_group.

    Returns:
        Local path of each ancillary file, keyed by runconfig field; fields the runconfig leaves blank stay None.
    """
    paths = {}
    for field, short_name in ANCILLARY_COLLECTIONS.items():
        filename = ancillary_group.get(field)
        paths[field] = get_ancillary_by_name(short_name, Path(filename).name) if filename else None
    return paths


def find_production_l0bs(l0b_name: str, production_names: list[str]) -> list[earthaccess.DataGranule]:
    """Find the L0Bs a production runconfig lists, for a focus of the named L0B.

    The named L0B is used at the version given, and each other at its newest reissue, which production
    may not have used.

    Args:
        l0b_name: Name of the L0B granule the focus was asked for.
        production_names: Names of the L0Bs the production runconfig lists, in its order.

    Returns:
        The L0B granules, in the runconfig's order.
    """
    return [
        find_l0b(l0b_name) if without_counter(name) == without_counter(l0b_name) else find_newest_l0b_reissue(name)
        for name in production_names
    ]


def production_inputs(
    l0b_name: str, frame: int
) -> tuple[dict, dict, list[earthaccess.DataGranule], tuple[datetime, datetime]] | None:
    """Everything a focus takes from the production RSLC's runconfig, or None when the frame has none.

    Args:
        l0b_name: Name of the L0B granule.
        frame: Frame number to focus.

    Returns:
        runconfig: The production runconfig, the template of ours.
        ancillaries: Local path of each ancillary file it names, keyed by runconfig field.
        l0b_granules: The L0Bs it lists, in its order.
        frame_times: Its output start and end times (UTC).
    """
    runconfig = find_production_runconfig(l0b_name, frame)
    if runconfig is None:
        return None
    groups = runconfig['runconfig']['groups']
    ancillaries = get_named_ancillaries(groups['dynamic_ancillary_file_group'])
    production_names = [Path(path).stem for path in groups['input_file_group']['input_file_path']]
    l0b_granules = find_production_l0bs(l0b_name, production_names)
    output_grid = groups['processing']['output_grid']
    return runconfig, ancillaries, l0b_granules, (output_grid['start_time'], output_grid['end_time'])
