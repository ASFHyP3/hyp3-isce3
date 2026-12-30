"""Build the isce3 GUNW runconfig, kept apart from process.py so the focus workflow can use it without the InSAR stack."""

import logging
import re
from pathlib import Path

import asf_search as asf
import yaml

import hyp3_isce3
from hyp3_isce3.names import decode_name
from hyp3_isce3.search import search_nisar


asf.constants.INTERNAL.CMR_TIMEOUT = 90


log = logging.getLogger(__name__)

# Science targets in the names of production's GUNW parameter sets, and in the names of our shipped runconfigs.
TARGETS = {'solid_earth': 'solid_earth', 'mountain_glaciers': 'mountain_glacier', 'ice_sheets': 'ice_sheet'}

# Runconfig settings a user may override with --runconfig-overrides: key path under runconfig.groups ->
# allowed values. Keep this to settings that do not change the run time.
RUNCONFIG_OVERRIDES: dict[str, list] = {
    # False runs rubbersheet from the interpolated dense offsets; True fits a polynomial to them
    'processing.rubbersheet.polyfitting.enabled': [True, False],
}


def get_config(
    reference_path: str,
    secondary_path: str,
    reference_orbit: str,
    secondary_orbit: str,
    reference_tropo: str,
    secondary_tropo: str,
    dem_path: str,
    tec_path: str,
    watermask: str,
    runconfig: dict,
    subset_utm: tuple[float, float, float, float] | None = None,
    output_epsg: int | None = None,
) -> Path:
    """Create a configuration file for isce3 from a production GUNW runconfig.

    The production runconfig (from :func:`get_gunw_template`) supplies every processing setting and
    the release metadata (CRID, product versions, DOIs). Only the fields that differ for our run
    are overwritten: input and ancillary paths, the ASF on-demand identity, the granule ID
    pattern for this pair, and (for subsets) the output grid.

    Args:
        reference_path: Path of the reference scene.
        secondary_path: Path of the secondary scene.
        reference_orbit: Path of the reference orbit.
        secondary_orbit: Path of the secondary orbit.
        reference_tropo: Path of the ECMWF file for the reference scene.
        secondary_tropo: Path of the ECMWF file for the secondary scene.
        dem_path: Path of the DEM file.
        tec_path: Path of the TEC file for the reference scene.
        watermask: Path of the water mask file.
        runconfig: The template runconfig (from :func:`get_gunw_template`), edited in place.
        subset_utm: Optional (xmin, ymin, xmax, ymax) output box in UTM meters.
        output_epsg: EPSG code of ``subset_utm``; written into the geocode blocks so the corners and projection stay consistent.
            Without a subset it fills only a blank output_epsg (as in the fallback runconfig).

    Returns:
        yaml_file: Path of the configuration file.
    """
    groups = runconfig['runconfig']['groups']

    # Production runconfigs (isce3 0.25.16) write the unwrap mask_type as one value; the pinned
    # isce3's schema takes a list, so wrap a single value.
    mask = groups.get('processing', {}).get('phase_unwrap', {}).get('preprocess_wrapped_phase', {}).get('mask', {})
    if isinstance(mask.get('mask_type'), str):
        mask['mask_type'] = [mask['mask_type']]

    # Rebuild the input and ancillary groups from our files so none of production's job-local
    # paths can leak through; only the ancillary descriptions are carried over.
    groups['input_file_group'] = {
        'reference_rslc_file': reference_path,
        'secondary_rslc_file': secondary_path,
        **{f'qa_{p}_input_file': f'output/{p.upper()}_product.h5' for p in ('rifg', 'runw', 'gunw')},
    }
    descriptions = {
        key: value
        for key, value in groups.get('dynamic_ancillary_file_group', {}).items()
        if key.endswith('_description')
    }
    groups['dynamic_ancillary_file_group'] = {
        'dem_file': dem_path,
        'water_mask_file': watermask,
        'orbit_files': {'reference_orbit_file': reference_orbit, 'secondary_orbit_file': secondary_orbit},
        'troposphere_weather_model_files': {
            'reference_troposphere_file': reference_tropo,
            'secondary_troposphere_file': secondary_tropo,
        },
        'tec_file': tec_path,
        **descriptions,
    }
    # Output and scratch locations are ours too, relative to the working directory.
    groups['product_path_group'] = {
        'product_path': 'output',
        'scratch_path': 'scratch',
        'sas_output_file': 'output/product.h5',
        'product_counter': 1,
        'qa_output_dir': 'qa_insar',
    }

    # Keep production's CRID, product versions, and DOIs; label the product as ASF on-demand.
    executable = groups['primary_executable']
    # Write RIFG and RUNW alongside the GUNW as output/<PRODUCT>_product.h5 (with 'GUNW' alone,
    # isce3 puts them in scratch and the GUNW at sas_output_file), which process_isce3 expects.
    executable['product_type'] = 'RIFG_RUNW_GUNW'
    # isce3 records 'OD' (on-demand) as processingType 'Custom'; production's 'PR' would read 'Nominal'.
    executable['processing_type'] = 'OD'
    executable['processing_center'] = 'A'
    # isce3 fills the {...} tokens; the rest identifies this pair (reference cycle, track,
    # direction, frame, secondary cycle) and the release, as in a production GUNW name.
    reference, secondary = decode_name(reference_path, 'RSLC'), decode_name(secondary_path, 'RSLC')
    crid, accuracy, coverage = reference['crid'], reference['accuracy'], reference['coverage']
    # A subset covers only part of the frame, so mark it partial ('P') per the NISAR naming convention.
    if subset_utm:
        coverage = 'P'
    # Keep the template's CRID, as production names a GUNW by the release that made it, not its RSLCs'.
    # Fall back to the reference RSLC's release if the template carries no CRID.
    executable['composite_release_id'] = executable.get('composite_release_id') or crid
    # isce3 names the mode after the narrower frequency A bandwidth, but has no code for 5 MHz and
    # writes 'nan', so name that one here in the same pattern (e.g. 4000 for 40 MHz, 0500 for 5 MHz).
    mode = '0500' if 5 in (reference['bandwidth_mhz'], secondary['bandwidth_mhz']) else '{MODE}'
    executable['partial_granule_id'] = (
        f'NISAR_{{Level}}_OD_{{ProductType}}_{reference["cycle"]}_{reference["track"]}_'
        f'{reference["direction"]}_{reference["frame"]}_{secondary["cycle"]}_{mode}_{{PO}}_'
        '{RefStartDateTime}_{RefEndDateTime}_{SecStartDateTime}_{SecEndDateTime}_'
        f'{executable["composite_release_id"]}_{accuracy}_{coverage}_A_001'
    )

    # Pin the geocode and radar_grid_cubes output grids to the AOI and projection.
    # The RSLC crop carries a margin, so this geocode box is the final crop.
    if subset_utm:
        xmin, ymin, xmax, ymax = subset_utm
        for block in ('geocode', 'radar_grid_cubes'):
            grid = groups['processing'].setdefault(block, {})
            grid['output_epsg'] = output_epsg
            grid['top_left'] = {'x_abs': xmin, 'y_abs': ymax}
            grid['bottom_right'] = {'x_abs': xmax, 'y_abs': ymin}
    elif groups['processing'].get('geocode', {}).get('output_epsg') is None:
        # Only the fallback runconfig has a blank geocode projection, and isce3 would otherwise take
        # the DEM's lat/lon EPSG; use the scene's UTM zone (isce3 copies it to radar_grid_cubes).
        groups['processing'].setdefault('geocode', {})['output_epsg'] = output_epsg

    yaml_file = Path('insar.yaml')
    yaml_file.write_text(yaml.safe_dump(runconfig, sort_keys=False))
    return yaml_file


def get_gunw_template(frame: str, bandwidth_mhz: int) -> dict:
    """Read a production GUNW runconfig for a frame and bandwidth, or a fallback when there is none.

    Production parameter sets (multilook looks, dense offsets, ionosphere filter) differ by the
    frequency A bandwidth and by the frame's science target (solid earth, mountain glaciers or ice
    sheets), and one frame can hold GUNWs of several bandwidths. So only a GUNW of the pair's own
    bandwidth is used as the template. Without one, a shipped runconfig of the pair's bandwidth and
    the frame's target is used: the target is read from a production GUNW of another bandwidth on
    the frame, or without any, guessed from the polarization of the frame's production RSLCs.

    The subset focus calls this too, so it snaps to the same multilook looks this workflow will use.

    Args:
        frame: track_direction_frame of the frame, e.g. '085_D_069'.
        bandwidth_mhz: Frequency A bandwidth of the pair in MHz, e.g. 40.

    Returns:
        runconfig: The template runconfig.
    """
    try:
        results = search_nisar('L2', 'GUNW', granule_name=f'*{frame}*')
    except ValueError:
        results = []
    # The frame's GUNWs, newest release first, and those of this bandwidth.
    gunws = [result['umm']['GranuleUR'] for result in results]
    same_bandwidth = [gunw for gunw in gunws if decode_name(gunw, 'GUNW')['bandwidth_mhz'] == bandwidth_mhz]

    production = ''
    if gunws:
        # Download the runconfig of a GUNW of this bandwidth, or else of any GUNW on the frame.
        res = asf.granule_search((same_bandwidth or gunws)[0])
        yaml_url = res.find_urls(pattern=r'.yaml')[0]
        tmp_yaml = Path('temp.yaml')
        # asf_search skips the download if the file exists, so clear any leftover from a failed run.
        tmp_yaml.unlink(missing_ok=True)
        asf.download_url(url=yaml_url, path='./', filename=tmp_yaml.name)
        production = tmp_yaml.read_text()
        tmp_yaml.unlink()
    if same_bandwidth:
        return yaml.safe_load(production)

    # No production GUNW of this bandwidth on the frame; use a shipped runconfig instead.
    # A production runconfig names its parameter set in a comment, e.g. ..._INSAR_20000101_ice_sheets_fast_cpu_40_05_...
    named = re.search(r'NISAR_ParameterSet_INSAR_\d+_([a-z]+_[a-z]+)_', production)
    if named and named.group(1) in TARGETS:
        target = TARGETS[named.group(1)]
    else:
        # No GUNW on the frame names a target. Production's ice sheet modes are HH only at 40 and 77 MHz
        # (SH in an RSLC name), so the frame is an ice sheet one if its production RSLCs of this bandwidth are.
        try:
            rslcs = [
                decode_name(rslc['umm']['GranuleUR'], 'RSLC')
                for rslc in search_nisar('L1', 'RSLC', granule_name=f'*{frame}*')
            ]
        except ValueError:
            rslcs = []
        polarizations = {rslc['polarizations'][:2] for rslc in rslcs if rslc['bandwidth_mhz'] == bandwidth_mhz}
        target = 'ice_sheet' if polarizations == {'SH'} and bandwidth_mhz in (40, 77) else 'solid_earth'
    schemas = Path(hyp3_isce3.__file__).parent / 'schemas'
    # The file for this bandwidth and target, else another target of this bandwidth, else the 40 MHz one
    # (production has no parameter set for some bandwidths, e.g. 5 MHz has only a solid earth file of ours).
    names = [f'gunw_{bandwidth_mhz:02d}MHz_{name}.yaml' for name in (target, 'solid_earth', 'ice_sheet')] + [
        'gunw_40MHz_solid_earth.yaml'
    ]
    fallback = next(schemas / name for name in names if (schemas / name).exists())
    log.warning(f'No production {bandwidth_mhz} MHz GUNW found for frame {frame}; using {fallback.name}.')
    return yaml.safe_load(fallback.read_text())


def fit_template_to_rslcs(
    runconfig: dict,
    reference: dict[str, list[str]],
    secondary: dict[str, list[str]],
    polarizations: list[str] | None = None,
) -> None:
    """Set the template to what both RSLCs hold: their frequency A polarizations, and frequency B or not.

    A template comes from another pair (or the fallback), so its frequency A polarizations are that
    pair's, e.g. HH for a pair that holds only VV. An interferogram needs the same polarization in
    both scenes, so the polarizations the two RSLCs share replace the template's list, limited to the
    requested ones if any.

    The ionosphere correction is turned off when its method needs a frequency B that either RSLC lacks.

    Args:
        runconfig: The GUNW runconfig template, edited in place.
        reference: Reference RSLC polarizations per frequency group, from get_polarizations.
        secondary: Secondary RSLC polarizations per frequency group, from get_polarizations.
        polarizations: Only process these frequency A polarizations; None processes every shared one.

    Raises:
        ValueError: When the RSLCs share no frequency A polarization, or lack a requested one.
    """
    processing = runconfig['runconfig']['groups']['processing']

    # Frequency A polarizations both RSLCs hold, in isce3's (sorted) order.
    common = sorted(set(reference.get('frequencyA', [])) & set(secondary.get('frequencyA', [])))
    if not common:
        raise ValueError(
            f'The RSLCs share no frequency A polarization: the reference holds '
            f'{reference.get("frequencyA", [])} and the secondary holds {secondary.get("frequencyA", [])}'
        )
    if polarizations:
        missing = sorted(set(polarizations) - set(common))
        if missing:
            raise ValueError(
                f'--polarizations asks for {missing}, but the frequency A ones both RSLCs hold are {common}'
            )
        common = sorted(set(polarizations))
    log.info(f'Processing frequency A {common}.')
    input_subset = processing.setdefault('input_subset', {})
    input_subset['list_of_frequencies'] = {**(input_subset.get('list_of_frequencies') or {}), 'A': common}

    # These two methods compare frequency A with frequency B; isce3 stops if either RSLC has no frequency B.
    ionosphere = processing.get('ionosphere_phase_correction') or {}
    needs_frequency_b = ionosphere.get('spectral_diversity') in ('main_side_band', 'main_diff_ms_band')
    has_frequency_b = reference.get('frequencyB') and secondary.get('frequencyB')
    if ionosphere.get('enabled', True) and needs_frequency_b and not has_frequency_b:
        log.warning('An RSLC has no frequency B, so the GUNW will have no ionosphere correction.')
        ionosphere['enabled'] = False


def get_processed_polarizations(runconfig: dict) -> tuple[dict[str, list[str]], list[str] | None]:
    """Read the polarizations the runconfig's steps read, for the pre-crop check and the crop.

    Args:
        runconfig: A GUNW runconfig.

    Returns:
        processed: Frequency letter -> polarizations both RSLCs must hold: those under
            input_subset.list_of_frequencies plus, when the ionosphere correction is enabled, the
            ones it lists for itself. A frequency listed without polarizations maps to an empty
            list (isce3 then processes all of them). Empty when input_subset lists no frequency
            (isce3 then processes every one).
        keep: Polarizations for the crop to keep, or None to keep them all (some frequency is
            processed whole).
    """
    processing = runconfig['runconfig']['groups']['processing']
    listed = (processing.get('input_subset') or {}).get('list_of_frequencies') or {}
    processed = {letter: list(pols or []) for letter, pols in listed.items()}
    if not processed:
        return processed, None
    whole = not all(processed.values())
    keep = {pol for pols in processed.values() for pol in pols}
    ionosphere = processing.get('ionosphere_phase_correction') or {}
    if ionosphere.get('enabled', True):
        ionosphere_listed = ionosphere.get('list_of_frequencies') or {}
        # The ionosphere step can read polarizations the main run does not, e.g. a frequency B side band.
        for letter, pols in ionosphere_listed.items():
            if pols and processed.get(letter) != []:
                processed[letter] = sorted({*processed.get(letter, []), *pols})
                keep.update(pols)
        # For a band it lists no polarizations for, isce3 uses the main run's frequency A co-pols. When
        # there are none (a cross-pol run) it uses every co-pol both RSLCs hold, so the crop keeps those.
        co_pols = {'HH', 'VV'}
        if not (ionosphere_listed.get('A') and ionosphere_listed.get('B')) and not co_pols & set(listed.get('A') or []):
            keep |= co_pols
    return processed, None if whole else sorted(keep)


def check_polarizations(
    reference: dict[str, list[str]], secondary: dict[str, list[str]], listed: dict[str, list[str]]
) -> None:
    """Check that both RSLCs hold the polarizations the runconfig processes.

    Where the runconfig lists polarizations for a frequency, each must be in both RSLCs. Where it
    lists none, isce3 processes every polarization, so both RSLCs must hold the same ones.

    Args:
        reference: Reference RSLC polarizations per frequency group, from get_polarizations.
        secondary: Secondary RSLC polarizations per frequency group, from get_polarizations.
        listed: The runconfig's polarizations per frequency letter, from get_processed_polarizations.

    Raises:
        ValueError: When a processed polarization is missing from either RSLC.
    """
    # With no frequencies listed, isce3 processes every frequency of the reference.
    for letter in listed or [frequency[-1] for frequency in reference]:
        reference_pols = reference.get(f'frequency{letter}', [])
        secondary_pols = secondary.get(f'frequency{letter}', [])
        wanted = listed.get(letter)
        if wanted:
            for pol in wanted:
                if pol not in reference_pols or pol not in secondary_pols:
                    raise ValueError(
                        f'The runconfig processes frequency{letter} {pol}, but the reference holds '
                        f'{reference_pols} and the secondary holds {secondary_pols}'
                    )
        elif sorted(reference_pols) != sorted(secondary_pols):
            raise ValueError(
                f'The runconfig processes every frequency{letter} polarization, but the reference holds '
                f'{reference_pols} and the secondary holds {secondary_pols}'
            )


def parse_runconfig_overrides(items: list[list[str]] | None) -> dict[str, object]:
    """Check --runconfig-overrides against the allowed settings and return them as key -> value.

    Args:
        items: The argparse value of --runconfig-overrides (type nullable_list, nargs '*'):
            strings formatted like key.path=value, the value written as yaml.

    Returns:
        overrides: Runconfig key path under runconfig.groups -> the value to set.

    Raises:
        ValueError: When a key is not in RUNCONFIG_OVERRIDES or its value is not one it allows.
    """
    overrides = {}
    for item in [item for sublist in items or [] for item in sublist]:
        key, _, text = item.partition('=')
        value = yaml.safe_load(text)
        if key not in RUNCONFIG_OVERRIDES:
            raise ValueError(f'{key} cannot be overridden; the settings that can are {sorted(RUNCONFIG_OVERRIDES)}')
        # compare the type too, so 1 does not pass for True
        if not any(type(value) is type(allowed) and value == allowed for allowed in RUNCONFIG_OVERRIDES[key]):
            raise ValueError(f'{key} cannot be set to {text!r}; allowed values are {RUNCONFIG_OVERRIDES[key]}')
        overrides[key] = value
    return overrides


def apply_runconfig_overrides(runconfig: dict, overrides: dict[str, object]) -> None:
    """Set the overrides in the production runconfig, in place, before any step reads it.

    Args:
        runconfig: The template runconfig (from :func:`get_gunw_template`), edited in place.
        overrides: Runconfig key path under runconfig.groups -> value, from :func:`parse_runconfig_overrides`.
    """
    for key, value in overrides.items():
        *parents, leaf = key.split('.')
        # walk down to the group holding the setting, creating groups the production runconfig leaves out
        group = runconfig['runconfig']['groups']
        for name in parents:
            group = group.setdefault(name, {})
        group[leaf] = value
        log.info(f'Runconfig override: {key} = {value}')
