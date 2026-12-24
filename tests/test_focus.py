"""Tests for the focus runconfig and polarization choice (hyp3_isce3.focus)."""

import contextlib
import subprocess
import sys
from pathlib import Path
from typing import ClassVar

import h5py
import pytest
import yaml
from nisar.mixed_mode import PolChannelSet

import hyp3_isce3
from hyp3_isce3.focus import process, runconfig
from hyp3_isce3.focus.process import only_polarizations, run_focus
from hyp3_isce3.focus.runconfig import get_config


L0B = 'NISAR_L0_PR_RRSD_032_128_D_161S_20261009T021028_20261009T021116_P05023_F_J_001'
FALLBACK = Path(hyp3_isce3.__file__).parent / 'schemas' / 'focus_fallback.yaml'
ANCILLARIES = {
    'orbit': 'ORB.xml',
    'pointing': 'RP.xml',
    'external_calibration': 'EXT.yaml',
    'internal_calibration': 'INT.h5',
    'antenna_pattern': 'ANT.h5',
}


def test_get_config_production_template(tmp_path):
    # Production template: frame times and track-frame geometry pass through; job paths and identity are ours.
    template = yaml.safe_load(FALLBACK.read_text())
    groups = template['runconfig']['groups']
    groups['processing']['output_grid'].update(
        {'start_time': '2026-10-09T02:10:32Z', 'end_time': '2026-10-09T02:10:40Z'}
    )

    with contextlib.chdir(tmp_path):
        yaml_path = get_config(template, [f'{L0B}.h5'], ANCILLARIES, 'dem.tif')
        groups = yaml.safe_load(yaml_path.read_text())['runconfig']['groups']

    assert groups['input_file_group']['input_file_path'] == [f'{L0B}.h5']
    anc = groups['dynamic_ancillary_file_group']
    assert anc['dem_file'] == 'dem.tif'
    assert all(anc[k] == v for k, v in ANCILLARIES.items())
    assert 'corner_reflector_file' not in anc
    assert anc['dem_file_description'].startswith('Modified Copernicus Digital Elevation Model')
    assert groups['product_path_group']['sas_output_file'] == 'output/rslc.h5'

    exe = groups['primary_executable']
    assert (exe['processing_type'], exe['processing_center']) == ('OD', 'A')
    assert exe['partial_granule_id'] == (
        'NISAR_L1_OD_RSLC_033_139_A_024_{MODE}_{POLE}_A_{StartDateTime}_{EndDateTime}_P05036_N_{C}_A_001'
    )
    assert groups['worker']['gpu_enabled'] is True
    assert groups['processing']['output_grid']['start_time'] == '2026-10-09T02:10:32Z'
    assert groups['geometry']['frame_number'] == 24

    # --gpu false switches isce3 to its CPU path.
    with contextlib.chdir(tmp_path):
        yaml_path = get_config(template, [f'{L0B}.h5'], ANCILLARIES, 'dem.tif', gpu=False)
        assert yaml.safe_load(yaml_path.read_text())['runconfig']['groups']['worker']['gpu_enabled'] is False


def test_get_template_fallback(monkeypatch):
    # No production RSLC: the shipped template gets this L0B's frame geometry and an OD granule ID.
    monkeypatch.setattr(runconfig, 'find_production_runconfig', lambda name, frame: None)
    monkeypatch.setattr(runconfig, 'get_frame_polygon', lambda track, frame: '{"type": "Polygon"}')

    template, is_production = runconfig.get_template(L0B, 77)
    groups = template['runconfig']['groups']

    assert not is_production
    assert groups['input_file_group']['input_file_path'] == [f'{L0B}.h5']
    geometry = groups['geometry']
    assert (geometry['relative_orbit_number'], geometry['frame_number'], geometry['cycle_number']) == (128, 77, 32)
    assert geometry['orbit_direction'] == 'Descending'
    assert geometry['track_frame_polygon'] == '{"type": "Polygon"}'
    assert groups['primary_executable']['partial_granule_id'].startswith('NISAR_L1_OD_RSLC_032_128_D_077_')
    # The whole L0B is focused, so the frame-specific output times stay blank.
    assert groups['processing']['output_grid']['start_time'] is None
    assert groups['processing']['output_grid']['end_time'] is None


class FakeRaw:
    """Stands in for an L0B reader: dual-pol HH/HV in both frequencies, as on the T120 L0Bs."""

    polarizations: ClassVar[dict[str, list[str]]] = {'A': ['HH', 'HV'], 'B': ['HH', 'HV']}

    def getChirpParameters(self, freq_id, tx):
        # center frequency, sample rate, chirp slope, duration: 20 MHz on A, 5 MHz on B
        return (1.2575e9, 24e6, 20e6 / 40e-6, 40e-6) if freq_id == 'A' else (1.2875e9, 6e6, 5e6 / 40e-6, 40e-6)


def test_only_polarizations_keeps_hh_in_both_frequencies():
    with only_polarizations(['HH']):
        mode = PolChannelSet.from_raw(FakeRaw())
    assert sorted((c.freq_id, c.pol) for c in mode) == [('A', 'HH'), ('B', 'HH')]
    # the original reader comes back after the focus
    assert len(PolChannelSet.from_raw(FakeRaw())) == 4


def test_only_polarizations_none_keeps_everything():
    with only_polarizations(None):
        assert len(PolChannelSet.from_raw(FakeRaw())) == 4


def test_only_polarizations_missing_pol_raises():
    with only_polarizations(['VV']), pytest.raises(ValueError, match='VV'):
        PolChannelSet.from_raw(FakeRaw())
    assert len(PolChannelSet.from_raw(FakeRaw())) == 4


def test_fallback_runconfig_fits_the_isce3_schema(tmp_path):
    # isce3's focus does not check its runconfig against the schema it ships, so a field isce3 renamed or
    # dropped would be ignored without a word. Check it here instead.
    from datetime import UTC, datetime

    import yamale
    from nisar.workflows import helpers

    template = yaml.safe_load(FALLBACK.read_text())
    # The fallback leaves the output times blank; the workflow fills them from the frame polygon.
    template['runconfig']['groups']['processing']['output_grid'].update(
        {
            'start_time': datetime(2026, 10, 9, 2, 10, 32, tzinfo=UTC),
            'end_time': datetime(2026, 10, 9, 2, 10, 40, tzinfo=UTC),
        }
    )
    with contextlib.chdir(tmp_path):
        yaml_path = get_config(template, [f'{L0B}.h5'], ANCILLARIES, 'dem.tif')
        schema = yamale.make_schema(f'{helpers.WORKFLOW_SCRIPTS_DIR}/schemas/focus.yaml', parser='ruamel')
        results = yamale.validate(schema, yamale.make_data(str(yaml_path), parser='ruamel'), _raise_error=False)
    errors = sorted(error.split(':')[0] for result in results for error in result.errors)
    # Two fields differ from the schema on purpose: our on-demand label 'OD', and no SAS config file.
    assert errors == [
        'runconfig.groups.primary_executable.processing_type',
        'runconfig.groups.product_path_group.sas_config_file',
    ]


def test_run_focus_releases_the_rslc_for_other_processes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Like isce3's focus, write the RSLC and never close it, here kept alive by a reference.
    left_open = []

    def fake_focus(cfg, yaml_path):
        Path('output').mkdir()
        rslc = h5py.File('output/rslc.h5', 'w')
        rslc['science/LSAR/identification/granuleId'] = b'GRANULE'
        left_open.append(rslc)

    monkeypatch.setattr(process.nisar_focus, 'load_config', lambda path: None)
    monkeypatch.setattr(process.nisar_focus, 'focus', fake_focus)
    output = run_focus(Path('focus.yaml'), None, contextlib.nullcontext())

    # Another process (as nisarqa is) must be able to open it and read what was written.
    read = 'import h5py, sys; print(h5py.File(sys.argv[1])["science/LSAR/identification/granuleId"][()].decode())'
    result = subprocess.run([sys.executable, '-c', read, str(output)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'GRANULE'
