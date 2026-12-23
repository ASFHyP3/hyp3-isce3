"""Tests for the focus runconfig and polarization choice (hyp3_isce3.focus)."""

import contextlib
from pathlib import Path
from typing import ClassVar

import pytest
import yaml
from nisar.mixed_mode import PolChannelSet

import hyp3_isce3
from hyp3_isce3.focus import runconfig
from hyp3_isce3.focus.process import only_polarizations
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


def test_find_newest_reissue(monkeypatch):
    from hyp3_isce3.focus import inputs

    queries = []
    l0b = 'NISAR_L0_PR_RRSD_030_019_A_156S_20260907T120456_20260907T121141_P05023_F_J_001'

    def search_nisar(level, product, granule_name):
        queries.append(granule_name)
        return [{'umm': {'GranuleUR': granule_name.replace('*', counter)}} for counter in ('002', '001')]

    monkeypatch.setattr(inputs, 'search_nisar', search_nisar)
    assert inputs.find_newest_reissue(l0b)['umm']['GranuleUR'] == l0b[:-3] + '002'
    assert queries == [l0b[:-3] + '*']


def test_find_production_runconfig_takes_the_rslc_of_the_named_l0b(monkeypatch, tmp_path):
    # 128_D_076 on 2026-10-09 has one RSLC per mode; a reissue of the L0B production used finds the same one.
    monkeypatch.chdir(tmp_path)
    rslc = 'NISAR_L1_PR_RSLC_032_128_D_076_{}_A_20261009T{}_20261009T{}_P05023_N_P_J_001'
    rslcs = {
        rslc.format(
            '4005_DHDH', '021004', '021029'
        ): 'NISAR_L0_PR_RRSD_032_128_D_156S_20261009T020112_20261009T021028_P05023_F_J_001',
        rslc.format('0005_NADV', '021032', '021039'): L0B,
    }

    class Results:
        def __init__(self, name):
            self.name = name

        def find_urls(self, pattern):
            return [self.name]

    def download_url(url, path, filename):
        runconfig = {'runconfig': {'groups': {'input_file_group': {'input_file_path': [f'/job/{rslcs[url]}.h5']}}}}
        (tmp_path / filename).write_text(yaml.safe_dump(runconfig))

    monkeypatch.setattr(runconfig, 'search_nisar', lambda *args, **kwargs: [{'umm': {'GranuleUR': n}} for n in rslcs])
    monkeypatch.setattr(runconfig.asf, 'granule_search', Results)
    monkeypatch.setattr(runconfig.asf, 'download_url', download_url)

    for name in (L0B, L0B[:-3] + '002'):
        found = runconfig.find_production_runconfig(name, 76)
        assert found['runconfig']['groups']['input_file_group']['input_file_path'] == [f'/job/{L0B}.h5']
    other_crid = L0B.replace('P05023', 'P05036')
    assert runconfig.find_production_runconfig(other_crid, 76) is None
