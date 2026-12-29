"""Tests for focusing from a production RSLC's runconfig (hyp3_isce3.focus.production)."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from hyp3_isce3.focus import production


L0B = 'NISAR_L0_PR_RRSD_032_128_D_161S_20261009T021028_20261009T021116_P05023_F_J_001'
SEGMENT = 'NISAR_L0_PR_RRSD_030_019_A_{}_20260907T{}_20260907T{}_P05023_F_J_{}'


def test_get_ancillary_by_name_takes_the_named_file(monkeypatch):
    searched = {}
    monkeypatch.setattr(production.earthaccess, 'search_data', lambda **query: searched.update(query) or ['found'])
    # The granule can hold other files beside the one asked for.
    monkeypatch.setattr(production.earthaccess, 'download', lambda results: ['data/cal.yaml.md5', 'data/cal.yaml'])
    assert production.get_ancillary_by_name('NISAR_ANC_AUX', 'cal.yaml') == 'data/cal.yaml'
    assert searched == {'short_name': 'NISAR_ANC_AUX', 'granule_ur': 'cal'}
    with pytest.raises(RuntimeError, match='other.yaml not found'):
        production.get_ancillary_by_name('NISAR_ANC_AUX', 'other.yaml')


def test_get_named_ancillaries_downloads_what_the_runconfig_names(monkeypatch):
    monkeypatch.setattr(production, 'get_ancillary_by_name', lambda short_name, filename: f'{short_name}/{filename}')
    group = {
        'orbit': '/production/path/orbit.xml',
        'pointing': '/production/path/pointing.xml',
        'internal_calibration': '/production/path/int_cal.h5',
        'antenna_pattern': None,
    }
    # Each file comes from its own collection by file name; fields left blank or out stay None.
    assert production.get_named_ancillaries(group) == {
        'orbit': 'NISAR_OE/orbit.xml',
        'pointing': 'NISAR_RP/pointing.xml',
        'external_calibration': None,
        'internal_calibration': 'NISAR_ANC_AUX/int_cal.h5',
        'antenna_pattern': None,
    }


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

    monkeypatch.setattr(production, 'search_nisar', lambda *args, **kwargs: [{'umm': {'GranuleUR': n}} for n in rslcs])
    monkeypatch.setattr(production.asf, 'granule_search', Results)
    monkeypatch.setattr(production.asf, 'download_url', download_url)

    for name in (L0B, L0B[:-3] + '002'):
        found = production.find_production_runconfig(name, 76)
        assert found is not None
        assert found['runconfig']['groups']['input_file_group']['input_file_path'] == [f'/job/{L0B}.h5']
    other_crid = L0B.replace('P05023', 'P05036')
    assert production.find_production_runconfig(other_crid, 76) is None


def test_find_production_l0bs_keeps_the_named_version(monkeypatch):
    # Production's runconfig lists the 156S _001 and a 238S segment; the named L0B is the 156S _002.
    listed = [SEGMENT.format('156S', '120456', '121141', '001'), SEGMENT.format('238S', '121141', '121144', '001')]
    named = SEGMENT.format('156S', '120456', '121141', '002')
    monkeypatch.setattr(production, 'find_l0b', lambda name: {'umm': {'GranuleUR': f'exact {name}'}})
    monkeypatch.setattr(production, 'find_newest_l0b_reissue', lambda name: {'umm': {'GranuleUR': f'newest {name}'}})

    granules = production.find_production_l0bs(named, listed)

    assert [g['umm']['GranuleUR'] for g in granules] == [f'exact {named}', f'newest {listed[1]}']


def test_production_inputs_reads_them_from_the_runconfig(monkeypatch):
    names = [SEGMENT.format('156S', '120456', '121141', '001'), SEGMENT.format('238S', '121141', '121144', '001')]
    start, end = datetime(2026, 9, 7, 12, 11, 14, tzinfo=UTC), datetime(2026, 9, 7, 12, 11, 50, tzinfo=UTC)
    runconfig: dict = {
        'runconfig': {
            'groups': {
                'dynamic_ancillary_file_group': {'orbit': '/job/ORB.xml'},
                'input_file_group': {'input_file_path': [f'/job/{name}.h5' for name in names]},
                'processing': {'output_grid': {'start_time': start, 'end_time': end}},
            }
        }
    }
    monkeypatch.setattr(production, 'find_production_runconfig', lambda l0b_name, frame: runconfig)
    monkeypatch.setattr(production, 'get_named_ancillaries', lambda group: {'orbit': Path(group['orbit']).name})
    monkeypatch.setattr(production, 'find_production_l0bs', lambda l0b_name, production_names: production_names)

    expected: tuple = (runconfig, {'orbit': 'ORB.xml'}, names)
    assert production.production_inputs(names[0], 21) == expected
    # Production's output times are kept as they are.
    assert runconfig['runconfig']['groups']['processing']['output_grid'] == {'start_time': start, 'end_time': end}


def test_production_inputs_none_without_a_production_rslc(monkeypatch):
    monkeypatch.setattr(production, 'find_production_runconfig', lambda l0b_name, frame: None)
    assert production.production_inputs(L0B, 76) is None


def test_find_production_runconfig_prefers_the_rslc_across_modes(monkeypatch, tmp_path):
    # 106_D_074 on 2026-05-04 has an RSLC per mode and one across both; either L0B finds the one across both.
    monkeypatch.chdir(tmp_path)
    l0b = 'NISAR_L0_PR_RRSD_019_106_D_{}_20260504T{}_20260504T{}_P05023_F_J_001'
    first, second = l0b.format('201S', '132945', '133144'), l0b.format('217S', '133144', '133216')
    rslc = 'NISAR_L1_PR_RSLC_019_106_D_074_{}_20260504T{}_20260504T{}_P05023_N_{}_J_001'
    rslcs = {
        rslc.format('2005_QPDH_A', '133135', '133144', 'P'): [first],
        rslc.format('2005_DHDH_M', '133135', '133210', 'F'): [first, second],
        rslc.format('4005_DHDH_A', '133148', '133210', 'P'): [second],
    }

    class Results:
        def __init__(self, name):
            self.name = name

        def find_urls(self, pattern):
            return [self.name]

    def download_url(url, path, filename):
        inputs = [f'/job/{name}.h5' for name in rslcs[url]]
        runconfig = {'runconfig': {'groups': {'input_file_group': {'input_file_path': inputs}}}}
        (tmp_path / filename).write_text(yaml.safe_dump(runconfig))

    monkeypatch.setattr(production, 'search_nisar', lambda *args, **kwargs: [{'umm': {'GranuleUR': n}} for n in rslcs])
    monkeypatch.setattr(production.asf, 'granule_search', Results)
    monkeypatch.setattr(production.asf, 'download_url', download_url)

    for name in (first, second):
        found = production.find_production_runconfig(name, 74)
        assert found is not None
        inputs = found['runconfig']['groups']['input_file_group']['input_file_path']
        assert inputs == [f'/job/{first}.h5', f'/job/{second}.h5']
