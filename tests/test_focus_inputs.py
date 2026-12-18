"""Tests for finding the L0B and its orbit, pointing and calibration files (hyp3_isce3.focus.inputs)."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from hyp3_isce3.focus import inputs


START, END = datetime(2026, 2, 3, 12, 5, 1, tzinfo=UTC), datetime(2026, 2, 3, 12, 11, 47, tzinfo=UTC)


def _granule(name: str) -> dict:
    return {'umm': {'GranuleUR': name}}


def test_get_ancillary_by_time_takes_the_first_pattern_found_and_newest_file(monkeypatch):
    searched = []

    def search_data(short_name, granule_name, temporal):
        searched.append((short_name, granule_name, temporal))
        return ['found'] if granule_name == '*MOE*' else []

    monkeypatch.setattr(inputs.earthaccess, 'search_data', search_data)
    monkeypatch.setattr(inputs.earthaccess, 'download', lambda results: [Path('MOE_2.xml'), Path('MOE_1.xml')])
    assert inputs.get_ancillary_by_time('NISAR_OE', ['*POE*', '*MOE*', '*NOE*'], START, END) == 'MOE_2.xml'
    # Patterns are tried in the order given, stopping at the first with a file covering the L0B.
    times = ('2026-02-03 12:05:01', '2026-02-03 12:11:47')
    assert searched == [('NISAR_OE', '*POE*', times), ('NISAR_OE', '*MOE*', times)]


def test_get_ancillary_by_time_not_found(monkeypatch):
    monkeypatch.setattr(inputs.earthaccess, 'search_data', lambda **query: [])
    with pytest.raises(RuntimeError, match='No NISAR_OE file'):
        inputs.get_ancillary_by_time('NISAR_OE', ['*POE*'], START, END)


def test_get_newest_ancillary_takes_the_last_name(monkeypatch):
    # Names end in a date and a version, so the newest sorts last.
    names = ['NISAR_LSAR_INT_CAL_20250730T000000_04', 'NISAR_LSAR_INT_CAL_20250730T000000_02']
    searched = {}
    monkeypatch.setattr(
        inputs.earthaccess, 'search_data', lambda **query: searched.update(query) or [_granule(n) for n in names]
    )
    monkeypatch.setattr(inputs.earthaccess, 'download', lambda granules: [f'{granules[0]["umm"]["GranuleUR"]}.h5'])
    assert inputs.get_newest_ancillary('NISAR_ANC_AUX', 'NISAR_LSAR_INT_CAL_') == f'{names[0]}.h5'
    assert searched == {'short_name': 'NISAR_ANC_AUX', 'granule_name': 'NISAR_LSAR_INT_CAL_*'}


def test_get_newest_ancillary_not_found(monkeypatch):
    monkeypatch.setattr(inputs.earthaccess, 'search_data', lambda **query: [])
    with pytest.raises(RuntimeError, match='No NISAR_ANTPAT_'):
        inputs.get_newest_ancillary('NISAR_ANC_AUX', 'NISAR_ANTPAT_')


def test_get_ancillary_by_name_takes_the_named_file(monkeypatch):
    searched = {}
    monkeypatch.setattr(inputs.earthaccess, 'search_data', lambda **query: searched.update(query) or ['found'])
    # The granule can hold other files beside the one asked for.
    monkeypatch.setattr(inputs.earthaccess, 'download', lambda results: ['data/cal.yaml.md5', 'data/cal.yaml'])
    assert inputs.get_ancillary_by_name('NISAR_ANC_AUX', 'cal.yaml') == 'data/cal.yaml'
    assert searched == {'short_name': 'NISAR_ANC_AUX', 'granule_name': 'cal'}
    with pytest.raises(RuntimeError, match='other.yaml not found'):
        inputs.get_ancillary_by_name('NISAR_ANC_AUX', 'other.yaml')


def test_get_named_ancillaries_downloads_what_the_runconfig_names(monkeypatch):
    monkeypatch.setattr(inputs, 'get_ancillary_by_name', lambda short_name, filename: f'{short_name}/{filename}')
    group = {
        'orbit': '/production/path/orbit.xml',
        'pointing': '/production/path/pointing.xml',
        'internal_calibration': '/production/path/int_cal.h5',
        'antenna_pattern': None,
    }
    # Each file comes from its own collection by file name; fields left blank or out stay None.
    assert inputs.get_named_ancillaries(group) == {
        'orbit': 'NISAR_OE/orbit.xml',
        'pointing': 'NISAR_RP/pointing.xml',
        'external_calibration': None,
        'internal_calibration': 'NISAR_ANC_AUX/int_cal.h5',
        'antenna_pattern': None,
    }


def test_get_latest_ancillaries(monkeypatch):
    monkeypatch.setattr(inputs, 'get_ancillary_by_time', lambda short_name, patterns, start, end: patterns[0])
    monkeypatch.setattr(inputs, 'get_newest_ancillary', lambda short_name, prefix: prefix)
    # Orbit and pointing by time, most accurate type first; calibration files by newest.
    assert inputs.get_latest_ancillaries(START, END) == {
        'orbit': '*POE*',
        'pointing': 'NISAR_ANC_L_PR_PRP*',
        'external_calibration': 'NISAR_LSAR_EXT_CAL_',
        'internal_calibration': 'NISAR_LSAR_INT_CAL_',
        'antenna_pattern': 'NISAR_ANTPAT_',
    }


def test_get_l0b_takes_the_raw_data_file(monkeypatch):
    granule = _granule('NISAR_L0_PR_RRSD_012_019_A_156S_20260203T120501_20260203T121147_P05023_F_J_001')
    name = granule['umm']['GranuleUR']
    # The granule also carries a QA stats file.
    monkeypatch.setattr(inputs.earthaccess, 'download', lambda granules: [f'{name}_STATS.h5', f'{name}.h5'])
    assert inputs.get_l0b(granule) == f'{name}.h5'  # type: ignore[arg-type]
    monkeypatch.setattr(inputs.earthaccess, 'download', lambda granules: [f'{name}_STATS.h5'])
    with pytest.raises(RuntimeError, match='No .h5 file'):
        inputs.get_l0b(granule)  # type: ignore[arg-type]
