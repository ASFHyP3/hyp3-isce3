"""Tests for focusing a frame with no production RSLC (hyp3_isce3.focus.fallback)."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from hyp3_isce3.focus import fallback


L0B = 'NISAR_L0_PR_RRSD_032_128_D_161S_20261009T021028_20261009T021116_P05023_F_J_001'
SEGMENT = 'NISAR_L0_PR_RRSD_030_019_A_{}_20260907T{}_20260907T{}_P05023_F_J_{}'
START, END = datetime(2026, 2, 3, 12, 5, 1, tzinfo=UTC), datetime(2026, 2, 3, 12, 11, 47, tzinfo=UTC)


def _granule(name: str) -> dict:
    return {'umm': {'GranuleUR': name}}


def test_get_ancillary_by_time_takes_the_first_pattern_found_and_newest_file(monkeypatch):
    searched = []

    def search_data(short_name, granule_name, temporal):
        searched.append((short_name, granule_name, temporal))
        return ['found'] if granule_name == '*MOE*' else []

    monkeypatch.setattr(fallback.earthaccess, 'search_data', search_data)
    monkeypatch.setattr(fallback.earthaccess, 'download', lambda results: [Path('MOE_2.xml'), Path('MOE_1.xml')])
    assert fallback.get_ancillary_by_time('NISAR_OE', ['*POE*', '*MOE*', '*NOE*'], START, END) == 'MOE_2.xml'
    # Patterns are tried in the order given, stopping at the first with a file covering the L0B.
    times = ('2026-02-03 12:05:01', '2026-02-03 12:11:47')
    assert searched == [('NISAR_OE', '*POE*', times), ('NISAR_OE', '*MOE*', times)]


def test_get_ancillary_by_time_not_found(monkeypatch):
    monkeypatch.setattr(fallback.earthaccess, 'search_data', lambda **query: [])
    with pytest.raises(RuntimeError, match='No NISAR_OE file'):
        fallback.get_ancillary_by_time('NISAR_OE', ['*POE*'], START, END)


def test_get_newest_ancillary_takes_the_last_name(monkeypatch):
    # Names end in a date and a version, so the newest sorts last.
    names = ['NISAR_LSAR_INT_CAL_20250730T000000_04', 'NISAR_LSAR_INT_CAL_20250730T000000_02']
    searched = {}
    monkeypatch.setattr(
        fallback.earthaccess, 'search_data', lambda **query: searched.update(query) or [_granule(n) for n in names]
    )
    monkeypatch.setattr(fallback.earthaccess, 'download', lambda granules: [f'{granules[0]["umm"]["GranuleUR"]}.h5'])
    assert fallback.get_newest_ancillary('NISAR_ANC_AUX', 'NISAR_LSAR_INT_CAL_') == f'{names[0]}.h5'
    assert searched == {'short_name': 'NISAR_ANC_AUX', 'granule_name': 'NISAR_LSAR_INT_CAL_*'}


def test_get_newest_ancillary_not_found(monkeypatch):
    monkeypatch.setattr(fallback.earthaccess, 'search_data', lambda **query: [])
    with pytest.raises(RuntimeError, match='No NISAR_ANTPAT_'):
        fallback.get_newest_ancillary('NISAR_ANC_AUX', 'NISAR_ANTPAT_')


def test_get_latest_ancillaries(monkeypatch):
    monkeypatch.setattr(fallback, 'get_ancillary_by_time', lambda short_name, patterns, start, end: patterns[0])
    monkeypatch.setattr(fallback, 'get_newest_ancillary', lambda short_name, prefix: prefix)
    # Orbit and pointing by time, most accurate type first; calibration files by newest.
    assert fallback.get_latest_ancillaries(START, END) == {
        'orbit': '*POE*',
        'pointing': 'NISAR_ANC_L_PR_PRP*',
        'external_calibration': 'NISAR_LSAR_EXT_CAL_',
        'internal_calibration': 'NISAR_LSAR_INT_CAL_',
        'antenna_pattern': 'NISAR_ANTPAT_',
    }


def test_get_fallback_template(monkeypatch):
    # No production RSLC: the shipped template gets this L0B's frame geometry and an OD granule ID.
    monkeypatch.setattr(fallback, 'get_frame_polygon', lambda track, frame: '{"type": "Polygon"}')

    template = fallback.get_fallback_template(L0B, 77)
    groups = template['runconfig']['groups']

    assert groups['input_file_group']['input_file_path'] == [f'{L0B}.h5']
    geometry = groups['geometry']
    assert (geometry['relative_orbit_number'], geometry['frame_number'], geometry['cycle_number']) == (128, 77, 32)
    assert geometry['orbit_direction'] == 'Descending'
    assert geometry['track_frame_polygon'] == '{"type": "Polygon"}'
    assert groups['primary_executable']['partial_granule_id'].startswith('NISAR_L1_OD_RSLC_032_128_D_077_')
    # The whole L0B is focused, so the frame-specific output times stay blank.
    assert groups['processing']['output_grid']['start_time'] is None
    assert groups['processing']['output_grid']['end_time'] is None


def fake_l0b_search(names):
    """search_nisar over a fixed list of L0B names, sorted preferred (highest counter) first like the real one."""

    def search_nisar(level, product, granule_name):
        granules = [{'umm': {'GranuleUR': name}} for name in names]
        return sorted(granules, key=lambda g: g['umm']['GranuleUR'][-3:], reverse=True)

    return search_nisar


def test_find_l0b_segments(monkeypatch):
    # The 2026-09-07 019_A_021 pass: a 156S segment reissued as _002, then two 238S segments across the mode switch.
    names = [
        SEGMENT.format('148S', '115000', '120456', '001'),  # ends before the frame
        SEGMENT.format('156S', '120456', '121141', '001'),
        SEGMENT.format('156S', '120456', '121141', '002'),
        SEGMENT.format('238S', '121141', '121144', '001'),
        SEGMENT.format('238S', '121144', '121203', '001'),
        SEGMENT.format('238S', '121203', '121230', '001'),  # starts in the frame's last second
    ]
    start, end = datetime(2026, 9, 7, 12, 11, 14, tzinfo=UTC), datetime(2026, 9, 7, 12, 12, 4, tzinfo=UTC)
    monkeypatch.setattr(fallback, 'search_nisar', fake_l0b_search(names))

    def found(l0b_name):
        return [g['umm']['GranuleUR'] for g in fallback.find_l0b_segments(l0b_name, start, end)]

    # The named L0B keeps the version given; other segments take their newest reissue.
    assert found(names[1]) == [names[1], names[3], names[4]]
    assert found(names[2]) == [names[2], names[3], names[4]]
    reissued = SEGMENT.format('238S', '121144', '121203', '002')
    monkeypatch.setattr(fallback, 'search_nisar', fake_l0b_search([*names, reissued]))
    assert found(names[2]) == [names[2], names[3], reissued]

    # The named L0B must be one the frame is focused from.
    monkeypatch.setattr(fallback, 'search_nisar', fake_l0b_search(names))
    with pytest.raises(ValueError, match='does not overlap the frame'):
        found(names[0])

    # A missing segment is missing raw, not a partial frame.
    monkeypatch.setattr(fallback, 'search_nisar', fake_l0b_search([names[1], names[4]]))
    with pytest.raises(ValueError, match='raw data of that gap is missing'):
        found(names[1])
