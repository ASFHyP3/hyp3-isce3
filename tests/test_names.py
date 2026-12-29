"""Tests for reading NISAR granule names (hyp3_isce3.names)."""

from datetime import UTC, datetime

import pytest

from hyp3_isce3.names import decode_name, granule_priority, without_counter


L0B = 'NISAR_L0_PR_RRSD_032_128_D_161S_20261009T021028_20261009T021116_P05023_F_J_001'
RSLC = 'NISAR_L1_PR_RSLC_005_172_A_008_2005_DHDH_A_20251122T024618_20251122T024652_X05007_N_F_J_001'
GCOV = 'NISAR_L2_PR_GCOV_036_119_A_023_2005_DHDH_M_20261125T104050_20261125T104120_P05036_N_F_J_001'
GUNW = (
    'NISAR_L2_PR_GUNW_004_019_A_021_005_4000_SH_20251030T121115_20251030T121143_'
    '20251111T121116_20251111T121144_P05023_N_F_J_001'
)


def test_decode_l0b():
    l0b = decode_name(f'/some/dir/{L0B}.h5', 'L0B')
    assert (l0b['cycle'], l0b['track'], l0b['direction'], l0b['crid']) == ('032', '128', 'D', 'P05023')
    assert (l0b['radar_mode'], l0b['accuracy'], l0b['center']) == ('161S', 'F', 'J')
    assert l0b['start_time'] == datetime(2026, 10, 9, 2, 10, 28, tzinfo=UTC)
    assert l0b['end_time'] == datetime(2026, 10, 9, 2, 11, 16, tzinfo=UTC)


def test_decode_rslc():
    # Text after the name, as on a streamed skeleton, is ignored.
    rslc = decode_name(f'{RSLC}_skeleton.h5', 'RSLC')
    assert (rslc['cycle'], rslc['track'], rslc['direction'], rslc['frame']) == ('005', '172', 'A', '008')
    assert (rslc['mode'], rslc['bandwidth_mhz'], rslc['polarizations']) == ('2005', 20, 'DHDH')
    assert (rslc['crid'], rslc['accuracy'], rslc['coverage'], rslc['center']) == ('X05007', 'N', 'F', 'J')


def test_decode_gcov():
    gcov = decode_name(GCOV, 'GCOV')
    assert (gcov['frame'], gcov['source'], gcov['counter']) == ('023', 'M', '001')


def test_decode_gunw():
    gunw = decode_name(GUNW, 'GUNW')
    assert (gunw['cycle'], gunw['secondary_cycle'], gunw['frame']) == ('004', '005', '021')
    assert (gunw['bandwidth_mhz'], gunw['polarizations']) == (40, 'SH')
    assert gunw['secondary_start_time'] == datetime(2025, 11, 11, 12, 11, 16, tzinfo=UTC)


def test_decode_name_rejects_other_products():
    with pytest.raises(ValueError, match='is not a NISAR RSLC granule name'):
        decode_name(GUNW, 'RSLC')


def test_granule_priority():
    gcov = 'NISAR_L2_{}_GCOV_036_119_A_023_2005_DHDH_M_20261125T104050_20261125T104120_{}_N_F_J_{}'
    assert granule_priority(gcov.format('PR', 'P05036', '001'), 'GCOV') == '3_5036_001'
    # Worst to best: on-demand, urgent response, then production by CRID, then by counter.
    versions = [('OD', 'P05039', '001'), ('UR', 'P05038', '001'), ('PR', 'P05036', '002'), ('PR', 'P05037', '001')]
    versions.append(('PR', 'P05037', '002'))
    keys = [granule_priority(gcov.format(*version), 'GCOV') for version in versions]
    assert keys == sorted(keys)
    assert granule_priority(GUNW, 'GUNW') == '3_5023_001'


def test_without_counter():
    name = 'NISAR_L0_PR_RRSD_030_019_A_156S_20260907T120456_20260907T121141_P05023_F_J_001'
    assert without_counter(name) == name[:-4]
    assert without_counter(name[:-3] + '002') == without_counter(name)
