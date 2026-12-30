"""Tests for the CMR searches across maturity collections (hyp3_isce3.search)."""

import pytest

from hyp3_isce3 import search
from hyp3_isce3.search import nisar_short_names


def test_nisar_short_names():
    # Newest processing stage first, then BETA, then the untagged operational collection.
    assert nisar_short_names('L2', 'GUNW') == [
        'NISAR_L2_GUNW_PROVISIONAL_V1',
        'NISAR_L2_GUNW_BETA_V1',
        'NISAR_L2_GUNW_V1',
    ]
    assert nisar_short_names('L1', 'RSLC')[0] == 'NISAR_L1_RSLC_PROVISIONAL_V1'


def test_search_nisar_newest_release_first(monkeypatch):
    # Every collection is searched, and the order is by release, not by collection.
    rslc = 'NISAR_L1_PR_RSLC_032_128_D_076_0005_NADV_A_20261009T021032_20261009T021039_{}_N_P_J_{}'
    collections = {
        'NISAR_L1_RSLC_PROVISIONAL_V1': [('P05023', '001'), ('P05023', '002')],
        'NISAR_L1_RSLC_V1': [('P05036', '001')],
    }

    def search_data(count, short_name, **query):
        return [{'umm': {'GranuleUR': rslc.format(*version)}} for version in collections.get(short_name, [])]

    monkeypatch.setattr(search.earthaccess, 'search_data', search_data)
    names = [granule['umm']['GranuleUR'] for granule in search.search_nisar('L1', 'RSLC', granule_name='*')]
    assert names == [rslc.format(*version) for version in [('P05036', '001'), ('P05023', '002'), ('P05023', '001')]]
    with pytest.raises(ValueError, match='No NISAR L2 GUNW granule found'):
        search.search_nisar('L2', 'GUNW', granule_name='*')


def test_find_rslc_and_find_l0b_take_the_newest_release(monkeypatch):
    names = {
        'RSLC': 'NISAR_L1_PR_RSLC_032_128_D_076_0005_NADV_A_20261009T021032_20261009T021039_{}_N_P_J_001',
        'RRSD': 'NISAR_L0_PR_RRSD_012_019_A_156S_20260203T120501_20260203T121147_{}_F_J_001',
    }

    def search_data(count, short_name, **query):
        # The older release is in the provisional collection, the newer in the operational one.
        product = short_name.split('_')[2]
        crid = {'PROVISIONAL': 'P05023', 'V1': 'P05036'}.get(short_name.split('_')[3])
        return [{'umm': {'GranuleUR': names[product].format(crid)}}] if crid else []

    monkeypatch.setattr(search.earthaccess, 'search_data', search_data)
    assert search.find_rslc('any')['umm']['GranuleUR'] == names['RSLC'].format('P05036')
    assert search.find_l0b('any')['umm']['GranuleUR'] == names['RRSD'].format('P05036')


def test_find_rslc_not_found(monkeypatch):
    monkeypatch.setattr(search.earthaccess, 'search_data', lambda **query: [])
    with pytest.raises(ValueError, match='No NISAR L1 RSLC granule found'):
        search.find_rslc('NISAR_L1_PR_RSLC_missing')


def test_find_newest_l0b_reissue(monkeypatch):
    queries = []
    l0b = 'NISAR_L0_PR_RRSD_030_019_A_156S_20260907T120456_20260907T121141_P05023_F_J_001'

    def search_nisar(level, product, granule_name):
        queries.append(granule_name)
        return [{'umm': {'GranuleUR': granule_name.replace('*', counter)}} for counter in ('002', '001')]

    monkeypatch.setattr(search, 'search_nisar', search_nisar)
    assert search.find_newest_l0b_reissue(l0b)['umm']['GranuleUR'] == l0b[:-3] + '002'
    assert queries == [l0b[:-3] + '*']


SEGMENT = 'NISAR_L0_PR_RRSD_030_019_A_{}_20260907T{}_20260907T{}_P05023_F_J_{}'


@pytest.mark.parametrize(
    ('library', 'function', 'error', 'run'),
    [
        (search.earthaccess, 'search_data', RuntimeError, lambda: search.search_cmr(short_name='NISAR_DEM')),
        (search.asf, 'granule_search', search.asf.ASFSearch4xxError, lambda: search.search_asf('NISAR_L2_PR_GUNW_a')),
    ],
)
def test_searches_try_again_when_cmr_is_busy(monkeypatch, library, function, error, run):
    waits: list[float] = []
    monkeypatch.setattr('time.sleep', waits.append)
    failures = [error('high request volume'), error('high request volume')]

    def busy_twice(*args, **kwargs):
        if failures:
            raise failures.pop()
        return ['granule']

    monkeypatch.setattr(library, function, busy_twice)
    assert run() == ['granule']
    assert [round(wait) for wait in waits] == [10, 20]
