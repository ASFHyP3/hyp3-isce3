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
    from hyp3_isce3.focus.inputs import find_l0b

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
    assert find_l0b('any')['umm']['GranuleUR'] == names['RRSD'].format('P05036')


def test_find_rslc_not_found(monkeypatch):
    monkeypatch.setattr(search.earthaccess, 'search_data', lambda **query: [])
    with pytest.raises(ValueError, match='No NISAR L1 RSLC granule found'):
        search.find_rslc('NISAR_L1_PR_RSLC_missing')
