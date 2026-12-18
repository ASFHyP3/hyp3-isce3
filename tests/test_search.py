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
