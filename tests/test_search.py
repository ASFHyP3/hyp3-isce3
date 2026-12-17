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


def test_search_nisar_covers_every_collection(monkeypatch):
    found = {'NISAR_L2_GUNW_PROVISIONAL_V1': ['provisional'], 'NISAR_L2_GUNW_V1': ['final']}
    monkeypatch.setattr(search.earthaccess, 'search_data', lambda count, short_name, **query: found.get(short_name, []))
    assert list(map(str, search.search_nisar('L2', 'GUNW', granule_name='*'))) == ['provisional', 'final']
    with pytest.raises(ValueError, match='No NISAR L1 RSLC granule found'):
        search.search_nisar('L1', 'RSLC', granule_name='*')
