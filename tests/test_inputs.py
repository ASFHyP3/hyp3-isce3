"""Tests for the shared downloads: RSLC, orbit, TEC, and DEM or water mask tiles (hyp3_isce3.inputs)."""

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal, osr

from hyp3_isce3 import inputs


SCENE = 'NISAR_L1_PR_RSLC_005_172_A_008_2005_DHDH_A_20251122T024618_20251122T024652_X05007_N_F_J_001'


def test_get_rslc_uses_a_local_file(tmp_path, monkeypatch):
    # A local RSLC is not in CMR, so it must not be searched for.
    monkeypatch.setattr(inputs, 'find_rslc', lambda name: pytest.fail('searched CMR for a local file'))
    local = tmp_path / 'refocused.h5'
    local.touch()
    assert inputs.get_rslc(str(local)) == str(local)


def test_get_rslc_downloads_the_h5(monkeypatch):
    monkeypatch.setattr(inputs, 'find_rslc', lambda name: name)
    monkeypatch.setattr(inputs.earthaccess, 'download', lambda granules: [Path('qa.pdf'), Path(f'{granules[0]}.h5')])
    assert inputs.get_rslc(SCENE) == f'{SCENE}.h5'
    monkeypatch.setattr(inputs.earthaccess, 'download', lambda granules: [Path('qa.pdf')])
    with pytest.raises(RuntimeError, match='No .h5 file'):
        inputs.get_rslc(SCENE)


def test_get_orbit_takes_the_most_accurate_type_and_newest_file(monkeypatch):
    searched = []
    # No precise orbit yet for this scene: a forecast and two medium ones.
    granules = [{'umm': {'GranuleUR': name}} for name in ('FOE_1', 'MOE_1', 'MOE_2')]

    def search_data(short_name, temporal):
        searched.append(temporal)
        return granules

    downloaded = []

    def download(results):
        downloaded.extend(results)
        return [Path('MOE_2.xml'), Path('MOE_1.xml')]

    monkeypatch.setattr(inputs.earthaccess, 'search_data', search_data)
    monkeypatch.setattr(inputs.earthaccess, 'download', download)
    assert inputs.get_orbit(SCENE) == 'MOE_2.xml'
    # One search over the scene's times, and only the medium orbits are downloaded.
    assert searched == [('2025-11-22 02:46:18', '2025-11-22 02:46:52')]
    assert downloaded == granules[1:]


def test_get_orbit_not_found(monkeypatch):
    monkeypatch.setattr(inputs.earthaccess, 'search_data', lambda **query: [])
    with pytest.raises(FileNotFoundError, match='Orbit for scene'):
        inputs.get_orbit(SCENE)


def test_get_tec_takes_the_newest_file(monkeypatch):
    searched = {}
    monkeypatch.setattr(inputs.earthaccess, 'search_data', lambda **query: searched.update(query) or ['a', 'b'])
    monkeypatch.setattr(inputs.earthaccess, 'download', lambda results: [Path('TEC_2.json'), Path('TEC_1.json')])
    assert inputs.get_tec(SCENE) == 'TEC_2.json'
    assert searched == {'short_name': 'NISAR_TEC', 'temporal': ('2025-11-22 02:46:18', '2025-11-22 02:46:52')}


def _write_tile(path: Path, epsg: int, west: float, value: float) -> Path:
    # A 2 by 2 pixel, 1 by 1 degree tile with its west edge at west and its top at 1.
    tile = gdal.GetDriverByName('GTiff').Create(str(path), 2, 2, 1, gdal.GDT_Float32)
    tile.SetGeoTransform((west, 0.5, 0, 1, 0, -0.5))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    tile.SetProjection(srs.ExportToWkt())
    tile.GetRasterBand(1).WriteArray(np.full((2, 2), value, dtype='f4'))
    tile.FlushCache()
    return path


def test_mosaic_tiles_joins_only_the_geographic_tiles(tmp_path, monkeypatch):
    searched = {}
    # Near the poles the search also returns polar-stereographic copies; only the EPSG:4326 tiles are used.
    tiles = [
        _write_tile(tmp_path / 'DEM_east.tif', 4326, 1, 2),
        _write_tile(tmp_path / 'DEM_west.tif', 4326, 0, 1),
        _write_tile(tmp_path / 'DEM_polar.tif', 3413, 0, 9),
        tmp_path / 'DEM.vrt',
    ]
    monkeypatch.setattr(inputs.earthaccess, 'search_data', lambda **query: searched.update(query) or tiles)
    monkeypatch.setattr(inputs.earthaccess, 'download', lambda results: results)

    mosaic = inputs.mosaic_tiles('NISAR_DEM', 'unused.h5', [0.2, 0.2, 0.8, 0.8], 'dem.tif')
    assert mosaic == str(tmp_path / 'dem.tif')
    # The tiles are searched over the subset plus a 1 degree buffer.
    assert searched == {'short_name': 'NISAR_DEM', 'bounding_box': (-0.8, -0.8, 1.8, 1.8)}
    assert gdal.Open(mosaic).ReadAsArray().tolist() == [[1, 1, 2, 2], [1, 1, 2, 2]]


def test_mosaic_tiles_without_geographic_tiles(tmp_path, monkeypatch):
    tiles = [_write_tile(tmp_path / 'DEM_polar.tif', 3413, 0, 9)]
    monkeypatch.setattr(inputs.earthaccess, 'search_data', lambda **query: tiles)
    monkeypatch.setattr(inputs.earthaccess, 'download', lambda results: results)
    with pytest.raises(RuntimeError, match='No EPSG:4326'):
        inputs.mosaic_tiles('NISAR_DEM', 'unused.h5', [0.2, 0.2, 0.8, 0.8], 'dem.tif')


def test_get_tec_not_found(monkeypatch):
    monkeypatch.setattr(inputs.earthaccess, 'search_data', lambda **query: [])
    with pytest.raises(FileNotFoundError, match='TEC file for scene'):
        inputs.get_tec(SCENE)
