"""Tests of the GCOV workflow's own helpers."""

import fnmatch
import shutil
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from hyp3_isce3.gcov import inputs as gcov_inputs
from hyp3_isce3.gcov import runconfig
from hyp3_isce3.gcov.inputs import widen_exception_masks


def test_widen_exception_masks(tmp_path):
    # An RSLC from an older release stores the mask as uint8; here frequency B is already uint16.
    rslc_path = tmp_path / 'rslc.h5'
    old_values = np.array([[0, 2], [4, 255]], dtype=np.uint8)
    new_values = np.array([[0x0300, 0x0302]], dtype=np.uint16)
    with h5py.File(rslc_path, 'w') as rslc:
        swaths = rslc.create_group('science/LSAR/RSLC/swaths')
        old = swaths.create_dataset(
            'frequencyA/inputDataExceptionMask', data=old_values, chunks=(2, 2), compression='gzip'
        )
        old.attrs['units'] = np.bytes_('1')
        swaths.create_dataset('frequencyB/inputDataExceptionMask', data=new_values)

    widen_exception_masks(str(rslc_path))

    with h5py.File(rslc_path) as rslc:
        swaths = rslc['science/LSAR/RSLC/swaths']
        widened = swaths['frequencyA/inputDataExceptionMask']
        assert widened.dtype == np.uint16
        # The old values are the low byte; the high byte marks every polarization valid.
        np.testing.assert_array_equal(widened[()] & 0x00FF, old_values)
        np.testing.assert_array_equal(widened[()] >> 8, 0xFF)
        assert widened.attrs['units'] == np.bytes_('1')
        assert (widened.chunks, widened.compression) == ((2, 2), 'gzip')
        # A mask that is already uint16 is left as it is.
        np.testing.assert_array_equal(swaths['frequencyB/inputDataExceptionMask'][()], new_values)


@pytest.mark.parametrize(
    ('bandwidth_mhz', 'posting_a', 'dem_upsampling'), [(0, 80, None), (20, 20, None), (40, 10, 1), (77, 20, None)]
)
def test_get_gcov_template_fallback(monkeypatch, tmp_path, bandwidth_mhz, posting_a, dem_upsampling):
    # A frame with no production GCOV gets the shipped runconfig of the RSLC's bandwidth, with no file left behind.
    monkeypatch.chdir(tmp_path)

    def no_production_gcov(level, product, **query):
        raise ValueError('no granules')

    monkeypatch.setattr(runconfig, 'search_nisar', no_production_gcov)
    processing = runconfig.get_gcov_template('004_A_023', bandwidth_mhz)['runconfig']['groups']['processing']
    # The two settings production changes with the bandwidth.
    assert processing['geocode']['output_posting']['A']['x_posting'] == posting_a
    assert processing['geocode']['output_posting']['B']['x_posting'] == 80
    assert processing['rtc'].get('dem_upsampling') == dem_upsampling
    # The frame's grid is blank, to be set for each run.
    assert processing['geocode']['output_epsg'] is None
    assert processing['geocode']['top_left'] == {'y_abs': None, 'x_abs': None}
    assert not list(tmp_path.iterdir())


def test_get_gcov_template_matches_bandwidth(monkeypatch, tmp_path):
    # A frame with a newer 20 MHz GCOV and an older 40 MHz one: each RSLC bandwidth gets its own, or the fallback.
    monkeypatch.chdir(tmp_path)
    newest_20 = 'NISAR_L2_PR_GCOV_037_004_A_023_2005_DHDH_A_20261201T111408_20261201T111441_P05036_N_F_J_001'
    older_40 = 'NISAR_L2_PR_GCOV_028_004_A_023_4005_DHDH_A_20260813T111408_20260813T111441_P05036_N_F_J_001'
    monkeypatch.setattr(
        runconfig,
        'search_nisar',
        lambda level, product, **query: [{'umm': {'GranuleUR': newest_20}}, {'umm': {'GranuleUR': older_40}}],
    )
    searched = []

    class FakeResults:
        def find_urls(self, pattern: str) -> list[str]:
            return ['https://example.test/runconfig.yaml']

    def fake_granule_search(name: str) -> FakeResults:
        searched.append(name)
        return FakeResults()

    def fake_download(url: str, path: str, filename: str) -> None:
        (tmp_path / filename).write_text('runconfig: {groups: {}}')

    monkeypatch.setattr(runconfig.asf, 'granule_search', fake_granule_search)
    monkeypatch.setattr(runconfig.asf, 'download_url', fake_download)

    assert runconfig.get_gcov_template('004_A_023', 40) == {'runconfig': {'groups': {}}}
    assert runconfig.get_gcov_template('004_A_023', 20) == {'runconfig': {'groups': {}}}
    assert searched == [older_40, newest_20]
    # No 77 MHz GCOV on the frame, so no production runconfig is fetched.
    assert 'geocode' in runconfig.get_gcov_template('004_A_023', 77)['runconfig']['groups']['processing']
    assert searched == [older_40, newest_20]


@pytest.mark.parametrize(
    ('frequencies', 'polarizations', 'expected'),
    [(None, None, None), (['A'], None, {'A': None}), (['A', 'B'], ['HH'], {'A': ['HH'], 'B': ['HH']})],
)
def test_get_config_list_of_frequencies(monkeypatch, tmp_path, frequencies, polarizations, expected):
    # Blank unless the run is limited to a frequency or to some polarizations, as in a production runconfig.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runconfig, 'search_nisar', lambda level, product, **query: [])
    scene = 'NISAR_L1_PR_RSLC_028_004_A_023_4005_DHDH_A_20260813T111408_20260813T111441_P05023_N_F_J_001'
    yaml_path = runconfig.get_config(
        f'{scene}.h5',
        'ORBIT.xml',
        'DEM.tif',
        'TEC.json',
        runconfig.get_gcov_template('004_A_023', 40),
        frequencies,
        output_epsg=32615,
        polarizations=polarizations,
    )
    groups = yaml.safe_load(yaml_path.read_text())['runconfig']['groups']
    assert groups['processing']['input_subset']['list_of_frequencies'] == expected
    # The name carries the template's release (P05036), not the RSLC's (P05023).
    assert groups['primary_executable']['partial_granule_id'].endswith('_P05036_N_F_A_001')


class FakeS3:
    """Stands in for s3fs: lists the given keys, and "downloads" a local zip."""

    def __init__(self, keys=(), local_zip=None):
        self.keys, self.local_zip = keys, local_zip

    def glob(self, pattern):
        return [key for key in self.keys if fnmatch.fnmatch(key, pattern)]

    def get(self, uri, filename):
        shutil.copy(self.local_zip, filename)


@pytest.mark.parametrize(
    ('keys', 'expected'),
    [
        # A bare RSLC h5 is taken first.
        (
            ['bucket/job/NISAR_L1_OD_RSLC_x.h5', 'bucket/job/NISAR_L1_OD_RSLC_x.zip'],
            's3://bucket/job/NISAR_L1_OD_RSLC_x.h5',
        ),
        # Otherwise the focus product zip, and never the GCOV zip a first run uploaded beside it.
        (
            ['bucket/job/NISAR_L2_OD_GCOV_x.zip', 'bucket/job/NISAR_L1_OD_RSLC_x.zip'],
            's3://bucket/job/NISAR_L1_OD_RSLC_x.zip',
        ),
    ],
)
def test_determine_granule_uri_from_bucket(monkeypatch, keys, expected):
    monkeypatch.setattr(gcov_inputs.s3fs, 'S3FileSystem', lambda anon: FakeS3(keys))
    assert gcov_inputs.determine_granule_uri_from_bucket('bucket', 'job') == expected


def test_determine_granule_uri_from_bucket_finds_no_rslc(monkeypatch):
    monkeypatch.setattr(gcov_inputs.s3fs, 'S3FileSystem', lambda anon: FakeS3(['bucket/job/NISAR_L2_OD_GCOV_x.zip']))
    with pytest.raises(FileNotFoundError, match='No RSLC'):
        gcov_inputs.determine_granule_uri_from_bucket('bucket', 'job')


def test_get_zipped_rslc(monkeypatch, tmp_path):
    # A focus product zip holds the RSLC h5 and its runconfig; the h5 is unpacked into rslc/ and the zip removed.
    source = tmp_path / 'source' / 'NISAR_L1_OD_RSLC_x.zip'
    source.parent.mkdir()
    with zipfile.ZipFile(source, 'w') as focus_zip:
        focus_zip.writestr('NISAR_L1_OD_RSLC_x.h5', 'rslc')
        focus_zip.writestr('NISAR_L1_OD_RSLC_x.rc.yaml', 'runconfig')
    monkeypatch.setattr(gcov_inputs.s3fs, 'S3FileSystem', lambda anon: FakeS3(local_zip=source))
    monkeypatch.chdir(tmp_path)
    rslc_path = gcov_inputs.get_zipped_rslc('s3://bucket/job/NISAR_L1_OD_RSLC_x.zip')
    assert rslc_path == str(tmp_path / 'rslc' / 'NISAR_L1_OD_RSLC_x.h5')
    assert Path(rslc_path).read_text() == 'rslc'
    assert not (tmp_path / 'NISAR_L1_OD_RSLC_x.zip').exists()
