"""Tests for streaming an L0B skeleton and its pulses (hyp3_isce3.focus.stream)."""

import gc
from typing import cast

import h5py
import numpy as np
import pytest

from hyp3_isce3.focus import stream


N_PULSES = 100
SIGNAL_DTYPE = np.dtype([('r', '<u2'), ('i', '<u2')])


@pytest.fixture
def tiny_l0b(tmp_path):
    """An L0B-shaped file: pulse-indexed datasets, a chunked signal array, and whole-file metadata."""
    path = tmp_path / 'l0b.h5'
    rng = np.random.default_rng(0)
    with h5py.File(path, 'w') as f:
        f.attrs['Conventions'] = 'CF-1.7'
        ident = f.create_group('science/LSAR/identification')
        ident.create_dataset('zeroDopplerStartTime', data=np.bytes_('2025-11-04T00:16:40.000000000'))
        ident.create_dataset('zeroDopplerEndTime', data=np.bytes_('2025-11-04T00:16:40.066000000'))
        tx = f.create_group('science/LSAR/RRSD/swaths/frequencyA/txH')
        tx.attrs['description'] = 'transmit H'
        utc = tx.create_dataset('UTCtime', data=1000.0 + np.arange(N_PULSES) / 1500.0)
        utc.attrs['units'] = 'seconds since 2025-11-04T00:00:00'
        tx.create_dataset('calType', data=np.zeros(N_PULSES, dtype='u1'))
        rx = tx.create_group('rxH')
        signal = np.zeros((N_PULSES, 16), dtype=SIGNAL_DTYPE)
        signal['r'], signal['i'] = rng.integers(0, 65535, (N_PULSES, 16)), rng.integers(0, 65535, (N_PULSES, 16))
        rx.create_dataset('HH', data=signal, chunks=(8, 8), compression='gzip', compression_opts=1)
        rx.create_dataset('caltone', data=rng.standard_normal((N_PULSES, 12)).astype('c8'))
        rx.create_dataset('BFPQLUT', data=np.arange(16, dtype='f4'))
        f.create_dataset('science/LSAR/RRSD/highRateTelemetry/txH/rxH/QFSP0/X', data=np.arange(N_PULSES, dtype='f4'))
        f.create_dataset('science/LSAR/RRSD/lowRateTelemetry/attitude/time', data=np.arange(10, dtype='f8'))
    return path


@pytest.fixture
def skeleton(tiny_l0b, tmp_path):
    with h5py.File(tiny_l0b, 'r') as src:
        return stream.write_skeleton(src, tmp_path / 'skeleton.h5')


def test_write_skeleton_leaves_only_the_signal_empty(tiny_l0b, skeleton):
    with h5py.File(tiny_l0b, 'r') as src, h5py.File(skeleton, 'r') as dst:
        swaths = 'science/LSAR/RRSD/swaths/frequencyA/txH'
        signal = dst[f'{swaths}/rxH/HH']
        assert (signal.shape, signal.chunks, signal.compression) == ((N_PULSES, 16), (8, 8), 'gzip')
        assert not signal[()]['r'].any()
        for path in (
            f'{swaths}/UTCtime',
            f'{swaths}/rxH/caltone',
            'science/LSAR/RRSD/highRateTelemetry/txH/rxH/QFSP0/X',
            'science/LSAR/RRSD/lowRateTelemetry/attitude/time',
        ):
            assert np.array_equal(src[path][()], dst[path][()])
        assert dst[f'{swaths}/UTCtime'].attrs['units'] == src[f'{swaths}/UTCtime'].attrs['units']
        assert dst[swaths].attrs['description'] == 'transmit H'
        assert dst.attrs['Conventions'] == 'CF-1.7'


class FakeRemoteFile:
    """Stand-in for an earthaccess remote file: opens a local path and records closing."""

    def __init__(self, path):
        self.path = path
        self.handle = path.open('rb')
        self.closed = False

    def __getattr__(self, name):
        return getattr(self.handle, name)

    def close(self):
        self.handle.close()
        self.closed = True


# The fields of a CMR granule that open_remote_l0b reads.
GRANULE = cast(stream.earthaccess.DataGranule, {'umm': {'GranuleUR': 'l0b'}})


def test_open_remote_l0b_closes_every_granule_file(tiny_l0b, tmp_path, monkeypatch):
    qa = tmp_path / 'l0b_QA_STATS.h5'
    qa.write_bytes(b'')
    files = [FakeRemoteFile(tiny_l0b), FakeRemoteFile(qa)]
    monkeypatch.setattr(stream.earthaccess, 'open', lambda granules: files)
    with stream.open_remote_l0b(GRANULE) as remote:
        assert 'science/LSAR/identification' in remote
        assert not any(f.closed for f in files)
        # No garbage collection while the remote file is open (it can deadlock h5py against fsspec's loop).
        assert not gc.isenabled()
    assert all(f.closed for f in files)
    assert gc.isenabled()


def test_open_remote_l0b_without_the_h5_closes_and_raises(tmp_path, monkeypatch):
    qa = tmp_path / 'l0b_QA_STATS.h5'
    qa.write_bytes(b'')
    files = [FakeRemoteFile(qa)]
    monkeypatch.setattr(stream.earthaccess, 'open', lambda granules: files)
    with pytest.raises(RuntimeError, match='No l0b.h5'), stream.open_remote_l0b(GRANULE):
        pass
    assert files[0].closed


def test_fill_pulses_writes_only_the_window_of_the_signal(tiny_l0b, skeleton):
    with h5py.File(tiny_l0b, 'r') as remote:
        stream.fill_pulses(str(skeleton), {'H': (10, 40)}, remote)
    with h5py.File(tiny_l0b, 'r') as src, h5py.File(skeleton, 'r') as dst:
        path = 'science/LSAR/RRSD/swaths/frequencyA/txH/rxH/HH'
        assert np.array_equal(dst[path][10:40], src[path][10:40])
        assert not dst[path][:10]['r'].any() and not dst[path][40:]['r'].any()


def test_fill_pulses_without_a_window_for_the_transmit_raises(tiny_l0b, skeleton):
    with h5py.File(tiny_l0b, 'r') as remote, pytest.raises(ValueError, match='No pulse window'):
        stream.fill_pulses(str(skeleton), {'V': (10, 40)}, remote)
